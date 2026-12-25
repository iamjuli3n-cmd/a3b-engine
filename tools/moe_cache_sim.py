"""Simulateur de cache d'experts en VRAM (D-029), rejoué sur des traces de routage.

Question posée : pour une taille de cache donnée, combien d'experts manquent à
chaque passe, donc combien d'octets passent par le PCIe ?

Traces : llama.cpp les écrit lui-même (b13186, `src/llama-moe-cache.cpp:1482`) :
    LLAMA_MOE_CACHE_TRACE=t.trace llama-server -m modele.gguf -cmoe --moe-cache-mib 4096 ...
Le routage enregistré ne dépend pas de la taille du cache. Enregistrer **sans**
spéculatif : une passe doit correspondre à un seul token vraiment généré.

Politiques comparées :
- static   : les experts les plus utilisés dans la trace de calibration, jamais remplacés ;
- lru      : on remplace l'expert inutilisé depuis le plus longtemps ;
- classlru : celle de llama.cpp. Le code vient de `scripts/moe-cache-tune.py` (MIT), importé tel quel ;
- optimal  : borne théorique. Elle connaît l'avenir, donc aucune politique réelle ne fait mieux.

Usage :
    python tools/moe_cache_sim.py eval.trace --calib calib.trace [--gib 4 6 8] [--tokens 1 3] [--pcie-gbs X]

Une passe de k tokens regroupe k tokens consécutifs, comme une vérification du
spéculatif où tout est accepté. Les passes de prefill sont mises de côté.
"""

from __future__ import annotations

import argparse
import heapq
import importlib.util
import json
import sys
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

UPSTREAM = Path(__file__).parent.parent / "third_party/llama.cpp/scripts/moe-cache-tune.py"
MAX_DECODE_TOKENS = 8  # au-delà, llama.cpp traite la passe comme un gros lot


def _load_upstream():
    spec = importlib.util.spec_from_file_location("moe_cache_tune", UPSTREAM)
    if spec is None or not UPSTREAM.is_file():
        raise FileNotFoundError(f"{UPSTREAM} : sous-module llama.cpp absent (git submodule update --init)")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


upstream = _load_upstream()


@dataclass
class Trace:
    """Routage du décodage : ids[token, couche, rang] = expert choisi."""

    layers: list[int]
    n_expert: int
    expert_bytes: int
    ids: np.ndarray
    n_prefill_tokens: int  # seulement ceux que llama.cpp a passés par le cache, donc pas les gros lots


def load_trace(path: str | Path) -> Trace:
    _, _, groups, records = upstream.read_trace(str(path))
    if len({(g.n_expert, g.expert_bytes) for g in groups}) != 1:
        raise ValueError(f"{path} : experts de tailles différentes, non géré")
    layers = sorted(il for g in groups for il in g.layers)
    decode, prefill = [], 0
    if len(records) % len(layers):
        records = records[: len(records) // len(layers) * len(layers)]  # dernière passe incomplète
    for i in range(0, len(records), len(layers)):
        one = records[i : i + len(layers)]
        if [r[0] for r in one] != layers:
            raise ValueError(f"{path} : couches dans le désordre à l'enregistrement {i}")
        n = {len(ids) // used for _, used, ids in one}
        # en prefill, la dernière couche ne traite que les tokens dont on veut les logits
        if len(n) == 1 and max(n) <= MAX_DECODE_TOKENS:
            decode.append(np.array([np.reshape(ids, (-1, used)) for _, used, ids in one]).swapaxes(0, 1))
        else:
            prefill += max(n)
    if not decode:
        raise ValueError(f"{path} : aucune passe de décodage")
    return Trace(layers, groups[0].n_expert, groups[0].expert_bytes, np.concatenate(decode), prefill)


def passes(ids: np.ndarray, k: int) -> list[list[list[int]]]:
    """[passe][couche] -> experts distincts de k tokens consécutifs, dans l'ordre d'apparition (il compte pour la ClassLRU)."""
    n = len(ids) // k
    return [[list(dict.fromkeys(layer.ravel().tolist())) for layer in ids[p * k : (p + 1) * k].swapaxes(0, 1)] for p in range(n)]


# Chaque politique renvoie le nombre d'experts manquants par passe.


def misses_static(todo, n_slots, n_expert, popularity: Counter):
    kept = {key for key, _ in sorted(popularity.items(), key=lambda kv: (-kv[1], kv[0]))[:n_slots]}
    return [sum(il * n_expert + e not in kept for il, es in enumerate(p) for e in es) for p in todo]


def misses_lru(todo, n_slots, n_expert):
    cache, out = OrderedDict(), []
    for p in todo:
        n = 0
        for il, es in enumerate(p):
            keys = [il * n_expert + e for e in es]
            if len(keys) > n_slots:
                raise ValueError(f"{len(keys)} experts dans une couche pour {n_slots} places")
            missing = [key for key in keys if key not in cache]
            for key in keys:
                cache[key] = None
                cache.move_to_end(key)
            # les experts de la couche en cours sont les plus récents : jamais évincés ici
            while len(cache) > n_slots:
                cache.popitem(last=False)
            n += len(missing)
        out.append(n)
    return out


def misses_classlru(todo, n_slots, n_expert, k):
    cache, out = upstream.ClassLRU(range(len(todo[0])), n_expert, n_slots), []
    for p in todo:
        n = 0
        for il, es in enumerate(p):
            n += cache.plan(il, es, len(es), 0, lambda _: 0)[0]
            cache.clock[il] += k - 1  # plan() a compté un token, la passe en contient k
        out.append(n)
    return out


def misses_optimal(todo, n_slots, n_expert):
    """Algorithme de Belady, avec droit de ne pas garder un expert : minimum possible de défauts."""
    seq = [(ip, il * n_expert + e) for ip, p in enumerate(todo) for il, es in enumerate(p) for e in es]
    never = len(seq)
    next_use, last = [never] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1):
        next_use[i] = last.get(seq[i][1], never)
        last[seq[i][1]] = i
    cached, heap, out = {}, [], [0] * len(todo)  # cached : expert -> sa prochaine utilisation
    for i, (ip, key) in enumerate(seq):
        out[ip] += key not in cached
        cached[key] = next_use[i]
        heapq.heappush(heap, (-next_use[i], key))
        while len(cached) > n_slots:
            nxt, victim = heapq.heappop(heap)
            if cached.get(victim) == -nxt:  # sinon, entrée périmée
                del cached[victim]
    return out


# Statistiques de routage (critères de M1.2)


def popularity(t: Trace) -> Counter:
    keys = t.ids + (np.arange(len(t.layers)) * t.n_expert)[None, :, None]
    return Counter(keys.ravel().tolist())


def coverage(calib: Trace, ev: Trace, fractions=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)) -> dict[float, float]:
    """Part des activations de `ev` servie par les x % d'experts les plus utilisés de `calib`."""
    total = len(calib.layers) * calib.n_expert
    order = [key for key, _ in popularity(calib).most_common()]
    pop = popularity(ev)
    n = sum(pop.values())
    return {f: sum(pop[key] for key in order[: round(f * total)]) / n for f in fractions}


def reuse(t: Trace) -> float:
    """Part des experts d'un token déjà choisis par le token précédent, dans la même couche."""
    a, b = t.ids[1:], t.ids[:-1]
    return float((a[..., :, None] == b[..., None, :]).any(-1).mean())


# Poids de la popularité, en nombre d'observations. Réglé sur du routage synthétique : plus bas, l'estimateur prend
# du bruit pour un lien entre couches et fait pire que la popularité seule ; plus haut, il rate les vrais liens.
SMOOTHING = 256


def next_layer_recall(calib: Trace, ev: Trace, m: int) -> tuple[float, float]:
    """Part des experts de la couche L+1 trouvés parmi m candidats : (depuis la couche L, par popularité seule)."""
    n_l, n_e = len(ev.layers), ev.n_expert
    if m > n_e:
        raise ValueError(f"{m} candidats pour {n_e} experts")
    hit = pop_hit = total = 0
    for il in range(n_l - 1):
        here, after = (np.zeros((len(calib.ids), n_e), np.float32) for _ in range(2))
        np.put_along_axis(here, calib.ids[:, il], 1, 1)
        np.put_along_axis(after, calib.ids[:, il + 1], 1, 1)
        base = (after.sum(0) + 1) / (len(after) + 2)
        # P(expert e' en L+1 | expert e en L), lissée vers la popularité, puis somme des log sur les 8 experts
        cond = np.log((here.T @ after + SMOOTHING * base) / (here.sum(0)[:, None] + SMOOTHING))
        score = cond[ev.ids[:, il]].sum(1) - (ev.ids.shape[2] - 1) * np.log(base)
        truth = ev.ids[:, il + 1]
        guess = np.argpartition(-score, m - 1, 1)[:, :m]
        hit += (truth[:, :, None] == guess[:, None, :]).any(-1).sum()
        pop_hit += np.isin(truth, np.argsort(-base)[:m]).sum()
        total += truth.size
    return float(hit / total), float(pop_hit / total)


@dataclass
class Result:
    policy: str
    gib: float
    n_slots: int
    tokens_per_pass: int
    misses_per_pass: float
    hit_rate: float
    mb_per_pass: float


_STATE: dict = {}


def _init(ids, n_expert, expert_bytes, pop, warmup):
    _STATE.update(ids=ids, n_expert=n_expert, expert_bytes=expert_bytes, pop=pop, warmup=warmup, todo={})


def _run(job) -> Result:
    policy, gib, k = job
    s = _STATE
    todo = s["todo"].setdefault(k, passes(s["ids"], k))
    n_slots = min(int(gib * 2**30 // s["expert_bytes"]), len(todo[0]) * s["n_expert"])
    args = (todo, n_slots, s["n_expert"])
    got = {
        "static": lambda: misses_static(*args, s["pop"]),
        "lru": lambda: misses_lru(*args),
        "classlru": lambda: misses_classlru(*args, k),
        "optimal": lambda: misses_optimal(*args),
    }[policy]()
    skip = s["warmup"] // k
    used = sum(len(es) for p in todo[skip:] for es in p)
    n = len(todo) - skip
    miss = sum(got[skip:])
    return Result(policy, gib, n_slots, k, miss / n, 1 - miss / used, miss / n * s["expert_bytes"] / 1e6)


POLICIES = ("static", "lru", "classlru", "optimal")


def simulate(ev: Trace, calib: Trace, gibs, ks, policies=POLICIES, warmup=0, workers=1) -> list[Result]:
    if (ev.layers, ev.n_expert, ev.expert_bytes) != (calib.layers, calib.n_expert, calib.expert_bytes):
        raise ValueError("les deux traces ne viennent pas du même modèle")
    if warmup + max(ks) > len(ev.ids):
        raise ValueError(f"trace trop courte : {len(ev.ids)} tokens de décodage pour {warmup} de mise en route")
    jobs = [(p, g, k) for k in ks for g in gibs for p in policies]
    state = (ev.ids, ev.n_expert, ev.expert_bytes, popularity(calib), warmup)
    if workers <= 1:
        _init(*state)
        return [_run(j) for j in jobs]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=state) as ex:
        return list(ex.map(_run, jobs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Simule un cache d'experts en VRAM sur des traces de routage.")
    ap.add_argument("trace", help="trace à rejouer (partie évaluation du corpus)")
    ap.add_argument("--calib", required=True, help="trace de calibration, d'autres sessions que la première")
    ap.add_argument("--gib", type=float, nargs="+", default=[4, 5, 6, 7, 8, 9, 10, 11], help="tailles du cache en Gio")
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 3], help="tokens par passe")
    ap.add_argument("--warmup", type=int, default=256, help="tokens rejoués sans être comptés")
    ap.add_argument("--pcie-gbs", type=float, help="débit PCIe MESURÉ en Go/s, pour estimer le temps des défauts")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--json", help="écrit aussi les résultats dans ce fichier")
    a = ap.parse_args(argv)
    if Path(a.trace).resolve() == Path(a.calib).resolve():
        ap.error("la trace de calibration doit être différente de la trace rejouée")

    ev, calib = load_trace(a.trace), load_trace(a.calib)
    print(f"{len(ev.ids)} tokens de décodage, {len(ev.layers)} couches x {ev.n_expert} experts de {ev.expert_bytes / 1e6:.2f} Mo")
    print(f"calibration : {len(calib.ids)} tokens de décodage\n")
    cov, rec = coverage(calib, ev), {m: next_layer_recall(calib, ev, m) for m in (8, 16, 32) if m <= ev.n_expert}
    print("| Experts les plus utilisés | " + " | ".join(f"{f:.0%}" for f in cov) + " |\n|---|" + "---|" * len(cov))
    print("| Activations servies | " + " | ".join(f"{v:.1%}" for v in cov.values()) + " |\n")
    print(f"Déjà choisis par le token précédent : {reuse(ev):.1%}")
    for m, (r, p) in rec.items():
        print(f"Couche L+1 devinée avec {m} candidats : {r:.1%} (popularité seule : {p:.1%})")

    results = simulate(ev, calib, a.gib, a.tokens, warmup=a.warmup, workers=a.workers)
    timed = a.pcie_gbs is not None
    print("\n| Tokens/passe | Cache (Gio) | Places | Politique | Défauts/passe | Servis | Mo/passe |" + (" ms/passe |" if timed else ""))
    print("|---|---|---|---|---|---|---|" + ("---|" if timed else ""))
    for r in results:
        ms = f" {r.mb_per_pass / a.pcie_gbs:.2f} |" if timed else ""
        print(f"| {r.tokens_per_pass} | {r.gib:g} | {r.n_slots} | {r.policy} | {r.misses_per_pass:.1f} | {r.hit_rate:.1%} | {r.mb_per_pass:.0f} |{ms}")
    if a.json:
        out = {"coverage": cov, "reuse": reuse(ev), "next_layer_recall": rec, "results": [asdict(r) for r in results]}
        Path(a.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
