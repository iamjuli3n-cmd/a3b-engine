"""Bench d'un serveur d'inférence (M0.3) : décodage, prefill, TTFT et VRAM.

Le script lance le serveur, mesure, l'arrête, puis affiche la ligne à copier dans
RESULTS.md. Il ne parle que HTTP, donc il mesurera notre moteur comme llama.cpp.

Usage (la commande du serveur suit `--`, sans --host ni --port) :
    python bench/bench_server.py --name "llama.cpp, cache 8 Gio" --prompt eval.txt \\
        --trace traces/session.jsonl --out bench/raw/llama-8g.json \\
        -- llama-server -m modele.gguf -c 66000 -ngl 99 -np 1 -lv 4 ...

Méthode :
- **Prompt** : les N premiers tokens d'un texte, identiques pour tous les moteurs. Rien n'est
  réutilisé d'une requête à l'autre (`cache_prompt: false`), donc chaque run mesure aussi le prefill.
- **Décodage** : `--n-predict` tokens en greedy, fin de texte ignorée. Le premier token vient du
  prefill : il n'est pas compté.
- **Runs** : un run de chauffe jeté, puis les profondeurs et les textes sont alternés. On garde la
  médiane par texte, puis la moyenne harmonique des textes (= tokens totaux / temps total).
- **TTFT** : la trace est rejouée dans l'ordre, une seule fois, et chaque réponse est coupée au premier
  token. La réponse enregistrée est donc à retraiter au tour suivant : léger pessimisme, le même
  pour tous les moteurs.
- **Contrôle** : les temps viennent du serveur, et sont comparés à l'horloge du client.

`-lv 4` fait écrire à llama.cpp le taux de succès de son cache d'experts à l'arrêt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import machine  # noqa: E402
import trace_replay  # noqa: E402

SPREAD_MAX = 0.03  # (max - min) / médiane au-delà de laquelle la mesure n'est pas jugée reproductible
CLOCK_GAP_MAX = 0.05  # écart toléré entre les temps du serveur et ceux du client
REPEAT_MAX = 0.5  # au-delà, le texte généré tourne en boucle


class BenchError(RuntimeError):
    pass


class Server:
    """Un serveur lancé pour la durée du bench."""

    def __init__(self, cmd: list[str], log: Path, start_timeout: float):
        if {"--host", "--port"} & set(cmd):
            raise BenchError("--host et --port sont choisis par le bench")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url, self.log = f"http://127.0.0.1:{port}", log
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0  # pour l'arrêt propre
        with open(log, "wb") as f:
            self.proc = subprocess.Popen([*cmd, "--host", "127.0.0.1", "--port", str(port)], stdout=f, stderr=f, creationflags=flags)
        try:
            self._wait_ready(start_timeout)
        except BaseException:
            self.stop()
            raise

    def _wait_ready(self, timeout: float) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise BenchError(f"le serveur s'est arrêté (code {self.proc.returncode}), voir {self.log}")
            try:
                if requests.get(self.url + "/health", timeout=5).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.2)
        raise BenchError(f"serveur pas prêt après {timeout:.0f} s, voir {self.log}")

    def call(self, path: str, body: dict | None = None, timeout: float = 3600) -> dict:
        r = requests.request("GET" if body is None else "POST", self.url + path, json=body, timeout=timeout)
        if r.status_code != 200:
            raise BenchError(f"{path} : réponse {r.status_code}, {r.text[:300]}")
        return r.json()

    def stop(self) -> None:
        """Arrêt propre d'abord : llama.cpp écrit alors les statistiques du cache d'experts."""
        if self.proc.poll() is None:
            self.proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def repeat_rate(tokens: list[int], n: int = 8) -> float:
    """Part des suites de n tokens déjà vues dans le texte généré."""
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def one_run(srv: Server, prompt: list[int], n_predict: int) -> dict:
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "ignore_eos": True, "cache_prompt": False, "return_tokens": True}
    t0 = time.perf_counter()
    r = srv.call("/completion", body)
    wall_ms = (time.perf_counter() - t0) * 1e3
    t = r["timings"]
    if (t["prompt_n"], t["predicted_n"]) != (len(prompt), n_predict):
        raise BenchError(f"{t['prompt_n']} tokens lus et {t['predicted_n']} générés, au lieu de {len(prompt)} et {n_predict}")
    out = {
        "decode_tps": (t["predicted_n"] - 1) / t["predicted_ms"] * 1e3,
        "prefill_tps": t["prompt_n"] / t["prompt_ms"] * 1e3,
        "clock_gap": wall_ms / (t["prompt_ms"] + t["predicted_ms"]) - 1,
        "repeat_rate": repeat_rate(r.get("tokens", [])),
    }
    if t.get("draft_n"):
        out["draft_n"], out["draft_accepted"] = t["draft_n"], t["draft_n_accepted"]
    return out


def spread(values: list[float]) -> float:
    return (max(values) - min(values)) / statistics.median(values)


def summarize(runs: list[dict]) -> dict:
    """Une profondeur : médiane par texte, puis moyenne harmonique des textes."""
    by_prompt: dict[int, list[dict]] = {}
    for r in runs:
        by_prompt.setdefault(r["prompt"], []).append(r)
    out = {}
    for key in ("decode_tps", "prefill_tps"):
        series = [[r[key] for r in rs] for rs in by_prompt.values()]
        out[key] = statistics.harmonic_mean([statistics.median(s) for s in series])
        out[key + "_spread"] = max(map(spread, series))
    out["repeat_rate"] = max(r["repeat_rate"] for r in runs)
    out["clock_gap"] = max((r["clock_gap"] for r in runs), key=abs)
    drafted = sum(r.get("draft_n", 0) for r in runs)
    out["draft_acceptance"] = sum(r.get("draft_accepted", 0) for r in runs) / drafted if drafted else None
    return out


def measure_ttft(srv: Server, trace: Path) -> dict:
    recs = [r for r in trace_replay.load(str(trace)) if r["method"] == "POST" and r["path"].split("?")[0] == "/v1/messages"]
    if not recs:
        raise BenchError(f"{trace} : aucune requête /v1/messages")
    times, refused = [], 0
    for rec in recs:
        r = trace_replay.replay(rec, srv.url, timeout=3600, stop_at_first_token=True)
        if r["t_first_token"] is None:
            refused += 1
        else:
            times.append(r["t_first_token"])
    if not times:
        raise BenchError(f"aucune des {len(recs)} requêtes de la trace n'a donné de token (contexte trop petit ?)")
    return {"requests": len(recs), "without_token": refused, "first_s": times[0], "median_s": statistics.median(times), "max_s": max(times)}


def cache_hit_rate(log: str) -> float | None:
    """Taux de succès du cache d'experts sur les petites passes (décodage), écrit par llama.cpp avec -lv 4."""
    found = re.findall(r"llama_moe_cache: ubatch .. 8: hits = (\d+), misses = (\d+)", log)
    hits, misses = (sum(int(f[i]) for f in found) for i in (0, 1))
    return hits / (hits + misses) if hits + misses else None


def alerts(result: dict) -> list[str]:
    out = []
    for depth, s in result["depths"].items():
        for key, label in (("decode_tps", "décodage"), ("prefill_tps", "prefill")):
            if s[key + "_spread"] > SPREAD_MAX:
                out.append(f"{label} à {depth} tokens : dispersion de {s[key + '_spread']:.1%}, au-dessus de {SPREAD_MAX:.0%}")
        if abs(s["clock_gap"]) > CLOCK_GAP_MAX:
            out.append(f"à {depth} tokens, le client mesure {s['clock_gap']:+.1%} par rapport au serveur")
        if s["repeat_rate"] > REPEAT_MAX:
            out.append(f"à {depth} tokens, le texte généré tourne en boucle ({s['repeat_rate']:.0%} de répétitions) : changer de prompt")
    t = result.get("ttft")
    if t and t["without_token"]:
        out.append(f"TTFT : {t['without_token']} requêtes sur {t['requests']} sans token")
    return out


def label(depth: int) -> str:
    return f"{depth // 1024}K" if depth % 1024 == 0 else str(depth)


def markdown_row(r: dict) -> str:
    d = {int(k): v for k, v in r["depths"].items()}
    decode = lambda n: f"{d[n]['decode_tps']:.1f}" if n in d else "—"  # noqa: E731
    main_depth = 32768 if 32768 in d else min(d)
    s, t = d[main_depth], r.get("ttft")
    notes = [f"{r['runs']} runs, dispersion {max(v['decode_tps_spread'] for v in d.values()):.1%}", f"prefill à {label(main_depth)}"]
    notes += [f"décodage à {label(n)} : {v['decode_tps']:.1f}" for n, v in d.items() if n not in (32768, 65536)]
    if s["draft_acceptance"] is not None:
        notes.append(f"brouillon accepté à {s['draft_acceptance']:.0%}")
    if r.get("cache_hit_rate") is not None:
        notes.append(f"cache d'experts : {r['cache_hit_rate']:.1%}")
    ttft = f"{t['median_s']:.2f} s (1er : {t['first_s']:.1f} s)" if t else "—"
    vram = f"{r['vram_mib'] / 1024:.1f} Gio" if r["vram_mib"] else "—"
    cells = [r["date"], r["build"], r["name"], decode(32768), decode(65536), f"{s['prefill_tps']:.0f}", ttft, vram, "—", " ; ".join(notes)]
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def bench(a: argparse.Namespace) -> dict:
    texts = [Path(p).read_text(encoding="utf-8") for p in a.prompt]
    out, log = Path(a.out), Path(a.out).with_suffix(".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    info, bad = machine.gpu(), machine.bench_warnings()
    for w in bad:
        print(f"ATTENTION : {w}")

    srv = Server(a.cmd, log, a.start_timeout)
    try:
        props = srv.call("/props")
        n_ctx = props["default_generation_settings"]["n_ctx"]
        if max(a.depth) + a.n_predict > n_ctx:
            raise BenchError(f"contexte de {n_ctx} tokens, il en faut {max(a.depth) + a.n_predict} (-c)")
        prompts = [srv.call("/tokenize", {"content": t, "add_special": True})["tokens"] for t in texts]
        for path, p in zip(a.prompt, prompts):
            if len(p) < max(a.depth):
                raise BenchError(f"{path} : {len(p)} tokens, il en faut {max(a.depth)}")

        one_run(srv, prompts[0][: min(a.depth)], a.n_predict)  # chauffe
        runs = []
        for i in range(a.runs):
            for depth in a.depth:
                for ip, p in enumerate(prompts):
                    r = one_run(srv, p[:depth], a.n_predict)
                    runs.append({"depth": depth, "prompt": ip, **r})
                    print(f"run {i + 1}/{a.runs}, {depth} tokens, texte {ip + 1} : décodage {r['decode_tps']:.1f} tok/s, prefill {r['prefill_tps']:.0f} tok/s", flush=True)
        ttft = measure_ttft(srv, Path(a.trace)) if a.trace else None
        vram = machine.gpu().get("memory.used")
    finally:
        srv.stop()

    used, before = (int(v) if v and v.isdigit() else 0 for v in (vram, info.get("memory.used")))
    result = {
        "name": a.name,
        "date": date.today().isoformat(),
        "build": props.get("build_info", "?"),
        "command": machine.scrub(" ".join(a.cmd)),
        "gpu": info,
        "conditions": bad,
        "vram_mib": max(used - before, 0),
        "vram_before_mib": before,
        "n_predict": a.n_predict,
        "runs": a.runs,
        "prompts": [{"file": Path(p).name, "sha256": hashlib.sha256(t.encode()).hexdigest()} for p, t in zip(a.prompt, texts)],
        "depths": {str(d): summarize([r for r in runs if r["depth"] == d]) for d in a.depth},
        "ttft": ttft,
        "cache_hit_rate": cache_hit_rate(log.read_text(encoding="utf-8", errors="replace")),
        "all_runs": runs,
    }
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        argv, cmd = argv, []
    else:
        cut = argv.index("--")
        argv, cmd = argv[:cut], argv[cut + 1 :]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], usage="%(prog)s [options] -- commande du serveur")
    ap.add_argument("--name", required=True, help="nom de la configuration dans RESULTS.md")
    ap.add_argument("--prompt", required=True, action="append", help="texte d'où viennent les prompts (option répétable)")
    ap.add_argument("--depth", type=int, nargs="+", default=[32768, 65536], help="tailles de prompt, en tokens")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--trace", help="trace de trace_proxy.py à rejouer pour le TTFT")
    ap.add_argument("--start-timeout", type=float, default=900, help="secondes laissées au chargement du modèle")
    ap.add_argument("--out", required=True, help="résultats complets en JSON (le journal du serveur va à côté)")
    a = ap.parse_args(argv)
    a.cmd = cmd
    if not cmd:
        ap.error("il manque la commande du serveur après --")
    if a.runs < 1 or a.n_predict < 2 or min(a.depth) < 1:
        ap.error("--runs, --n-predict ou --depth trop petit")
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        r = bench(a)
    except (BenchError, requests.RequestException, OSError, ValueError) as e:
        print(f"ÉCHEC : {e}")
        return 1
    print()
    for w in alerts(r):
        print(f"ATTENTION : {w}")
    print(markdown_row(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
