"""Règle n°2, niveau 3 (D-026) : à routage libre, comparer au bruit de llama.cpp.

Sur ce modèle, un arrondi peut changer les experts choisis. llama.cpp comparé à
lui-même (CPU contre CUDA) s'écarte donc déjà de zéro : c'est le **plancher de
bruit**. Un moteur est accepté si :
- sa KLD moyenne est <= 1,2 fois ce plancher ;
- sa perplexité est à +/- 1 % de celle de la référence.

Usage :
    python tools/noise_floor.py measure cpu.bin cuda.bin --out plancher.json
    python tools/noise_floor.py check   cpu.bin moteur.bin --floor plancher.json

Les fichiers .bin viennent de `llama-perplexity --kl-divergence-base` (voir
llama_logits.py). Le contrôle doit utiliser la **même référence** que la mesure.

La KLD suit la formule de llama.cpp (`perplexity.cpp:220-234`) : les tokens de
probabilité < e^-16 sont ignorés. Le stockage sur 16 bits décale la KLD moyenne
d'environ 1e-5, et celle d'une position de 4e-4 au plus (mesuré sur des logits
synthétiques, vocabulaire réel). C'est négligeable ici (plancher attendu de 0,01
à 0,05), mais trop grossier pour le seuil de 1e-4 du niveau 2 : pour lui,
utiliser logits_compare.py avec des logits complets.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass

import numpy as np

from llama_logits import LlamaLogits

KLD_FACTOR = 1.2  # D-026 : KLD <= 1,2 x plancher
PPL_TOLERANCE = 0.01  # D-026 : perplexité à +/- 1 %


@dataclass
class Measure:
    corpus_id: str
    n_ctx: int
    n_chunk: int
    n_positions: int
    kld_mean: float
    kld_stderr: float  # entre blocs : les positions d'un même bloc ne sont pas indépendantes
    kld_p99: float
    kld_max: float
    top1_rate: float
    ppl_ref: float
    ppl_test: float

    @property
    def ppl_ratio(self) -> float:
        return self.ppl_test / self.ppl_ref


def kld_rows(lp_ref: np.ndarray, lp_test: np.ndarray) -> np.ndarray:
    """KL(ref || test) par position, comme llama.cpp : seulement où log p_ref > -16."""
    p = np.exp(lp_ref)
    p[lp_ref <= -16.0] = 0.0
    return np.einsum("ij,ij->i", p, lp_ref - lp_test, dtype=np.float64)


def measure(ref: LlamaLogits, test: LlamaLogits, block: int = 64) -> Measure:
    if ref.corpus_id != test.corpus_id:
        raise ValueError("les deux fichiers ne portent pas sur le même texte ou le même découpage (-c, --chunks)")
    n = ref.n_positions
    kld, same = np.empty(n), np.empty(n, bool)
    nll_ref, nll_test = np.empty(n), np.empty(n)
    for s in range(0, n, block):
        e = min(s + block, n)
        a, b = ref.log_probs(s, e), test.log_probs(s, e)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError(f"valeurs non finies entre les positions {s} et {e}")
        rows, tgt = np.arange(e - s), ref.targets[s:e]
        kld[s:e] = kld_rows(a, b)
        same[s:e] = a.argmax(1) == b.argmax(1)
        nll_ref[s:e], nll_test[s:e] = -a[rows, tgt], -b[rows, tgt]
    per_chunk = kld.reshape(ref.n_chunk, -1).mean(1)
    stderr = per_chunk.std(ddof=1) / np.sqrt(ref.n_chunk) if ref.n_chunk > 1 else float("nan")
    return Measure(
        corpus_id=ref.corpus_id,
        n_ctx=ref.n_ctx,
        n_chunk=ref.n_chunk,
        n_positions=n,
        kld_mean=float(kld.mean()),
        kld_stderr=float(stderr),
        kld_p99=float(np.percentile(kld, 99)),
        kld_max=float(kld.max()),
        top1_rate=float(same.mean()),
        ppl_ref=float(np.exp(nll_ref.mean())),
        ppl_test=float(np.exp(nll_test.mean())),
    )


def check(m: Measure, floor: Measure) -> list[str]:
    """Raisons d'échec au niveau 3 ; liste vide = accepté."""
    if m.corpus_id != floor.corpus_id:
        raise ValueError("le plancher a été mesuré sur un autre texte ou un autre découpage")
    reasons = []
    limit = KLD_FACTOR * floor.kld_mean
    if not m.kld_mean <= limit:
        reasons.append(f"KLD moyenne {m.kld_mean:.4g} > {limit:.4g} ({KLD_FACTOR} x plancher)")
    if not abs(m.ppl_ratio - 1) <= PPL_TOLERANCE:
        reasons.append(f"perplexité à {m.ppl_ratio - 1:+.2%} de la référence")
    return reasons


def show(m: Measure) -> None:
    print(f"corpus       : {m.corpus_id}, {m.n_chunk} blocs de {m.n_ctx} tokens, {m.n_positions} positions")
    print(f"KLD moyenne  : {m.kld_mean:.5f} (erreur type entre blocs : {m.kld_stderr:.5f})")
    print(f"KLD p99 / max: {m.kld_p99:.4f} / {m.kld_max:.4f}")
    print(f"top-1        : {m.top1_rate:.2%}")
    print(f"perplexité   : {m.ppl_ref:.4f} -> {m.ppl_test:.4f} ({m.ppl_ratio - 1:+.2%})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Règle n°2, niveau 3 : plancher de bruit et contrôle.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("measure", help="mesurer le plancher : llama.cpp contre lui-même")
    p.add_argument("ref")
    p.add_argument("test")
    p.add_argument("--out", required=True, help="fichier JSON du plancher")
    p = sub.add_parser("check", help="contrôler un moteur face au plancher")
    p.add_argument("ref")
    p.add_argument("test")
    p.add_argument("--floor", required=True, help="fichier JSON écrit par measure")
    a = ap.parse_args(argv)

    m = measure(LlamaLogits(a.ref), LlamaLogits(a.test))
    show(m)
    if a.cmd == "measure":
        if abs(m.ppl_ratio - 1) > PPL_TOLERANCE:
            print("ATTENTION    : le plancher sort lui-même de +/- 1 % en perplexité. Corpus trop court ?")
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(asdict(m), f, indent=2)
        print(f"plancher écrit dans {a.out}")
        return 0
    with open(a.floor, encoding="utf-8") as f:
        reasons = check(m, Measure(**json.load(f)))
    print("RÉSULTAT     : " + ("OK" if not reasons else "ÉCHEC : " + "; ".join(reasons)))
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
