"""Comparaison de logits : vérifie la Règle n°2 (CLAUDE.md).

Entrées : deux matrices de logits de même forme [n_positions, n_vocab]
- `ref`  : la référence (llama.cpp sur le Q4_K_M) ;
- `test` : notre moteur (ou la référence Python).

Pour chaque position on calcule :
- top-1 : argmax(ref) == argmax(test) ;
- KL(P_ref || P_test) = sum_v P_ref(v) * (log P_ref(v) - log P_test(v)),
  avec P = softmax(logits). Direction : la référence est la « vraie »
  distribution, comme `llama-perplexity --kl-divergence`.

Puis on agrège : taux de top-1 identiques, KLD moyenne (et max, p99).
Seuils de la Règle n°2 : top-1 >= 99,5 % et KLD moyenne < 1e-4.

Tous les calculs sont faits en float64, par blocs de positions pour borner
la mémoire (vocab 248 320 : 1 000 positions en float32 = ~1 Go).

Usage CLI :
    python tools/logits_compare.py ref.npy test.npy [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass

import numpy as np

TOP1_MIN = 0.995  # Règle n°2 : top-1 identique sur >= 99,5 % des positions
KLD_MEAN_MAX = 1e-4  # Règle n°2 : KL divergence moyenne < 1e-4


def log_softmax(x: np.ndarray) -> np.ndarray:
    """log softmax stable sur le dernier axe, en float64.

    On soustrait le max avant l'exponentielle : exp(x - max) <= 1, donc pas de
    débordement, et le résultat est mathématiquement identique.
    """
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))


def kld_per_position(ref: np.ndarray, test: np.ndarray) -> np.ndarray:
    """KL(P_ref || P_test) pour chaque ligne. Retourne un vecteur [n_positions]."""
    lp_ref = log_softmax(ref)
    lp_test = log_softmax(test)
    p_ref = np.exp(lp_ref)
    kld = np.sum(p_ref * (lp_ref - lp_test), axis=-1)
    # la KL est >= 0 en théorie ; l'arrondi peut donner -1e-17 : on borne à 0
    return np.maximum(kld, 0.0)


@dataclass
class Report:
    n_positions: int
    top1_rate: float
    kld_mean: float
    kld_max: float
    kld_p99: float
    passed: bool
    reasons: list[str]


def compare(ref: np.ndarray, test: np.ndarray, block: int = 256) -> Report:
    """Compare deux matrices de logits [n_positions, n_vocab] selon la Règle n°2."""
    ref = np.asarray(ref)
    test = np.asarray(test)
    if ref.shape != test.shape or ref.ndim != 2:
        raise ValueError(f"formes incompatibles : ref {ref.shape}, test {test.shape} (attendu [n_pos, n_vocab])")
    n = ref.shape[0]
    if n == 0:
        raise ValueError("aucune position à comparer")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(test))):
        raise ValueError("logits non finis (NaN ou inf)")

    klds = np.empty(n, dtype=np.float64)
    same_top1 = np.empty(n, dtype=bool)
    for s in range(0, n, block):
        r, t = ref[s : s + block], test[s : s + block]
        klds[s : s + block] = kld_per_position(r, t)
        same_top1[s : s + block] = np.argmax(r, axis=-1) == np.argmax(t, axis=-1)

    top1 = float(np.mean(same_top1))
    kmean = float(np.mean(klds))
    reasons = []
    if top1 < TOP1_MIN:
        reasons.append(f"top-1 {top1:.4%} < {TOP1_MIN:.1%}")
    if not kmean < KLD_MEAN_MAX:
        reasons.append(f"KLD moyenne {kmean:.3e} >= {KLD_MEAN_MAX:.0e}")
    return Report(
        n_positions=n,
        top1_rate=top1,
        kld_mean=kmean,
        kld_max=float(np.max(klds)),
        kld_p99=float(np.percentile(klds, 99)),
        passed=not reasons,
        reasons=reasons,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare deux fichiers de logits .npy selon la Règle n°2.")
    ap.add_argument("ref", help="logits de référence (llama.cpp), .npy [n_pos, n_vocab]")
    ap.add_argument("test", help="logits à vérifier, .npy de même forme")
    ap.add_argument("--json", action="store_true", help="sortie JSON")
    a = ap.parse_args(argv)

    rep = compare(np.load(a.ref, mmap_mode="r"), np.load(a.test, mmap_mode="r"))
    if a.json:
        print(json.dumps(asdict(rep), indent=2))
    else:
        print(f"positions    : {rep.n_positions}")
        print(f"top-1        : {rep.top1_rate:.4%}  (seuil {TOP1_MIN:.1%})")
        print(f"KLD moyenne  : {rep.kld_mean:.3e}  (seuil < {KLD_MEAN_MAX:.0e})")
        print(f"KLD p99 / max: {rep.kld_p99:.3e} / {rep.kld_max:.3e}")
        print("RÉSULTAT     : " + ("OK" if rep.passed else "ÉCHEC : " + "; ".join(rep.reasons)))
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
