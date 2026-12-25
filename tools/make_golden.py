"""Fabrique le corrigé chiffré de la référence Python : reference/golden/couche0.npz (issue #21).

    python tools/make_golden.py chemin/vers/dump_tensors

Les valeurs viennent des calculs de llama.cpp sur le modèle miniature en F32 (processeur), renommées
avec les symboles de la fiche. Aucune solution ici : seulement des nombres.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import mini_model as mm

OUT = Path(__file__).resolve().parents[1] / "reference/golden/couche0.npz"
TEXT = "def aire(r):\n    return r"  # un token par octet dans le vocabulaire miniature


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mm.write_gguf(root / "m.gguf", mm.load_structure(mm.CORE), mm.MINI["block_count"], seed=0, as_f32=True)
        tokens = np.frombuffer(TEXT.encode(), np.uint8).astype(np.int32)
        (root / "t.txt").write_text(" ".join(map(str, tokens)))
        subprocess.run([sys.argv[1], root / "m.gguf", root / "t.txt", root / "d", "--match", "-0$|^model.input_embed$"], check=True)

        n = len(tokens)

        def get(name: str, k: int = 0, *shape: int) -> np.ndarray:
            a = np.load(root / f"d/p000/{name}.{k}.npy")
            return a.reshape(n, *shape) if shape else a

        g = {
            "tokens": tokens,
            "embedding": get("model.input_embed", 0, 256),
            # mélange avant le DeltaNet
            "attn/n": get("hc_norm-0", 0, 1024),
            "attn/G": sigmoid(get("hc_gate-0", 0, 4, 256)),
            "attn/x": get("hc_mixed-0", 0, 256),
            "attn/w": 2 * sigmoid(get("hc_inject-0", 0, 4)),
            # DeltaNet
            "dn/qkv_z": get("linear_attn_qkvz-0", 0, 768),
            "dn/u": get("conv_output_silu-0", 0, 512),
            "dn/q": get("q_conv_predelta-0", 0, 4, 32),
            "dn/k": get("k_conv_predelta-0", 0, 4, 32),
            "dn/v": get("v_conv_predelta-0", 0, 8, 32),
            "dn/beta": get("beta_sigmoid-0", 0, 8),
            "dn/g": get("gate-0", 0, 8),
            "dn/S": get("new_state-0").reshape(8, 32, 32).transpose(0, 2, 1),  # llama.cpp garde S transposé
            "dn/o": get("attn_output-0", 0, 8, 32),
            "dn/y": get("linear_attn_out-0", 0, 256),
            "R_milieu": get("hc_combine-0", 0, 4, 256),
            # mélange avant le MoE
            "ffn/x": get("hc_mixed-0", 1, 256),
            "ffn/w": 2 * sigmoid(get("hc_inject-0", 1, 4)),
            # MoE
            "moe/p": get("ffn_moe_probs-0", 0, 16),
            "moe/E": get("ffn_moe_topk-0", 0, 4),
            "moe/a": get("ffn_moe_weights_norm-0", 0, 4),
            "moe/routes": get("ffn_moe_out-0", 0, 256),
            "moe/partage": get("ffn_shexp_gated-0", 0, 256),
            "moe/y": get("ffn_out-0", 0, 256),
            "R_sortie": get("l_last-0", 0, 4, 256),
        }
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **{k: v.astype(np.int32 if v.dtype.kind == "i" else np.float32) for k, v in g.items()})
    print(f"{OUT} : {len(g)} tableaux, {OUT.stat().st_size / 1e3:.0f} Ko, {n} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
