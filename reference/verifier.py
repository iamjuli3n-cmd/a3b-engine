"""Dit où en est la référence Python, étape par étape (issue #21).

    python reference/verifier.py            # s'arrête à la première étape à revoir
    python reference/verifier.py --tout     # toutes les étapes

Chaque étape reçoit les **bonnes** entrées, tirées du corrigé : une erreur à l'étape 3 ne fausse pas
l'étape 5. Le corrigé vient des calculs de llama.cpp (tools/make_golden.py), sur le modèle miniature.
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "tools")]

import mini_model as mm  # noqa: E402

GOLDEN = ROOT / "reference/golden/couche0.npz"
TOLERANCE = 1e-5  # écart relatif ; une solution en float32 fait ~1e-6


@dataclass
class Result:
    title: str
    state: str = "juste"  # juste, faux, à écrire
    lines: list[str] = field(default_factory=list)

    def fail(self, line: str) -> None:
        self.state = "faux"
        self.lines.append("  ✗ " + line)

    def compare(self, name: str, mine, ref: np.ndarray) -> None:
        """Compare une valeur au corrigé, et explique ce qui cloche."""
        if mine is None:
            return self.fail(f"{name} : rien n'est renvoyé (None)")
        mine = np.asarray(mine)
        if mine.shape != ref.shape:
            return self.fail(f"{name} : forme {list(mine.shape)}, attendu {list(ref.shape)}")
        if not np.isfinite(mine).all():
            return self.fail(f"{name} : contient des NaN ou des infinis")
        gap = float(np.abs(mine.astype(np.float64) - ref).max() / max(np.abs(ref).max(), 1e-30))
        if gap > TOLERANCE:
            return self.fail(f"{name} : écart relatif {gap:.1e} (toléré : {TOLERANCE:.0e})")
        self.lines.append(f"  ✓ {name} : écart {gap:.0e}")


def mini_path(folder: Path) -> Path:
    path = folder / "mini.gguf"
    mm.write_gguf(path, mm.load_structure(mm.CORE), mm.MINI["block_count"], seed=0, as_f32=True)
    return path


def true_weights() -> tuple[dict, dict]:
    """(hp, poids) du modèle miniature, sans passer par le fichier. Générés, donc rien à lire ici."""
    s = mm.load_structure(mm.CORE)
    hp = mm.mini_hparams(mm.hparams(s), mm.MINI["block_count"])
    tensors = mm.tensor_list(s, hp, mm.N_VOCAB, lambda layers: [i for i in layers if i < mm.MINI["block_count"]])
    return hp, {name: mm.random_tensor(name, shape, 0) for name, shape, _ in tensors}


class Checker:
    def __init__(self, blocks):
        self.b = blocks
        self.g = dict(np.load(GOLDEN))
        self.hp, self.W = true_weights()

    def _notes(self, r: Result, prefix: str):
        """Fonction `note` à passer au bloc : compare au fil de l'eau."""
        seen = set()

        def note(symbol, value):
            key = f"{prefix}/{symbol}"
            if key not in self.g:
                return r.lines.append(f"  · {symbol} : pas dans le corrigé, ignoré")
            if key in seen:  # noté à chaque tour d'une boucle : seule la première valeur compte
                return None
            seen.add(key)
            ref = self.g[key]
            if symbol == "E":  # l'ordre des experts choisis est libre
                value, ref = np.sort(np.asarray(value), axis=-1), np.sort(ref, axis=-1)
            r.compare(symbol, value, ref)

        return note

    # --------------------------------------------------------------- étapes

    def load_gguf(self, r: Result) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            hp, W = self.b.load_gguf(str(mini_path(Path(tmp))))
            W = {k: np.array(v) for k, v in W.items()}  # copie : libère le fichier sous Windows
        for k in ("embedding_length", "ssm.state_size", "attention.layer_norm_rms_epsilon"):
            if k not in hp:
                return r.fail(f"hp : la clé « {k} » manque (sans le préfixe « qwen4exp. »)")
            if hp[k] != self.hp[k] and not np.isclose(hp[k], self.hp[k]):
                return r.fail(f"hp[{k!r}] vaut {hp[k]!r}, attendu {self.hp[k]!r}")
        missing = self.W.keys() - W.keys()
        if missing:
            return r.fail(f"{len(missing)} tenseurs manquent, par exemple {min(missing)}")
        for name, ref in self.W.items():
            if W[name].dtype != np.float32:
                return r.fail(f"{name} : type {W[name].dtype}, attendu float32")
            if W[name].shape != ref.shape:
                return r.fail(f"{name} : forme {list(W[name].shape)}, attendu {list(ref.shape)}")
            if not np.array_equal(W[name], ref):
                return r.fail(f"{name} : bonnes dimensions, mais valeurs différentes")
        r.lines.append(f"  ✓ {len(self.W)} tenseurs identiques")

    def rms_norm(self, r: Result) -> None:
        r.compare("[3, 4]", self.b.rms_norm(np.array([[3, 4]], np.float32)), np.array([[3, 4]], np.float32) / np.sqrt(np.float32(12.5)))
        zero = self.b.rms_norm(np.zeros((1, 8), np.float32))
        if not np.isfinite(zero).all():
            r.fail("vecteur nul : la division par zéro n'est pas évitée")
        n = self.g["attn/n"].reshape(-1, 4, 256) / self.W["blk.0.hc_attn_norm.weight"].reshape(4, 256)
        r.compare("embedding", self.b.rms_norm(self.g["embedding"]), n[:, 0])

    def hc_mix(self, r: Result) -> None:
        R = np.repeat(self.g["embedding"][:, None], 4, axis=1)
        for p, prefix, state in (("blk.0.hc_attn_", "attn", R), ("blk.0.hc_ffn_", "ffn", self.g["R_milieu"])):
            note = self._notes(r, prefix) if prefix == "attn" else lambda symbol, value: None
            x, w = self.b.hc_mix(state.copy(), self.W, p, note)
            r.compare(f"x ({p}*)", x, self.g[f"{prefix}/x"])
            r.compare(f"w ({p}*)", w, self.g[f"{prefix}/w"])

    def hc_combine(self, r: Result) -> None:
        R = np.repeat(self.g["embedding"][:, None], 4, axis=1)
        before = R.copy()
        r.compare("R", self.b.hc_combine(R, self.g["dn/y"], self.g["attn/w"]), self.g["R_milieu"])
        if not np.array_equal(R, before):
            r.fail("le R reçu a été modifié sur place : renvoie un nouveau tableau")

    def deltanet(self, r: Result) -> None:
        y = self.b.deltanet(self.g["attn/x"].copy(), self.W, "blk.0.", self.hp, self._notes(r, "dn"))
        r.compare("y", y, self.g["dn/y"])

    def moe(self, r: Result) -> None:
        y = self.b.moe(self.g["ffn/x"].copy(), self.W, "blk.0.", self.hp, self._notes(r, "moe"))
        r.compare("y", y, self.g["moe/y"])

    def layer(self, r: Result) -> None:
        R = np.repeat(self.W["token_embd.weight"][self.g["tokens"]][:, None], 4, axis=1)
        r.compare("R en sortie de couche", self.b.layer(R, self.W, 0, self.hp), self.g["R_sortie"])

    STEPS = ("load_gguf", "rms_norm", "hc_mix", "hc_combine", "deltanet", "moe", "layer")

    def run(self, step: str) -> Result:
        r = Result(f"Étape {self.STEPS.index(step) + 1}/{len(self.STEPS)} — {step}")
        try:
            getattr(self, step)(r)
        except NotImplementedError:
            r.state = "à écrire"
        except Exception as e:  # noqa: BLE001 — l'erreur vient du code à vérifier : on montre où
            frames = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).name == "blocks.py"]
            where = f" (blocks.py, ligne {frames[-1].lineno} : {frames[-1].line})" if frames else ""
            r.fail(f"{type(e).__name__} : {e}{where}")
        return r


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    sys.stdout.reconfigure(encoding="utf-8")
    import blocks

    checker = Checker(blocks)
    for step in Checker.STEPS:
        r = checker.run(step)
        print(f"{r.title} : {r.state}")
        print("\n".join(r.lines), end="\n" if r.lines else "")
        if r.state != "juste" and "--tout" not in argv:
            if r.state == "faux":
                print("\nCommence par la première ligne ✗ : les suivantes en découlent souvent.")
            else:
                print(f"\nProchaine étape : écrire `{step}` dans reference/blocks.py. Énoncé : reference/README.md")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
