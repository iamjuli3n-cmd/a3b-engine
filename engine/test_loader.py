"""Tests du chargeur C++ (issue #23), à travers a3b-inspect. Il faut l'avoir compilé, voir engine/README.md.

Le programme est cherché dans build/, ou donné par la variable A3B_INSPECT.
"""

import os
import random
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType

import mini_model as mm

ROOT = Path(__file__).resolve().parents[1]
FOUND = sorted((ROOT / "build").glob("**/a3b-inspect*"), key=lambda p: p.stat().st_mtime)
FOUND = [p for p in FOUND if p.is_file() and p.suffix in ("", ".exe")]
EXE = Path(os.environ["A3B_INSPECT"]).resolve(strict=True) if "A3B_INSPECT" in os.environ else FOUND[-1] if FOUND else None
pytestmark = pytest.mark.skipif(not EXE, reason="a3b-inspect n'est pas compilé")

U32, I32, U16, U64, ARRAY = (int(GGUFValueType[t]) for t in ("UINT32", "INT32", "UINT16", "UINT64", "ARRAY"))
BF16 = int(GGMLQuantizationType.BF16)


def text(s: str) -> bytes:
    return struct.pack("<Q", len(s.encode())) + s.encode()


class Draft:
    """Un GGUF à modifier librement, y compris de travers, puis à écrire octet par octet."""

    def __init__(self, structure: Path):
        """Modèle miniature, avec les types du vrai fichier et des octets au hasard en guise de poids."""
        s = mm.load_structure(structure)
        hp = mm.mini_hparams(mm.hparams(s), mm.MINI["block_count"])
        trunk, real = mm.MINI["block_count"], mm.hparams(s)["block_count"]
        self.keys: dict[str, bytes] = {}  # clé -> type et valeur, tels qu'écrits dans le fichier
        for key, meta in s["metadata"].items():
            self.set(key, hp.get(key.removeprefix("qwen4exp."), meta["value"]), meta["type"])
        mtp = "nextn_predict_layers" in hp
        layers = (lambda _: [trunk]) if mtp else (lambda ls: [i for i in ls if i < trunk])
        assert real == (41 if mtp else 40)
        rng = np.random.default_rng(0)
        self.tensors = []  # [nom, dimensions, numéro de type, octets]
        for name, shape, kind in mm.tensor_list(s, hp, mm.N_VOCAB, layers):
            block, size = GGML_QUANT_SIZES[GGMLQuantizationType[kind]]
            n = int(np.prod(shape)) // block * size
            self.tensors.append([name, list(shape), int(GGMLQuantizationType[kind]), rng.bytes(n)])
        self.offsets: dict[str, int] = {}  # positions imposées, pour les tests

    def set(self, key: str, value, kind: str) -> None:
        kind, _, sub = kind.partition(":")
        fmt = {"UINT16": "H", "UINT32": "I", "INT32": "i", "UINT64": "Q", "FLOAT32": "f", "BOOL": "?"}
        if kind == "STRING":
            raw = text(value)
        elif kind == "ARRAY":
            raw = struct.pack("<IQ", int(GGUFValueType[sub]), len(value)) + struct.pack(f"<{len(value)}{fmt[sub]}", *value)
        else:
            raw = struct.pack("<" + fmt[kind], value)
        self.keys[key] = struct.pack("<I", int(GGUFValueType[kind])) + raw

    def tensor(self, name: str) -> list:
        return next(t for t in self.tensors if t[0] == name)

    def header(self, pad_dims: bool = False) -> bytes:
        out = [b"GGUF", struct.pack("<IQQ", 3, len(self.tensors), len(self.keys))]
        out += [text(k) + v for k, v in self.keys.items()]
        position = 0
        for name, shape, kind, data in self.tensors:
            dims = shape + [1] * (4 - len(shape)) if pad_dims else shape
            out.append(text(name) + struct.pack(f"<I{len(dims)}q", len(dims), *dims))
            out.append(struct.pack("<IQ", kind, self.offsets.get(name, position)))
            position += -(-len(data) // 32) * 32
        raw = b"".join(out)
        return raw + bytes(-len(raw) % 32)

    def write(self, path: Path, **kw) -> Path:
        with path.open("wb") as f:
            f.write(self.header(**kw))
            for t in self.tensors:
                f.write(t[3] + bytes(-len(t[3]) % 32))
        return path


def inspect(path: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([EXE, path, *args], capture_output=True, encoding="utf-8", errors="replace", timeout=30)


def refused(path: Path, *args: str) -> str:
    r = inspect(path, *args)
    assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)  # 1 : refus propre ; autre chose : plantage
    assert r.stderr.startswith("ÉCHEC : ")
    return r.stderr


@pytest.fixture
def draft():
    return Draft(mm.CORE)


# ------------------------------------------------------------------ fichiers valides


@pytest.mark.parametrize("structure", [mm.CORE, mm.MTP], ids=["modèle", "mtp"])
@pytest.mark.parametrize("pad_dims", [False, True], ids=["dims-courtes", "4-dims"])
def test_identique_au_lecteur_python(tmp_path, structure, pad_dims):
    path = Draft(structure).write(tmp_path / "é à.gguf", pad_dims=pad_dims)  # nom avec accents et espace
    r = inspect(path, "--checksum")
    assert r.returncode == 0, r.stderr
    mine = [line.split("\t") for line in r.stdout.splitlines()]
    reader = GGUFReader(path)
    theirs = []
    for t in reader.tensors:
        dims = [int(n) for n in t.shape] + [1] * (4 - len(t.shape))
        crc = zlib.crc32(t.data.tobytes())
        theirs.append([t.name, t.tensor_type.name, *map(str, dims), "0", str(int(t.data_offset)), str(int(t.n_bytes)), f"{crc:08x}"])
    assert mine == theirs


def split(draft: Draft, folder: Path, sizes: list[int]) -> list[Path]:
    """Découpe comme le vrai fichier : le premier morceau garde les clés, et souvent aucun tenseur."""
    keys, tensors, paths = dict(draft.keys), draft.tensors, []
    total = len(tensors)
    for i, n in enumerate(sizes):
        draft.keys = keys if i == 0 else {}
        draft.set("split.no", i, "UINT16")
        draft.set("split.count", len(sizes), "UINT16")
        draft.set("split.tensors.count", total, "INT32")
        draft.tensors, tensors = tensors[:n], tensors[n:]
        paths.append(draft.write(folder / f"m-{i + 1:05d}-of-{len(sizes):05d}.gguf"))
    return paths


def test_modele_en_morceaux(tmp_path, draft):
    whole = inspect(draft.write(tmp_path / "entier.gguf"), "--checksum").stdout.splitlines()
    a, b, c = split(draft, tmp_path, [0, 50, 10**6])
    r = inspect(a, "--checksum")
    assert r.returncode == 0, r.stderr
    rows = [line.split("\t") for line in r.stdout.splitlines()]
    assert [(x[0], x[-1]) for x in rows] == [(x.split("\t")[0], x.split("\t")[-1]) for x in whole]
    assert [x[6] for x in rows] == ["1"] * 50 + ["2"] * (len(rows) - 50)

    assert "ouvre le premier" in refused(b)
    saved = c.read_bytes()
    c.write_bytes(b.read_bytes())
    assert "pas le morceau 3 sur 3" in refused(a)
    c.unlink()
    assert "m-00003-of-00003.gguf : ouverture impossible" in refused(a)
    c.write_bytes(saved[: len(saved) // 2])
    assert "m-00003-of-00003.gguf : fichier incomplet" in refused(a)


# ------------------------------------------------------------------ fichiers incompatibles (D-025)


def test_hyperparametres_refuses(tmp_path, draft):
    draft.set("qwen4exp.expert_count", 128, "UINT32")
    draft.set("qwen4exp.rope.freq_base", 1e6, "FLOAT32")
    draft.set("qwen4exp.attention.recurrent_layers", [True] * 8, "ARRAY:BOOL")
    draft.set("qwen4exp.ssm.state_size", "32", "STRING")
    draft.set("qwen4exp.rope.scaling.factor", 2.0, "FLOAT32")
    del draft.keys["qwen4exp.expert_used_count"]
    message = refused(draft.write(tmp_path / "m.gguf"))
    for part in ("expert_count vaut 128, attendu 16", "rope.freq_base vaut 1e+06, attendu 1e+07", "recurrent_layers vaut [1, 1", "ssm.state_size : un entier", "rope.scaling.factor : clé inconnue", "expert_used_count absente"):
        assert part in message


def test_autre_architecture(tmp_path, draft):
    draft.set("general.architecture", "llama", "STRING")
    assert "architecture « llama »" in refused(draft.write(tmp_path / "m.gguf"))


def test_table_ple_incoherente(tmp_path, draft):
    draft.set("qwen4exp.ple.head_offsets", [0, 5, 10, 15, 20, 25, 30, 35], "ARRAY:UINT64")
    assert "ne se suivent pas, à la tête 1" in refused(draft.write(tmp_path / "m.gguf"))


def test_tenseurs_refuses(tmp_path, draft):
    draft.tensors.remove(draft.tensor("blk.2.ssm_a"))
    draft.tensors.append(["v.patch_embd.weight", [32], 0, bytes(128)])
    t = draft.tensor("blk.3.attn_k.weight")
    t[1] = t[1][::-1]  # [256, 128] : même taille, mauvais sens
    t = draft.tensor("blk.0.ssm_norm.weight")
    t[2:] = [BF16, t[3][: len(t[3]) // 2]]
    message = refused(draft.write(tmp_path / "m.gguf"))
    for part in ("blk.2.ssm_a : absent", "v.patch_embd.weight : inconnu", "blk.3.attn_k.weight : forme 128 × 256, attendu 256 × 128", "blk.0.ssm_norm.weight : type BF16, F32 attendu"):
        assert part in message


def test_type_de_poids_non_gere(tmp_path, draft):
    draft.tensor("output.weight")[2] = int(GGMLQuantizationType.Q6_K)
    assert "output.weight : type de poids n° 14 non géré" in refused(draft.write(tmp_path / "m.gguf"))


# ------------------------------------------------------------------ fichiers abîmés


def test_pas_un_gguf(tmp_path):
    for name, data in {"vide": b"", "court": b"GG", "autre": b"PK\3\4" + bytes(100), "v2": b"GGUF" + struct.pack("<IQQ", 2, 0, 0)}.items():
        (tmp_path / name).write_bytes(data)
        refused(tmp_path / name)
    refused(tmp_path / "absent.gguf")
    refused(tmp_path)  # un dossier


def test_tailles_mensongeres(tmp_path, draft):
    """Des nombres énormes : aucune allocation, aucun dépassement."""
    big = 2**63 - 1
    cases = {
        "chaine": b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 2**64 - 1) + bytes(64),
        "tableau": b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + text("a") + struct.pack("<IIQ", ARRAY, U64, 2**61 + 1) + bytes(64),
        "textes": b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + text("a") + struct.pack("<IIQ", ARRAY, 8, 2**64 - 1) + bytes(64),
        "cles": b"GGUF" + struct.pack("<IQQ", 3, 0, 2**64 - 1) + bytes(64),
        "tenseurs": b"GGUF" + struct.pack("<IQQ", 3, 2**64 - 1, 0) + bytes(64),
    }
    for i, dims in enumerate(([big], [big, big], [2**32, 2**32], [0], [-32])):
        cases[f"dims{i}"] = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + text("t") + struct.pack(f"<I{len(dims)}q", len(dims), *dims) + struct.pack("<IQ", 0, 0)
    for name, data in cases.items():
        (tmp_path / name).write_bytes(data)
        refused(tmp_path / name, "--header-only")
    draft.set("general.alignment", 0, "UINT32")
    assert "alignement" in refused(draft.write(tmp_path / "align.gguf"))


def test_doublons_et_positions(tmp_path, draft):
    draft.offsets["blk.0.ssm_a"] = 0
    assert "tenseur blk.0.ssm_a : position 0, attendue" in refused(draft.write(tmp_path / "a.gguf"))
    draft.offsets.clear()
    draft.tensors.append(draft.tensors[0])
    assert "présent deux fois" in refused(draft.write(tmp_path / "b.gguf"))


def test_fichier_coupe(tmp_path, draft):
    whole = draft.write(tmp_path / "m.gguf").read_bytes()
    header = len(draft.header())
    path = tmp_path / "coupe.gguf"
    for n in [*range(1, header - 32, header // 60), header, len(whole) - 64]:
        path.write_bytes(whole[:n])
        refused(path)
    path.write_bytes(whole[:header])
    assert inspect(path, "--header-only").returncode == 0


def test_octets_au_hasard(tmp_path, draft):
    """En-têtes abîmés au hasard : accepté ou refusé, jamais de plantage."""
    header, rng, path = draft.header(), random.Random(0), tmp_path / "m.gguf"
    refusals = 0
    for _ in range(150):
        raw = bytearray(header)
        for _ in range(rng.randint(1, 4)):
            raw[rng.randrange(len(raw))] = rng.choice([0, 1, 0x7F, 0x80, 0xFF, rng.randrange(256)])
        path.write_bytes(raw)
        r = inspect(path, "--header-only")
        assert r.returncode in (0, 1), (r.returncode, r.stderr)
        refusals += r.returncode
    assert refusals > 100
