"""Tests du modèle miniature (issue #19). llama.cpp n'est pas nécessaire."""

import hashlib

import pytest

import gguf_header
import mini_model as mm


@pytest.mark.parametrize("path", [mm.CORE, mm.MTP], ids=["modèle", "mtp"])
def test_formes_calculees_egales_au_vrai_fichier(path):
    structure = mm.load_structure(path)
    hp = mm.hparams(structure)
    n_vocab = structure["tensors"]["token_embd.weight"]["shape"][1]
    dims = mm.shapes(hp, n_vocab)
    for pattern, t in structure["tensors"].items():
        assert dims[pattern.removeprefix("blk.{i}.")] == t["shape"], pattern


def test_constantes_ple_du_vrai_modele():
    hp = mm.hparams(mm.load_structure(mm.CORE))
    sizes = mm.primes_from(10_000_000, 16)
    assert hp["ple.head_vocab_sizes"] == sizes
    assert hp["ple.head_offsets"] == [sum(sizes[:h]) for h in range(16)]


@pytest.mark.parametrize("path", [mm.CORE, mm.MTP], ids=["modèle", "mtp"])
def test_meme_structure_que_le_vrai_fichier(path, tmp_path):
    real = mm.load_structure(path)
    f = tmp_path / "m.gguf"
    wanted = mm.write_gguf(f, real, mm.MINI["block_count"], seed=0, as_f32=False)
    header = gguf_header.read_header(str(f))
    mini = gguf_header.structure([header])
    assert mini["tensors"].keys() == real["tensors"].keys()
    assert {k: v["type"] for k, v in mini["metadata"].items()} == {k: v["type"] for k, v in real["metadata"].items()}
    assert wanted.keys() == {t.name for t in header.tensors}
    for pattern, t in real["tensors"].items():
        # avant llama-quantize : BF16 déjà en place, le reste en F32
        assert mini["tensors"][pattern]["type"] == ("BF16" if t["type"] == "BF16" else "F32")
    hp = mm.hparams(mini)
    assert hp["attention.recurrent_layers"][:8] == [True, True, True, False] * 2
    assert hp["attention.compress_ratios"][:8] == [0, 0, 0, 4] * 2


def test_meme_graine_meme_fichier(tmp_path):
    def digest(name, seed):
        mm.write_gguf(tmp_path / name, mm.load_structure(mm.MTP), 8, seed, as_f32=True)
        return hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()

    a = digest("a.gguf", 0)
    assert a == digest("b.gguf", 0)
    assert a != digest("c.gguf", 1)


def test_vocabulaire():
    tokens, types = mm.vocabulary()
    assert len(tokens) == len(types) == len(set(tokens)) == mm.N_VOCAB
    assert tokens[mm.special_id("<|im_end|>")] == "<|im_end|>"
    assert all(a in tokens and b in tokens for a, b in (m.split(" ") for m in mm.MERGES))
