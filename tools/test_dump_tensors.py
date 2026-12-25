"""Tests de l'enregistreur de tenseurs (issue #20). Il faut l'avoir compilé, voir tools/dump/README.md :

DUMP_TENSORS=chemin/vers/dump_tensors python -m pytest tools/test_dump_tensors.py
"""

import os
import subprocess

import numpy as np
import pytest

import mini_model as mm

EXE = os.environ.get("DUMP_TENSORS")
pytestmark = pytest.mark.skipif(not EXE, reason="DUMP_TENSORS n'est pas défini")
T = 60


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("dump")
    mm.write_gguf(root / "m.gguf", mm.load_structure(mm.CORE), mm.MINI["block_count"], seed=0, as_f32=True)
    tokens = np.random.default_rng(0).integers(0, 268, T)
    (root / "tokens.txt").write_text(" ".join(map(str, tokens)))
    mm.write_gguf(root / "mtp.gguf", mm.load_structure(mm.MTP), mm.MINI["block_count"], seed=0, as_f32=True)

    def go(name, *args):
        r = subprocess.run([EXE, root / "m.gguf", root / "tokens.txt", root / name, *args], capture_output=True, encoding="utf-8")
        return r, root / name

    r, full = go("tout")
    assert r.returncode == 0, r.stderr
    return go, full, tokens


def test_enregistrer_ne_change_pas_les_logits(run):
    go, full, tokens = run
    _, bare = go("rien", "--match", "^$")
    assert not (bare / "p000").exists()
    a, b = np.load(full / "logits.npy"), np.load(bare / "logits.npy")
    assert a.shape == (T, mm.N_VOCAB)
    assert np.array_equal(a, b)
    assert np.array_equal(np.load(full / "tokens.npy"), tokens)


def test_valeurs_relues(run):
    """Des relations simples entre tenseurs : une erreur d'ordre des axes ou de vue les casserait."""
    d = run[1] / "p000"
    gate, norm = np.load(d / "hc_gate-0.0.npy"), np.load(d / "hc_norm-0.0.npy")
    mixed = ((norm / (1 + np.exp(-gate))).reshape(T, 4, -1)).mean(1)
    np.testing.assert_allclose(mixed, np.load(d / "hc_mixed-0.0.npy"), atol=1e-5)
    probs, top = np.load(d / "ffn_moe_probs-0.0.npy"), np.load(d / "ffn_moe_topk-0.0.npy")
    assert top.dtype == np.int32
    assert np.array_equal(np.sort(top), np.sort(np.argsort(-probs)[:, : top.shape[1]]))
    q = np.load(d / "Qcur_full-3.0.npy").reshape(T, 4, 2, -1)  # Q et porte entrelacés par tête
    np.testing.assert_array_equal(q[:, :, 0], np.load(d / "Qcur_reshaped-3.0.npy"))  # vue avec des trous


def test_decode_un_par_un(run):
    go, full, _ = run
    r, out = go("pas", "--decode", "3", "--match", "^l_last-0$")
    assert r.returncode == 0, r.stderr
    shapes = [np.load(out / f"p{i:03d}/l_last-0.0.npy").reshape(-1, 4, 256).shape[0] for i in range(4)]
    assert shapes == [T - 3, 1, 1, 1]
    np.testing.assert_allclose(np.load(out / "logits.npy"), np.load(full / "logits.npy"), atol=1e-3)


def test_mtp(run):
    go, full, _ = run
    r, out = go("mtp", "--mtp", str(full.parent / "mtp.gguf"), "--match", "^(l_last|h_nextn|mtp_hnorm)-")
    assert r.returncode == 0, r.stderr
    last = mm.MINI["block_count"] - 1
    h = np.load(out / "h.npy")
    np.testing.assert_array_equal(h, np.load(out / f"p000/l_last-{last}.0.npy").reshape(T, -1))
    np.testing.assert_array_equal(np.load(out / "logits.npy"), np.load(full / "logits.npy"))  # le modèle n'est pas perturbé
    a = np.load(out / f"m000/mtp_hnorm-{last + 1}.0.npy").reshape(T, -1)
    assert not a[0].any() and a[1:].any(axis=1).all()  # décalé d'un rang : rien avant le premier token
    logits = np.load(out / "mtp_logits.npy")
    assert logits.shape == (T + 1, mm.N_VOCAB)
    assert np.load(out / "mtp_token.npy")[0] == logits[T - 1].argmax()
    assert (out / "m001").is_dir()


@pytest.mark.parametrize("args", [["--inconnu"], ["--decode", "1000"], ["--match"]])
def test_erreurs_claires(run, args):
    r, _ = run[0]("erreur", *args)
    assert r.returncode == 1
    assert "ÉCHEC" in r.stderr
