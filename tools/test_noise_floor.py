"""Tests du niveau 3 de la Règle n°2 (issue #13)."""

import json
import math
import struct

import numpy as np
import pytest

from llama_logits import MAGIC, LlamaLogits, write_logits
from noise_floor import check, main, measure

N_CTX, N_CHUNK, N_VOCAB = 32, 6, 301  # vocabulaire impair : teste le remplissage
N_POS = N_CHUNK * (N_CTX - 1 - N_CTX // 2)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def data(tmp_path, rng):
    """Écrit une référence et des variantes bruitées ; renvoie un fabricant de fichiers."""
    tokens = rng.integers(0, N_VOCAB, (N_CHUNK, N_CTX))
    base = rng.normal(scale=3.0, size=(N_POS, N_VOCAB))

    def make(name, noise=0.0, toks=tokens):
        x = base + noise * rng.normal(size=base.shape)
        write_logits(tmp_path / name, toks, x)
        return LlamaLogits(tmp_path / name), x

    return make


def llama_encode_naive(row):
    """perplexity.cpp:79-107 recopié valeur par valeur : oracle de l'encodage."""
    top, low = max(row), min(row)
    low = max(low, top - 16)
    log_sum = math.log(sum(math.exp(v - top) for v in row))
    scale = (top - low) / 65535
    return scale, low - top - log_sum, [round((v - low) / scale) if v > low else 0 for v in row]


def test_encodage_egal_a_llama_cpp(tmp_path, rng):
    x = rng.normal(scale=6.0, size=(N_POS, N_VOCAB)).astype(np.float32)  # assez large pour dépasser 16
    write_logits(tmp_path / "a.bin", np.zeros((N_CHUNK, N_CTX), int), x)
    raw = (tmp_path / "a.bin").read_bytes()
    assert raw[:20] == MAGIC + struct.pack("<Iii", N_CTX, N_VOCAB, N_CHUNK)
    stride = 2 * (4 + N_VOCAB + 1)
    for i in (0, N_POS - 1):
        at = 20 + 4 * N_CTX * N_CHUNK + i * stride
        scale, low, q = llama_encode_naive([float(v) for v in x[i]])
        assert struct.unpack_from("<2f", raw, at) == pytest.approx((scale, low), rel=1e-6)
        got = np.frombuffer(raw, "<u2", N_VOCAB, at + 8).astype(int)
        assert np.abs(got - q).max() <= 1  # l'arrondi float32 de llama.cpp peut décaler d'un pas


def test_relecture_a_un_demi_pas_pres(data):
    f, x = data("a.bin")
    lp = x - np.log(np.exp(x).sum(1, keepdims=True))
    seen = x > x.max(1, keepdims=True) - 16
    assert np.abs(f.log_probs(0, N_POS) - lp)[seen].max() < 16 / 65535


def test_cibles_sont_les_tokens_suivants(tmp_path):
    toks = np.arange(N_CHUNK * N_CTX).reshape(N_CHUNK, N_CTX) % N_VOCAB
    write_logits(tmp_path / "a.bin", toks, np.zeros((N_POS, N_VOCAB)))
    f = LlamaLogits(tmp_path / "a.bin")
    assert f.targets[0] == toks[0, N_CTX // 2 + 1]  # logits du token n_ctx/2 -> token suivant
    assert f.targets[f.per_chunk - 1] == toks[0, -1]
    assert f.targets[f.per_chunk] == toks[1, N_CTX // 2 + 1]


def test_mesure_egale_oracle_naif(data):
    (a, x), (b, y) = data("a.bin"), data("b.bin", 0.3)
    # le format borne chaque logit à max - 16 : l'oracle fait pareil
    x, y = np.maximum(x, x.max(1, keepdims=True) - 16), np.maximum(y, y.max(1, keepdims=True) - 16)
    klds, nll_a, nll_b, top = [], [], [], 0
    for r, t, tgt in zip(x.tolist(), y.tolist(), a.targets.tolist()):
        zr, zt = math.log(sum(map(math.exp, r))), math.log(sum(map(math.exp, t)))
        klds.append(sum(math.exp(u - zr) * ((u - zr) - (v - zt)) for u, v in zip(r, t) if u - zr > -16))
        nll_a.append(zr - r[tgt])
        nll_b.append(zt - t[tgt])
        top += r.index(max(r)) == t.index(max(t))
    m = measure(a, b, block=7)
    assert m.kld_mean == pytest.approx(np.mean(klds), abs=2e-5)
    assert m.kld_p99 == pytest.approx(np.percentile(klds, 99), abs=3e-4)
    assert m.ppl_ref == pytest.approx(math.exp(np.mean(nll_a)), rel=1e-4)
    assert m.ppl_test == pytest.approx(math.exp(np.mean(nll_b)), rel=1e-4)
    assert m.top1_rate == top / N_POS


def test_fichier_contre_lui_meme(data):
    a, _ = data("a.bin")
    m = measure(a, a)
    assert (m.kld_mean, m.kld_max, m.top1_rate, m.ppl_ratio) == (0.0, 0.0, 1.0, 1.0)


def test_seuils(data):
    ref, _ = data("ref.bin")
    floor = measure(ref, data("cuda.bin", 0.10)[0])
    assert check(floor, floor) == []
    bad = check(measure(ref, data("pire.bin", 0.30)[0]), floor)
    assert any("KLD" in r for r in bad)
    floor.ppl_test = floor.ppl_ref * 1.011
    assert any("perplexité" in r for r in check(floor, floor))


def test_refuse_corpus_different(data, rng):
    a, _ = data("a.bin")
    b, _ = data("b.bin", toks=rng.integers(0, N_VOCAB, (N_CHUNK, N_CTX)))
    with pytest.raises(ValueError, match="même texte"):
        measure(a, b)
    with pytest.raises(ValueError, match="autre texte"):
        check(measure(a, a), measure(b, b))


def test_refuse_fichier_tronque_ou_etranger(data, tmp_path):
    data("a.bin")
    raw = (tmp_path / "a.bin").read_bytes()
    (tmp_path / "coupe.bin").write_bytes(raw[:-10])
    (tmp_path / "autre.bin").write_bytes(b"GGUF" + raw)
    with pytest.raises(ValueError, match="interrompu"):
        LlamaLogits(tmp_path / "coupe.bin")
    with pytest.raises(ValueError, match="pas un fichier"):
        LlamaLogits(tmp_path / "autre.bin")


def test_cli(data, tmp_path):
    for name, noise in (("ref.bin", 0), ("cuda.bin", 0.1), ("bon.bin", 0.1), ("faux.bin", 1.0)):
        data(name, noise)
    p = {k: str(tmp_path / k) for k in ("ref.bin", "cuda.bin", "bon.bin", "faux.bin", "plancher.json")}
    assert main(["measure", p["ref.bin"], p["cuda.bin"], "--out", p["plancher.json"]]) == 0
    assert json.loads((tmp_path / "plancher.json").read_text())["n_positions"] == N_POS
    assert main(["check", p["ref.bin"], p["cuda.bin"], "--floor", p["plancher.json"]]) == 0
    assert main(["check", p["ref.bin"], p["faux.bin"], "--floor", p["plancher.json"]]) == 1
