"""Tests du harnais de qualité (issue #9)."""

import math

import numpy as np
import pytest

from logits_compare import KLD_MEAN_MAX, compare, kld_per_position, log_softmax, main


def naive_kld(ref_row, test_row):
    """KL(P||Q) écrite terme à terme avec math, sans numpy vectorisé : oracle indépendant."""
    def softmax(row):
        m = max(row)
        e = [math.exp(v - m) for v in row]
        s = sum(e)
        return [v / s for v in e]

    p, q = softmax(ref_row), softmax(test_row)
    return sum(pi * (math.log(pi) - math.log(qi)) for pi, qi in zip(p, q) if pi > 0)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def test_identiques_kld_nulle_top1_parfait(rng):
    x = rng.normal(size=(64, 1000)).astype(np.float32)
    rep = compare(x, x.copy())
    assert rep.kld_mean == 0.0
    assert rep.kld_max == 0.0
    assert rep.top1_rate == 1.0
    assert rep.passed


def test_log_softmax_stable_sur_grands_logits():
    x = np.array([[1000.0, 999.0, -1000.0]])
    lp = log_softmax(x)
    assert np.all(np.isfinite(lp))
    assert math.isclose(np.exp(lp).sum(), 1.0, rel_tol=0, abs_tol=1e-12)


def test_kld_egale_oracle_naif(rng):
    ref = rng.normal(scale=3.0, size=(8, 50))
    test = ref + rng.normal(scale=0.5, size=ref.shape)
    got = kld_per_position(ref, test)
    want = [naive_kld(list(r), list(t)) for r, t in zip(ref, test)]
    assert np.allclose(got, want, rtol=0, atol=1e-9)


def test_cas_construit_a_la_main():
    # P = softmax([0, 0]) = (1/2, 1/2) ; Q = softmax([0, ln 3]) = (1/4, 3/4)
    # KL = 1/2 ln(2) + 1/2 ln(2/3)
    ref = np.array([[0.0, 0.0]])
    test = np.array([[0.0, math.log(3.0)]])
    want = 0.5 * math.log(2.0) + 0.5 * math.log(2.0 / 3.0)
    assert abs(kld_per_position(ref, test)[0] - want) < 1e-9


def test_invariance_par_decalage(rng):
    # softmax(x + c) = softmax(x) : un décalage constant par ligne ne change rien
    x = rng.normal(size=(16, 300))
    rep = compare(x, x + rng.normal(size=(16, 1)) * 10)
    assert rep.kld_max < 1e-12
    assert rep.top1_rate == 1.0


def test_calcul_par_blocs_identique(rng):
    ref = rng.normal(size=(100, 200))
    test = ref + rng.normal(scale=0.1, size=ref.shape)
    a, b = compare(ref, test, block=7), compare(ref, test, block=1000)
    assert abs(a.kld_mean - b.kld_mean) < 1e-15
    assert a.top1_rate == b.top1_rate


def test_hors_seuil_kld_signale_en_echec(rng):
    ref = rng.normal(size=(200, 500))
    test = ref + rng.normal(scale=0.3, size=ref.shape)
    rep = compare(ref, test)
    assert rep.kld_mean >= KLD_MEAN_MAX
    assert not rep.passed
    assert any("KLD" in r for r in rep.reasons)


def test_hors_seuil_top1_signale_en_echec():
    # 1 position sur 100 change de top-1 (99 %) mais avec une KLD minuscule
    n, v = 100, 10
    ref = np.zeros((n, v))
    ref[:, 0] = 1e-6  # top-1 = 0, distributions presque uniformes
    test = ref.copy()
    test[0, 0], test[0, 1] = 0.0, 1e-6  # la position 0 bascule sur le token 1
    rep = compare(ref, test)
    assert rep.top1_rate == 0.99
    assert rep.kld_mean < KLD_MEAN_MAX
    assert not rep.passed
    assert any("top-1" in r for r in rep.reasons)


def test_formes_incompatibles():
    with pytest.raises(ValueError):
        compare(np.zeros((2, 3)), np.zeros((2, 4)))


def test_logits_non_finis():
    x = np.zeros((2, 3))
    y = x.copy()
    y[1, 2] = np.nan
    with pytest.raises(ValueError):
        compare(x, y)


def test_cli_code_retour(tmp_path, rng):
    x = rng.normal(size=(10, 20)).astype(np.float32)
    np.save(tmp_path / "a.npy", x)
    np.save(tmp_path / "b.npy", x)
    np.save(tmp_path / "c.npy", x + 5 * rng.normal(size=x.shape).astype(np.float32))
    assert main([str(tmp_path / "a.npy"), str(tmp_path / "b.npy")]) == 0
    assert main([str(tmp_path / "a.npy"), str(tmp_path / "c.npy")]) == 1
