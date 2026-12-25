"""Tests du simulateur de cache d'experts (issue #14)."""

import os
import re
import shutil
import struct
import subprocess
from functools import lru_cache

import numpy as np
import pytest

import moe_cache_sim as sim

N_LAYER, N_EXPERT, N_USED = 5, 32, 4


def routing(rng, n_tokens, keep=0.4):
    """Routage synthétique : popularité inégale, et une part des experts gardée d'un token à l'autre."""
    pop = 1 / np.arange(1, N_EXPERT + 1)
    order = np.array([np.random.default_rng(il).permutation(N_EXPERT) for il in range(N_LAYER)])
    ids = np.empty((n_tokens, N_LAYER, N_USED), int)
    for t in range(n_tokens):
        for il in range(N_LAYER):
            score = np.log(pop) + rng.gumbel(size=N_EXPERT)
            if t:
                score[np.argsort(order[il])[ids[t - 1, il]]] += 10 * (rng.random(N_USED) < keep)
            ids[t, il] = order[il][np.argsort(-score)[:N_USED]]
    return ids


def write_trace(path, chunks, last_layer_tokens=None):
    """Écrit le format MCT1. `chunks` : tableaux [tokens, couche, rang], un par passe."""
    nb2 = [1000, 500]
    with open(path, "wb") as f:
        f.write(b"MCT1" + struct.pack("<3I", N_LAYER, N_USED, 1) + struct.pack("<3I", 0, N_EXPERT, N_LAYER))
        f.write(struct.pack(f"<{N_LAYER}I", *range(N_LAYER)) + struct.pack("<2d", 1, 1))
        f.write(struct.pack("<3Q", 1500 * N_EXPERT * N_LAYER, 1500 * N_EXPERT * N_LAYER, 32) + struct.pack("<I2Q", 2, *nb2))
        for c in chunks:
            for il in range(N_LAYER):
                part = c[-last_layer_tokens:] if last_layer_tokens and len(c) > 1 and il == N_LAYER - 1 else c
                f.write(struct.pack("<3i", il, N_USED, part.shape[0] * N_USED) + part[:, il].astype("<i4").tobytes())


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def test_lecture_separe_prefill_et_decodage(tmp_path, rng):
    ids = routing(rng, 40)
    # 20 tokens de prefill (gros lot), 6 de prefill (petit lot, dernière couche réduite à 1 token), puis 14 de décodage
    write_trace(tmp_path / "t.trace", [ids[:20], ids[20:26]] + [ids[i : i + 1] for i in range(26, 40)], last_layer_tokens=1)
    t = sim.load_trace(tmp_path / "t.trace")
    assert np.array_equal(t.ids, ids[26:])
    assert (t.n_prefill_tokens, t.expert_bytes, t.n_expert) == (26, 1500, N_EXPERT)


def test_derniere_passe_incomplete_ignoree(tmp_path, rng):
    ids = routing(rng, 5)
    write_trace(tmp_path / "t.trace", [ids[i : i + 1] for i in range(5)])
    raw = (tmp_path / "t.trace").read_bytes()
    (tmp_path / "t.trace").write_bytes(raw[: -(12 + 4 * N_USED)])  # il manque la dernière couche du dernier token
    assert np.array_equal(sim.load_trace(tmp_path / "t.trace").ids, ids[:4])


def test_exemple_a_la_main():
    # une couche, un expert par passe, 2 places : a b a c b
    todo = [[[0]], [[1]], [[0]], [[2]], [[1]]]
    assert sim.misses_lru(todo, 2, 4) == [1, 1, 0, 1, 1]  # c chasse b, donc b manque
    assert sum(sim.misses_optimal(todo, 2, 4)) == 3  # garder b, ne pas garder c ou a
    assert sim.misses_static(todo, 2, 4, sim.Counter({0: 5, 1: 3, 2: 1})) == [0, 0, 0, 1, 0]


def brute_force(seq, n_slots):
    """Minimum de défauts en essayant toutes les décisions de remplacement."""

    @lru_cache(None)
    def go(i, cache):
        if i == len(seq):
            return 0
        if seq[i] in cache:
            return go(i + 1, cache)
        full = cache | {seq[i]}
        options = [full] if len(full) <= n_slots else [full - {x} for x in full]
        return 1 + min(go(i + 1, frozenset(c)) for c in options)

    return go(0, frozenset())


def test_borne_optimale_egale_recherche_exhaustive(rng):
    for _ in range(60):
        seq = rng.integers(0, 6, 14).tolist()
        n_slots = int(rng.integers(1, 5))
        assert sum(sim.misses_optimal([[[e]] for e in seq], n_slots, 6)) == brute_force(tuple(seq), n_slots)


@pytest.mark.parametrize("k", [1, 3])
def test_ordre_des_politiques(rng, k):
    ids = routing(rng, 300)
    todo = sim.passes(ids, k)
    need = sum(len(es) for p in todo for es in p)
    for n_slots in (20, 60, 120):
        best = sum(sim.misses_optimal(todo, n_slots, N_EXPERT))
        assert best <= sum(sim.misses_lru(todo, n_slots, N_EXPERT)) <= need
        assert best <= sum(sim.misses_classlru(todo, n_slots, N_EXPERT, k)) <= need
    # tout tient dans le cache : un seul défaut par expert différent, quelle que soit la politique
    distinct = len({(il, e) for p in todo for il, es in enumerate(p) for e in es})
    full = N_LAYER * N_EXPERT
    assert sum(sim.misses_lru(todo, full, N_EXPERT)) == sum(sim.misses_classlru(todo, full, N_EXPERT, k)) == distinct


HARNESS = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define GGML_ASSERT(x) do { if (!(x)) { fprintf(stderr, "%s\n", #x); abort(); } } while (0)
#define GGML_ABORT(...) abort()
@STRUCT@
int main(int argc, char ** argv) {
    FILE * f = fopen(argv[1], "rb");
    int32_t h[3];  // couches, experts, places
    GGML_ASSERT(argc == 2 && f && fread(h, 4, 3, f) == 3);
    moe_cache_lru lru;
    lru.init(h[0], h[1], h[2]);
    std::vector<std::vector<int32_t>> maps(h[0], std::vector<int32_t>(h[1], lru.empty));
    for (int il = 0; il < h[0]; ++il) lru.slot_map[il] = maps[il].data();
    std::vector<moe_cache_lru::fill> fills, cpu;
    int32_t r[3];  // couche, experts par token, nombre d'ids
    while (fread(r, 4, 3, f) == 3) {
        std::vector<int32_t> ids(r[2]);
        GGML_ASSERT(fread(ids.data(), 4, r[2], f) == (size_t) r[2]);
        size_t hit;
        GGML_ASSERT(lru.plan(r[0], ids.data(), ids.size(), r[2]/r[1], r[1], 0, [](size_t) { return (size_t) 0; }, fills, cpu, hit));
        printf("%zu\n", fills.size());
    }
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ absent")
def test_classlru_egale_au_cpp_de_llama_cpp(tmp_path, rng):
    """À relancer à chaque mise à jour du sous-module (D-028)."""
    src = (sim.UPSTREAM.parent.parent / "src/llama-moe-cache.cpp").read_text(encoding="utf-8")
    code = re.search(r"^struct moe_cache_lru \{.*?^\};", src, re.M | re.S).group(0)
    (tmp_path / "h.cpp").write_text(HARNESS.replace("@STRUCT@", code), encoding="utf-8")
    exe = tmp_path / "h.exe"
    # le dossier du compilateur en premier : sous Git Bash, d'autres DLL du même nom le font échouer
    gxx = shutil.which("g++")
    env = dict(os.environ, PATH=os.path.dirname(gxx) + os.pathsep + os.environ["PATH"])
    subprocess.run([gxx, "-std=c++17", "-O1", "-o", str(exe), str(tmp_path / "h.cpp")], check=True, timeout=60, env=env)
    ids = routing(rng, 900)
    for k, n_slots in ((1, 40), (3, 40), (3, 90)):
        with open(tmp_path / "in.bin", "wb") as f:
            f.write(struct.pack("<3i", N_LAYER, N_EXPERT, n_slots))
            for p in range(len(ids) // k):
                for il in range(N_LAYER):
                    f.write(struct.pack("<3i", il, N_USED, k * N_USED) + ids[p * k : (p + 1) * k, il].astype("<i4").tobytes())
        out = subprocess.run([str(exe), str(tmp_path / "in.bin")], check=True, capture_output=True, text=True, timeout=60, env=env).stdout
        want = np.array(out.split(), int).reshape(-1, N_LAYER).sum(1).tolist()
        assert sim.misses_classlru(sim.passes(ids, k), n_slots, N_EXPERT, k) == want


def make(ids):
    return sim.Trace(list(range(N_LAYER)), N_EXPERT, 1500, ids, 0)


def test_statistiques_cas_connus():
    same = np.tile(np.arange(N_USED), (10, N_LAYER, 1))
    assert sim.reuse(make(same)) == 1.0
    assert sim.coverage(make(same), make(same), (N_USED / N_EXPERT,)) == {N_USED / N_EXPERT: 1.0}
    turn = same.copy()
    turn[1::2] += N_USED  # un token sur deux change tous ses experts
    assert sim.reuse(make(turn)) == 0.0
    # la couche L détermine la couche L+1, mais la popularité seule ne peut pas deviner
    r, p = sim.next_layer_recall(make(turn), make(turn), N_USED)
    assert (r, p) == (1.0, 0.5)


def test_cli(tmp_path, rng, capsys):
    a, b = routing(rng, 200), routing(rng, 200)
    write_trace(tmp_path / "a.trace", [a[i : i + 1] for i in range(200)])
    write_trace(tmp_path / "b.trace", [b[i : i + 1] for i in range(200)])
    size = str(60 * 1500 / 2**30)
    args = [str(tmp_path / "a.trace"), "--calib", str(tmp_path / "b.trace"), "--gib", size, "--warmup", "50", "--workers", "1"]
    assert sim.main(args + ["--pcie-gbs", "12", "--json", str(tmp_path / "r.json")]) == 0
    out = capsys.readouterr().out
    assert "ms/passe" in out and out.count("| 60 |") == 8 and (tmp_path / "r.json").is_file()
    with pytest.raises(SystemExit):
        sim.main([args[0], "--calib", args[0]])
