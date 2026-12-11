"""Tests du lecteur d'en-tête GGUF (issue #6) : on écrit un GGUF avec gguf.GGUFWriter et on le relit."""

import numpy as np
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import quantize

from gguf_header import read_header, tensor_table_md


def make_gguf(path):
    w = GGUFWriter(str(path), arch="testarch")
    w.add_block_count(2)
    w.add_array("testarch.flags", [True, False, True])
    w.add_string("general.name", "petit modèle")
    w.add_array("testarch.offsets", [0, 10_000_019, 20_000_098])
    w.add_tensor("token_embd.weight", np.zeros((8, 32), dtype=np.float32))
    w.add_tensor("blk.0.attn_q.weight", np.ones((4, 64), dtype=np.float16))
    w.add_tensor("blk.1.attn_q.weight", np.ones((4, 64), dtype=np.float16))
    q = quantize(np.random.default_rng(0).normal(size=(2, 256)).astype(np.float32), GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.1.ffn.weight", q, raw_dtype=GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_relecture_locale(tmp_path):
    p = tmp_path / "t.gguf"
    make_gguf(p)
    h = read_header(str(p))

    assert h.version == 3
    assert h.metadata["general.architecture"] == "testarch"
    assert h.metadata["general.name"] == "petit modèle"
    assert h.metadata["testarch.block_count"] == 2
    assert h.metadata["testarch.flags"] == [True, False, True]
    assert h.metadata["testarch.offsets"] == [0, 10_000_019, 20_000_098]

    t = {x.name: x for x in h.tensors}
    assert len(t) == 4
    # ordre ggml : ne[0] = dernière dimension numpy (contiguë)
    assert t["token_embd.weight"].shape == [32, 8] and t["token_embd.weight"].type == "F32"
    assert t["token_embd.weight"].nbytes == 8 * 32 * 4
    assert t["blk.0.attn_q.weight"].nbytes == 4 * 64 * 2
    assert t["blk.1.ffn.weight"].type == "Q8_0"
    assert t["blk.1.ffn.weight"].shape == [256, 2]
    assert t["blk.1.ffn.weight"].nbytes == 2 * (256 // 32) * 34  # bloc Q8_0 : 32 valeurs, 34 octets

    # la fin du dernier tenseur tombe sur la fin du fichier, au padding près
    assert 0 <= h.file_size - h.data_end < 32


def test_table_markdown_regroupe_les_couches(tmp_path):
    p = tmp_path / "t.gguf"
    make_gguf(p)
    md = tensor_table_md([read_header(str(p))])
    assert "`blk.{i}.attn_q.weight` | 0-1 |" in md
    assert "`token_embd.weight` | — |" in md
