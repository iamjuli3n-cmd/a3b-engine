"""Fabrique un Qwen4 miniature : même architecture que le vrai modèle, poids aléatoires (issue #19).

Il sert à tester sans les 33 Go de poids, sur n'importe quel PC : la référence Python, le chargeur, les
kernels, les outils de mesure. Il n'a rien appris : il écrit du bruit, et ne dit rien de la qualité ni
de la vitesse du vrai modèle.

Usage :
    python tools/mini_model.py models/mini                                     # poids en F32
    python tools/mini_model.py models/mini --quantize chemin/vers/llama-quantize   # + les types du vrai fichier

Écrit `mini-F32.gguf` et son MTP `mtp-mini-F32.gguf`, puis `mini-Q4_K_M.gguf` et `mtp-mini-Q4_0.gguf`.

La structure vient de l'en-tête du vrai fichier (`tools/model/*.json`, extrait par `gguf_header.py
--structure`) : mêmes clés, mêmes noms, mêmes types. Seules les dimensions changent (`MINI`). `shapes()`
calcule la forme de chaque tenseur ; un test vérifie qu'avec les vraies dimensions, elle redonne
exactement les formes du vrai fichier.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from gguf import GGUFWriter, quants
from gguf.constants import GGMLQuantizationType, GGUFValueType

STRUCT = Path(__file__).with_name("model")
CORE = STRUCT / "qwen4-35b-a3b-q4_k_m.json"
MTP = STRUCT / "qwen4-35b-a3b-mtp-q4_0.json"
ARCH = "qwen4exp"

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<think>", "</think>",
            "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]  # fmt: skip
MERGES = ["Ġ Ġ", "ĠĠ ĠĠ", "i n", "e r", "r e", "Ġ t", "s e", "o n", "Ġ =", "( )", "l f", "se lf"]
N_VOCAB = 320

# Dimensions du modèle miniature. Contraintes : 256 valeurs par ligne au moins pour le Q4_K des experts,
# 32 pour l'IQ4_NL d'une ligne du PLE et pour le Q8_0.
MINI = {
    "block_count": 8,
    "context_length": 8192,
    "embedding_length": 256,
    "attention.head_count": 4,
    "attention.head_count_kv": 2,
    "attention.key_length": 64,
    "attention.value_length": 64,
    "rope.dimension_count": 16,
    "rope.dimension_sections": [3, 3, 2, 0],
    "expert_count": 16,
    "expert_used_count": 4,
    "expert_feed_forward_length": 256,
    "expert_shared_feed_forward_length": 256,
    "ssm.state_size": 32,
    "ssm.group_count": 4,
    "ssm.time_step_rank": 8,
    "ssm.inner_size": 256,
    "hyper_connection.low_rank": 32,
    "attention.indexer.key_length": 32,
    "attention.indexer.top_k": 32,  # 8 blocs de 4 tokens : la sélection QSA joue dès le 36e token
    "ple.heads_per_ngram": 4,
    "embedding_length_per_layer_input": 32,
}
PLE_FIRST_PRIME = 1000  # 10 000 000 dans le vrai modèle
PLE_ROW_PAD = 512


def load_structure(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def hparams(structure: dict) -> dict:
    """Hyperparamètres sans le préfixe de l'architecture."""
    return {k.removeprefix(ARCH + "."): v["value"] for k, v in structure["metadata"].items()}


def primes_from(n: int, count: int) -> list[int]:
    out = []
    while len(out) < count:
        if n > 1 and all(n % d for d in range(2, int(n**0.5) + 1)):
            out.append(n)
        n += 1
    return out


def mini_hparams(real: dict, trunk: int) -> dict:
    """Vrais hyperparamètres, avec les dimensions de MINI et ce qui en découle."""
    hp = {**real, **MINI}
    n = hp["block_count"] = trunk + real.get("nextn_predict_layers", 0)
    hp["attention.recurrent_layers"] = [i < trunk and (i + 1) % 4 != 0 for i in range(n)]
    hp["attention.compress_ratios"] = [0 if r else 4 for r in hp["attention.recurrent_layers"]]
    if "ple.layers" in real:
        heads = (hp["ple.ngram_size"] - 1) * hp["ple.heads_per_ngram"]
        sizes = primes_from(PLE_FIRST_PRIME, heads)
        hp["ple.head_vocab_sizes"] = sizes
        hp["ple.head_offsets"] = [sum(sizes[:h]) for h in range(heads)]
        hp["ple.eos_token_id"] = special_id("<|endoftext|>")
        hp["ple.image_token_id"] = special_id("<|image_pad|>")
    return {k: hp[k] for k in real}


def shapes(hp: dict, n_vocab: int) -> dict[str, list[int]]:
    """Forme de chaque tenseur, dans l'ordre de ggml (dimension contiguë en premier)."""
    d, hc, lr = hp["embedding_length"], hp["hyper_connection.count"], hp["hyper_connection.low_rank"]
    heads, kv, dk, dv = (hp[f"attention.{k}"] for k in ("head_count", "head_count_kv", "key_length", "value_length"))
    ih, ik = hp["attention.indexer.head_count"], hp["attention.indexer.key_length"]
    s, hk, hv, conv = (hp[f"ssm.{k}"] for k in ("state_size", "group_count", "time_step_rank", "conv_kernel"))
    e, ff, ffs = hp["expert_count"], hp["expert_feed_forward_length"], hp["expert_shared_feed_forward_length"]
    qkv = s * (2 * hk + hv)
    out = {
        "token_embd.weight": [d, n_vocab],
        "output.weight": [d, n_vocab],
        "output_hc_norm.weight": [hc * d],
        "output_hc_down.weight": [hc * d, lr],
        "output_hc_up.weight": [lr, hc * d],
        "attn_qkv_gate.weight": [d, qkv + s * hv],
        "ssm_beta_alpha.weight": [d, 2 * hv],
        "ssm_conv1d.weight": [conv, qkv],
        "ssm_dt.bias": [hv],
        "ssm_a": [hv],
        "ssm_norm.weight": [s],
        "ssm_out.weight": [s * hv, d],
        "attn_q.weight": [d, 2 * heads * dk],
        "attn_k.weight": [d, kv * dk],
        "attn_v.weight": [d, kv * dv],
        "attn_output.weight": [heads * dv, d],
        "attn_q_norm.weight": [dk],
        "attn_k_norm.weight": [dk],
        "indexer.q_proj.weight": [d, ih * ik],
        "indexer.k_proj.weight": [d, ik],
        "indexer.q_norm.weight": [ik],
        "indexer.k_norm.weight": [ik],
        "ffn_gate_inp.weight": [d, e],
        "ffn_gate_exps.weight": [d, ff, e],
        "ffn_up_exps.weight": [d, ff, e],
        "ffn_down_exps.weight": [ff, d, e],
        "ffn_gate_inp_shexp.weight": [d],
        "ffn_gate_shexp.weight": [d, ffs],
        "ffn_up_shexp.weight": [d, ffs],
        "ffn_down_shexp.weight": [ffs, d],
        "nextn.eh_proj.weight": [2 * d, d],
        "nextn.enorm.weight": [d],
        "nextn.hnorm.weight": [hc * d],
        "nextn.hc_head_norm.weight": [hc * d],
        "nextn.hc_head_down.weight": [hc * d, lr],
        "nextn.hc_head_up.weight": [lr, hc * d],
    }
    for b in ("attn", "ffn"):
        out |= {f"hc_{b}_norm.weight": [hc * d], f"hc_{b}_up.weight": [lr, hc * d], f"hc_{b}_down_inject.weight": [hc * d, lr + hc]}
    if "ple.layers" in hp:
        rows = sum(hp["ple.head_vocab_sizes"])
        out |= {
            "per_layer_token_embd.weight": [hp["embedding_length_per_layer_input"], -(-rows // PLE_ROW_PAD) * PLE_ROW_PAD],
            "ple_key.weight": [d, hc * d],
            "ple_value.weight": [d, d],
            "ple_norm_key.weight": [hc * d],
            "ple_norm_query.weight": [hc * d],
            "ple_norm_conv.weight": [hc * d],
            "ple_conv1d.weight": [hp["ple.conv_kernel"], hc * d],
        }
    return out


def tensor_list(structure: dict, hp: dict, n_vocab: int, layer_map) -> list[tuple[str, list[int], str]]:
    """[(nom, forme, type du vrai fichier)], couche par couche. `layer_map` : couches du motif -> couches à écrire."""
    dims, out = shapes(hp, n_vocab), []
    for pattern, t in structure["tensors"].items():
        dim = dims[pattern.removeprefix("blk.{i}.")]
        names = [pattern.replace("{i}", str(i)) for i in layer_map(t["layers"])] if t["layers"] else [pattern]
        out += [(name, dim, t["type"]) for name in names]
    return out


def random_tensor(name: str, shape: list[int], seed: int) -> np.ndarray:
    """Valeurs aléatoires plausibles, au format numpy (dimensions inversées). Une graine par tenseur."""
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    dims, kind = shape[::-1], name.split(".", 2)[-1] if name.startswith("blk.") else name
    if kind == "ssm_a":  # -exp(A_log) : vitesses d'oubli
        w = -rng.uniform(1, 16, dims)
    elif kind == "ssm_dt.bias":  # softplus(b) entre 0,001 et 0,1
        w = np.log(np.expm1(np.exp(rng.uniform(np.log(1e-3), np.log(1e-1), dims))))
    elif "norm" in kind:
        w = 1 + 0.1 * rng.standard_normal(dims)
    elif "conv1d" in kind:
        w = 0.5 * rng.standard_normal(dims)
    elif "embd" in kind:
        w = rng.standard_normal(dims)
    else:  # matrices : la sortie garde l'ordre de grandeur de l'entrée ; plus de contraste pour le routage et les logits
        gain = {"ffn_gate_inp.weight": 2.0, "output.weight": 3.0}.get(kind, 1.0)
        w = gain * rng.standard_normal(dims) / np.sqrt(shape[0])
    return w.astype(np.float32)


# ------------------------------------------------------------------ vocabulaire


def byte_alphabet() -> list[str]:
    """Un caractère affichable par octet, comme dans les tokenizers de la famille GPT-2."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = iter(range(256, 512))
    return [chr(b) if b in keep else chr(next(extra)) for b in range(256)]


def vocabulary() -> tuple[list[str], list[int]]:
    tokens = byte_alphabet() + [m.replace(" ", "") for m in MERGES] + SPECIALS
    types = [1] * (256 + len(MERGES)) + [3 if s.startswith("<|") else 4 for s in SPECIALS]  # 3 = contrôle, 4 = ajouté
    n = N_VOCAB - len(tokens)
    return tokens + [f"<|reserved_{i}|>" for i in range(n)], types + [5] * n


def special_id(token: str) -> int:
    return 256 + len(MERGES) + SPECIALS.index(token)


CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

# ------------------------------------------------------------------ écriture


def write_gguf(path: Path, structure: dict, trunk: int, seed: int, as_f32: bool) -> dict[str, str]:
    """Écrit le fichier et renvoie {nom: type du vrai fichier}.

    `as_f32` : tout en F32. Sinon les tenseurs BF16 du vrai fichier sont déjà en BF16, car llama-quantize
    laisse certains d'entre eux dans leur type d'origine.
    """
    hp = mini_hparams(hparams(structure), trunk)
    w = GGUFWriter(path, ARCH)
    w.add_name("mini-qwen4 (poids aléatoires)")
    for key, meta in structure["metadata"].items():
        if key == "general.architecture":
            continue
        kind, _, sub = meta["type"].partition(":")
        w.add_key_value(key, hp[key.removeprefix(ARCH + ".")], GGUFValueType[kind], GGUFValueType[sub] if sub else None)
    tokens, types = vocabulary()
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen4")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(MERGES)
    w.add_eos_token_id(special_id("<|im_end|>"))
    w.add_pad_token_id(special_id("<|endoftext|>"))
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    w.add_chat_template(CHAT_TEMPLATE)

    n_real = hparams(structure)["block_count"] - hp.get("nextn_predict_layers", 0)

    def layer_map(layers: list[int]) -> list[int]:
        if layers == [n_real]:  # le bloc MTP, placé après les couches du modèle
            return [trunk]
        return [i for i in layers if i < trunk]

    wanted = {}
    for name, shape, qtype in tensor_list(structure, hp, len(tokens), layer_map):
        data = random_tensor(name, shape, seed)
        wanted[name] = qtype
        if qtype == "BF16" and not as_f32:
            bf16 = GGMLQuantizationType.BF16
            w.add_tensor(name, quants.quantize(data, bf16), raw_dtype=bf16)
        else:
            w.add_tensor(name, data)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return wanted


def quantize(exe: Path, src: Path, dst: Path, wanted: dict[str, str], ftype: str) -> None:
    """Quantifie avec llama-quantize, en imposant le type de chaque tenseur."""
    with tempfile.TemporaryDirectory() as tmp:
        rules = Path(tmp) / "types.txt"
        lines = (f"^{n.replace('.', '[.]')}$={t.lower()}" for n, t in wanted.items() if t != "F32")
        rules.write_text("\n".join(lines) + "\n", encoding="ascii")
        r = subprocess.run([exe, "--tensor-type-file", rules, src, dst, ftype, "4"], capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise SystemExit(f"ÉCHEC de llama-quantize :\n{(r.stdout + r.stderr)[-1500:]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fabrique un Qwen4 miniature à poids aléatoires.")
    ap.add_argument("out", type=Path, help="dossier de sortie")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quantize", type=Path, metavar="LLAMA_QUANTIZE", help="écrit aussi la version aux types du vrai fichier")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    trunk = MINI["block_count"]
    for prefix, struct, name, ftype in (("", CORE, "Q4_K_M", "Q4_K_M"), ("mtp-", MTP, "Q4_0", "Q4_0")):
        structure = load_structure(struct)
        files = [a.out / f"{prefix}mini-F32.gguf"]
        write_gguf(files[0], structure, trunk, a.seed, as_f32=True)
        if a.quantize:
            with tempfile.TemporaryDirectory(dir=a.out) as tmp:
                src = Path(tmp) / "src.gguf"
                wanted = write_gguf(src, structure, trunk, a.seed, as_f32=False)
                files.append(a.out / f"{prefix}mini-{name}.gguf")
                quantize(a.quantize, src, files[-1], wanted, ftype)
        for f in files:
            print(f"{f} : {f.stat().st_size / 1e6:.1f} Mo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
