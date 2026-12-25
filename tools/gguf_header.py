"""Lit l'en-tête d'un GGUF (métadonnées + table des tenseurs) sans télécharger les poids.

Un GGUF commence par un en-tête, puis les données des tenseurs :

    magic "GGUF" | version u32 | tensor_count u64 | kv_count u64
    kv_count  × (clé: string, type: u32, valeur)
    tensor_count × (nom: string, n_dims: u32, dims: u64[n_dims], type ggml: u32, offset: u64)
    padding jusqu'à `general.alignment` (32 par défaut)
    données des tenseurs (offset relatif au début de cette zone)

Seul l'en-tête est lu : par requêtes HTTP `Range` pour une URL, ou directement
pour un fichier local. Les tailles en octets des tenseurs sont calculées avec la
table des types de ggml (`gguf.constants.GGML_QUANT_SIZES`, paquet gguf du
sous-module llama.cpp), puis on vérifie que la fin du dernier tenseur tombe sur
la fin du fichier.

Usage :
    python tools/gguf_header.py <url-ou-chemin> [<url-ou-chemin> ...] [--md] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field

import requests

try:  # vérifier le TLS avec le magasin de certificats de l'OS (antivirus/proxy qui inspecte HTTPS)
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
CHUNK = 1 << 20  # 1 Mio par requête HTTP


class RangeSource:
    """Lecture séquentielle d'un fichier distant (HTTP Range) ou local, avec tampon."""

    def __init__(self, src: str):
        self.src = src
        self.remote = src.startswith(("http://", "https://"))
        self.buf = b""
        self.buf_start = 0  # position dans le fichier du premier octet de buf
        self.pos = 0
        self.downloaded = 0
        self.size: int | None = None
        self._session = requests.Session() if self.remote else None
        self._fh = None if self.remote else open(src, "rb")
        if not self.remote:
            self.size = os.path.getsize(src)

    def _fetch(self, start: int, n: int) -> bytes:
        if not self.remote:
            self._fh.seek(start)
            return self._fh.read(n)
        r = self._session.get(self.src, headers={"Range": f"bytes={start}-{start + n - 1}"}, timeout=60)
        if r.status_code != 206:
            raise RuntimeError(f"le serveur ignore Range (HTTP {r.status_code}) : on refuse de tout télécharger")
        cr = r.headers.get("Content-Range", "")  # "bytes a-b/total"
        if "/" in cr and self.size is None:
            self.size = int(cr.rsplit("/", 1)[1])
        self.downloaded += len(r.content)
        return r.content

    def read(self, n: int) -> bytes:
        end = self.pos + n
        if end > self.buf_start + len(self.buf):
            # garder la fin non lue du tampon et compléter d'au moins CHUNK octets
            keep = self.buf[self.pos - self.buf_start :]
            fetch_from = self.buf_start + len(self.buf)
            need = end - fetch_from
            self.buf = keep + self._fetch(fetch_from, max(need, CHUNK))
            self.buf_start = self.pos
            if end > self.buf_start + len(self.buf):
                raise EOFError("fin de fichier inattendue dans l'en-tête")
        out = self.buf[self.pos - self.buf_start : end - self.buf_start]
        self.pos = end
        return out

    def unpack(self, fmt: str):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))


_SCALARS = {
    GGUFValueType.UINT8: "B", GGUFValueType.INT8: "b",
    GGUFValueType.UINT16: "H", GGUFValueType.INT16: "h",
    GGUFValueType.UINT32: "I", GGUFValueType.INT32: "i",
    GGUFValueType.UINT64: "Q", GGUFValueType.INT64: "q",
    GGUFValueType.FLOAT32: "f", GGUFValueType.FLOAT64: "d",
    GGUFValueType.BOOL: "?",
}


def _read_string(s: RangeSource) -> str:
    (n,) = s.unpack("Q")
    return s.read(n).decode("utf-8", errors="replace")


def _read_typed(s: RangeSource, vtype: int) -> tuple[str, object]:
    """(nom du type, valeur) ; pour un tableau, le nom contient aussi le type des éléments."""
    name = GGUFValueType(vtype).name
    if name == "ARRAY":
        (etype,), pos = s.unpack("I"), s.pos - 4
        s.pos = pos  # on relit depuis le début du tableau : ces 4 octets sont encore dans le tampon
        name += ":" + GGUFValueType(etype).name
    return name, _read_value(s, vtype)


def _read_value(s: RangeSource, vtype: int):
    vtype = GGUFValueType(vtype)
    if vtype in _SCALARS:
        return s.unpack(_SCALARS[vtype])[0]
    if vtype == GGUFValueType.STRING:
        return _read_string(s)
    if vtype == GGUFValueType.ARRAY:
        (etype,) = s.unpack("I")
        (n,) = s.unpack("Q")
        etype = GGUFValueType(etype)
        if etype in _SCALARS:  # lecture groupée, beaucoup plus rapide
            fmt = _SCALARS[etype]
            return list(struct.unpack(f"<{n}{fmt}", s.read(n * struct.calcsize(fmt))))
        return [_read_value(s, etype) for _ in range(n)]
    raise ValueError(f"type de valeur GGUF inconnu : {vtype}")


@dataclass
class Tensor:
    name: str
    shape: list[int]  # ordre ggml : ne[0] (la dimension contiguë) en premier
    type: str
    offset: int
    nbytes: int


@dataclass
class Header:
    src: str
    version: int
    file_size: int
    data_start: int
    downloaded: int
    metadata: dict = field(default_factory=dict)
    tensors: list[Tensor] = field(default_factory=list)
    kv_types: dict = field(default_factory=dict)  # clé -> "UINT32", ou "ARRAY:UINT32" pour un tableau

    @property
    def data_end(self) -> int:
        if not self.tensors:
            return self.data_start
        return self.data_start + max(t.offset + t.nbytes for t in self.tensors)


def tensor_nbytes(shape: list[int], qtype: GGMLQuantizationType) -> int:
    block, type_size = GGML_QUANT_SIZES[qtype]
    n = 1
    for d in shape:
        n *= d
    if shape[0] % block:
        raise ValueError(f"ne[0]={shape[0]} n'est pas multiple de la taille de bloc {block} ({qtype.name})")
    return n // block * type_size


def read_header(src: str) -> Header:
    s = RangeSource(src)
    if s.read(4) != GGUF_MAGIC:
        raise ValueError(f"{src} : pas un fichier GGUF")
    (version,) = s.unpack("I")
    n_tensors, n_kv = s.unpack("QQ")

    meta, kv_types = OrderedDict(), OrderedDict()
    for _ in range(n_kv):
        key = _read_string(s)
        (vtype,) = s.unpack("I")
        kv_types[key], meta[key] = _read_typed(s, vtype)

    tensors = []
    for _ in range(n_tensors):
        name = _read_string(s)
        (nd,) = s.unpack("I")
        shape = list(s.unpack(f"{nd}Q"))
        (t,) = s.unpack("I")
        (off,) = s.unpack("Q")
        qt = GGMLQuantizationType(t)
        tensors.append(Tensor(name, shape, qt.name, off, tensor_nbytes(shape, qt)))

    align = int(meta.get("general.alignment", DEFAULT_ALIGNMENT))
    data_start = (s.pos + align - 1) // align * align
    return Header(src, version, s.size, data_start, s.downloaded, meta, tensors, kv_types)


# --------------------------------------------------------------------------- sortie

def _short(v, limit=8):
    if isinstance(v, list):
        head = ", ".join(repr(x) for x in v[:limit])
        return f"[{head}{', …' if len(v) > limit else ''}] (len {len(v)})"
    return repr(v)


def summarize(h: Header) -> str:
    lines = [
        f"# {h.src}",
        f"version GGUF {h.version}, {len(h.metadata)} clés, {len(h.tensors)} tenseurs",
        f"taille du fichier : {h.file_size:,} o ; début des données : {h.data_start:,} ; "
        f"fin du dernier tenseur : {h.data_end:,} ; téléchargé : {h.downloaded / 1e6:.1f} Mo",
    ]
    if h.file_size is not None:
        gap = h.file_size - h.data_end
        lines.append(f"cohérence : fichier - fin des tenseurs = {gap} o "
                     + ("(OK)" if 0 <= gap < 4096 else "(INCOHÉRENT)"))
    lines.append("")
    for k, v in h.metadata.items():
        lines.append(f"  {k} = {_short(v)}")
    return "\n".join(lines)


def tensor_table_md(headers: list[Header]) -> str:
    """Table regroupée : `blk.N.xxx` -> `blk.{i}.xxx`, avec les couches, formes et types rencontrés."""
    groups: dict[str, dict] = OrderedDict()
    for h in headers:
        shard = os.path.basename(h.src.split("?")[0])
        for t in h.tensors:
            m = re.match(r"blk\.(\d+)\.(.+)", t.name)
            key, layer = (f"blk.{{i}}.{m.group(2)}", int(m.group(1))) if m else (t.name, None)
            g = groups.setdefault(key, {"layers": set(), "variants": defaultdict(int), "bytes": 0, "shards": set()})
            if layer is not None:
                g["layers"].add(layer)
            g["variants"][(tuple(t.shape), t.type)] += 1
            g["bytes"] += t.nbytes
            g["shards"].add(shard)

    def ranges(xs):
        xs = sorted(xs)
        out, start, prev = [], None, None
        for x in xs:
            if start is None:
                start = prev = x
            elif x == prev + 1:
                prev = x
            else:
                out.append(f"{start}-{prev}" if start != prev else f"{start}")
                start = prev = x
        if start is not None:
            out.append(f"{start}-{prev}" if start != prev else f"{start}")
        return ", ".join(out)

    rows = ["| Tenseur | Couches | Forme (ne0, ne1, …) × type | Total |", "|---|---|---|---|"]
    for key, g in groups.items():
        var = "<br>".join(f"{list(s)} {ty}" + (f" ×{n}" if n > 1 else "") for (s, ty), n in g["variants"].items())
        rows.append(f"| `{key}` | {ranges(g['layers']) or '—'} | {var} | {g['bytes'] / 2**20:,.1f} Mio |")
    return "\n".join(rows)


def structure(headers: list[Header]) -> dict:
    """Ce qui définit le modèle, sans les poids ni le vocabulaire : hyperparamètres typés et tenseurs par motif."""
    kv, tensors = OrderedDict(), OrderedDict()
    for h in headers:
        arch = h.metadata.get("general.architecture", "")
        for k, v in h.metadata.items():
            if k == "general.architecture" or (arch and k.startswith(arch + ".")):
                kv[k] = {"type": h.kv_types[k], "value": v}
        for t in h.tensors:
            m = re.match(r"blk\.(\d+)\.(.+)", t.name)
            key = f"blk.{{i}}.{m.group(2)}" if m else t.name
            g = tensors.setdefault(key, {"shape": t.shape, "type": t.type, "layers": []})
            if (g["shape"], g["type"]) != (t.shape, t.type):
                raise ValueError(f"{t.name} : forme ou type différents selon la couche")
            if m:
                g["layers"].append(int(m.group(1)))
    for g in tensors.values():
        g["layers"].sort()
    return {"metadata": kv, "tensors": dict(sorted(tensors.items()))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", nargs="+", help="URL(s) HTTP ou chemin(s) local(aux) de GGUF")
    ap.add_argument("--md", action="store_true", help="affiche la table des tenseurs en Markdown")
    ap.add_argument("--json", metavar="FICHIER", help="écrit métadonnées + tenseurs en JSON (sans les gros tableaux)")
    ap.add_argument("--structure", metavar="FICHIER", help="écrit les hyperparamètres typés et les tenseurs par motif")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows en cp1252 : les tokens contiennent de l'Unicode

    headers, ok = [], True
    for src in a.src:
        h = read_header(src)
        headers.append(h)
        print(summarize(h))
        print()
        ok &= h.file_size is None or 0 <= h.file_size - h.data_end < 4096

    total_dl = sum(h.downloaded for h in headers)
    print(f"Total téléchargé : {total_dl / 1e6:.1f} Mo ; tenseurs : {sum(len(h.tensors) for h in headers)}")
    if a.md:
        print()
        print(tensor_table_md(headers))
    if a.json:
        out = [{
            "src": h.src, "version": h.version, "file_size": h.file_size, "data_start": h.data_start,
            "metadata": {k: (v if not (isinstance(v, list) and len(v) > 64) else f"<array len {len(v)}>")
                         for k, v in h.metadata.items()},
            "tensors": [t.__dict__ for t in h.tensors],
        } for h in headers]
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    if a.structure:
        with open(a.structure, "w", encoding="utf-8", newline="\n") as f:
            text = json.dumps(structure(headers), indent=1, ensure_ascii=False)
            f.write(re.sub(r"\[[^\[\]{}]*\]", lambda m: " ".join(m.group(0).split()), text) + "\n")  # tableaux sur une ligne
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
