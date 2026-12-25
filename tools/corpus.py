"""Corpus de code (D-014) : textes de calibration et d'évaluation.

Usage :
    python tools/corpus.py            # construit corpus/calibration.txt et corpus/evaluation.txt,
                                      # plus evaluation-1.txt et -2.txt : ses deux moitiés, pour bench_server.py
    python tools/corpus.py --lock     # idem, puis fige les empreintes dans corpus.json

`corpus.json` liste les projets, chacun figé à un commit et sous licence permissive.
Les textes restent dans `corpus/`, ignoré par git : ce code n'est pas le nôtre.

Règles :
- un projet n'est que dans une partie, et aucun fichier n'est dans les deux ;
- proportions entre langages comptées en tokens Qwen4. À chaque étape, on ajoute un fichier
  du langage le plus en retard : le début du texte est donc déjà bien mélangé ;
- fichiers entiers, dans un ordre pseudo-aléatoire mais toujours le même.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import requests

try:  # certificats de l'OS, utile derrière un antivirus qui inspecte HTTPS
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path(__file__).with_name("corpus.json")
EXTENSIONS = {"python": (".py",), "rust": (".rs",), "cpp": (".cc", ".cpp", ".h", ".hpp"), "csharp": (".cs",), "c": (".c", ".h")}
# code recopié d'autres projets, généré, ou données de test
SKIP = re.compile(r"(^|/)(vendor|vendored|third_party|_vendor|packages|generated|obj|bin|testdata)/|\.(g|designer)\.cs$|gtest|gmock|(^|/)(parser|lexer)\.[ch]$", re.I)
SIZE_MIN, SIZE_MAX = 400, 60_000  # octets : ni fichiers vides, ni un seul fichier qui domine
SHARE_TOLERANCE = 2.0  # points (critère de M1.2)
# Découpage du tokenizer officiel (tokenization_qwen4.py:32, révision c93e56b8)
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def fetch(url: str, cache: Path) -> bytes:
    if not cache.is_file():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(cache)
    return cache.read_bytes()


def tokenizer(spec: dict, cache: Path):
    """Fonction texte -> tokens, avec le vocabulaire officiel de Qwen4 (sans tokens spéciaux)."""
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    path = cache / "tiktoken.model"
    if hashlib.sha256(fetch(spec["url"], path)).hexdigest() != spec["sha256"]:
        raise ValueError(f"{path} : sha256 inattendu")
    enc = tiktoken.Encoding("qwen4", pat_str=PATTERN, mergeable_ranks=load_tiktoken_bpe(str(path)), special_tokens={})
    return enc.encode_ordinary


def token_counter(spec: dict, cache: Path):
    encode = tokenizer(spec, cache)
    return lambda text: len(encode(text))


def source_files(src: dict, archive: bytes) -> list[tuple[str, str]]:
    """Fichiers retenus d'un projet : [(chemin, texte)], dans un ordre stable. Rien n'est écrit sur le disque."""
    out = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for m in tar:
            path = m.name.partition("/")[2]  # le premier dossier porte le nom du commit
            if not (m.isfile() and path.endswith(EXTENSIONS[src["lang"]]) and SIZE_MIN <= m.size <= SIZE_MAX) or SKIP.search(path):
                continue
            try:
                text = tar.extractfile(m).read().decode("utf-8-sig")
            except UnicodeDecodeError:
                continue
            out.append((f"{src['repo']}/{path}", text.replace("\r\n", "\n").rstrip() + "\n"))
    return sorted(out, key=lambda f: hashlib.sha256(f[0].encode()).digest())


def build_part(part: dict, shares: dict, files_of, count) -> tuple[str, dict[str, int], dict[str, int], set[str]]:
    """Renvoie (texte, tokens par langage, tokens par projet, empreintes des fichiers)."""
    queues = {}
    for lang in shares:
        own = [(s, files_of(s)) for s in part["sources"] if s["lang"] == lang]
        first = [f for s, fs in own if s.get("first") for f in fs]
        rest = [fs for s, fs in own if not s.get("first")]
        # les projets d'un langage se relaient, pour que le plus gros ne prenne pas toute la place
        mixed = [fs[i] for i in range(max(map(len, rest), default=0)) for fs in rest if i < len(fs)]
        queues[lang] = iter(first + mixed)
    tokens, by_repo, seen, pieces = Counter(), Counter(), set(), []
    while sum(tokens.values()) < part["tokens"]:
        lang = min(shares, key=lambda x: tokens[x] / shares[x])
        path, text = next(queues[lang], (None, None))
        if path is None:
            raise ValueError(f"pas assez de code en {lang} : {tokens[lang]} tokens")
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        piece = f"=== {path}\n{text}\n"
        n = count(piece)
        tokens[lang] += n
        by_repo["/".join(path.split("/")[:2])] += n
        pieces.append(piece)
    return "".join(pieces), dict(tokens), dict(by_repo), seen


def halves(text: str) -> tuple[str, str]:
    """Coupe au premier début de fichier après le milieu."""
    cut = text.index("\n=== ", len(text) // 2) + 1
    return text[:cut], text[cut:]


def check(manifest: dict, built: dict) -> None:
    """Parties disjointes et proportions respectées."""
    repos = [s["repo"].lower() for p in manifest["parts"].values() for s in p["sources"]]
    twice = [r for r, n in Counter(repos).items() if n > 1]
    if twice:
        raise ValueError(f"projet présent deux fois : {', '.join(twice)}")
    seen = [b[3] for b in built.values()]
    if len(set().union(*seen)) != sum(map(len, seen)):
        raise ValueError("un même fichier est dans les deux parties")
    for name, (_, tokens, _, _) in built.items():
        total = sum(tokens.values())
        for lang, share in manifest["shares"].items():
            got = 100 * tokens.get(lang, 0) / total
            if abs(got - share) > SHARE_TOLERANCE:
                raise ValueError(f"{name} : {got:.1f} % de {lang} au lieu de {share} %")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Construit le corpus de code à partir de corpus.json.")
    ap.add_argument("--out", type=Path, default=ROOT / "corpus")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--lock", action="store_true", help="fige les empreintes des textes construits")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    cache = a.out / "sources"

    def files_of(src: dict) -> list[tuple[str, str]]:
        name = f"{src['repo'].replace('/', '--')}-{src['commit'][:12]}.tar.gz"
        return source_files(src, fetch(f"https://codeload.github.com/{src['repo']}/tar.gz/{src['commit']}", cache / name))

    try:
        count = token_counter(manifest["tokenizer"], cache)
        built = {name: build_part(part, manifest["shares"], files_of, count) for name, part in manifest["parts"].items()}
        check(manifest, built)
        digests = {name: hashlib.sha256(b[0].encode()).hexdigest() for name, b in built.items()}
        if a.lock:
            manifest["sha256"] = digests
        elif digests != manifest["sha256"]:
            raise ValueError("le corpus construit n'est pas celui figé dans corpus.json (--lock pour le figer volontairement)")
    except (requests.RequestException, ValueError, OSError) as e:
        print(f"ÉCHEC : {e}")
        return 1

    for name, (text, tokens, by_repo, seen) in built.items():
        (a.out / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
        total = sum(tokens.values())
        print(f"{name} : {total} tokens, {len(seen)} fichiers, sha256 {digests[name][:16]}")
        print("  " + ", ".join(f"{k} {100 * v / total:.1f} %" for k, v in tokens.items()))
        print("  " + ", ".join(f"{k} {v}" for k, v in sorted(by_repo.items(), key=lambda kv: -kv[1])))
    for i, half in enumerate(halves(built["evaluation"][0]), 1):
        (a.out / f"evaluation-{i}.txt").write_text(half, encoding="utf-8", newline="\n")
        print(f"evaluation-{i} : {count(half)} tokens")
    if a.lock:
        # une source par ligne : le fichier reste lisible
        text = json.dumps(manifest, indent=2, ensure_ascii=False)
        text = re.sub(r"\{\n\s+(\"lang\"[^{}]*?)\n\s+\}", lambda m: "{" + re.sub(r"\n\s+", " ", m[1]) + "}", text)
        a.manifest.write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
