"""Poids du modèle : liste figée (tailles et sha256), téléchargement et vérification.

Usage :
    python tools/model_files.py models              # vérifie les fichiers présents
    python tools/model_files.py models --download   # télécharge ce qui manque (~34 Go), puis vérifie

Un téléchargement interrompu reprend où il s'était arrêté.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import requests

try:  # certificats de l'OS, utile derrière un antivirus qui inspecte HTTPS
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

# Lu avec l'API de Hugging Face le 2026-12-25. Cœur du 2026-12-04, MTP du 2026-12-07.
BASE_URL = "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd686ae33d406931faf76db98fc6cb9c06"
FILES = {
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf": (10948032, "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"),
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf": (27989660224, "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"),
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf": (4897230240, "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"),
    "mtp-Qwen4-35B-A3B-Q4_0.gguf": (1087188640, "a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57"),
}


def problem(path: Path, size: int, sha256: str) -> str | None:
    """Ce qui ne va pas avec ce fichier, ou None s'il est exactement celui attendu."""
    if not path.is_file():
        return "absent"
    if path.stat().st_size != size:
        return f"taille de {path.stat().st_size} octets au lieu de {size}"
    with open(path, "rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    return None if got == sha256 else f"sha256 différent ({got[:16]}…) : fichier abîmé ou autre version"


def download(name: str, size: int, folder: Path) -> None:
    """Télécharge dans `<nom>.part`, puis renomme : un fichier au bon nom est toujours complet."""
    part = folder / (name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        raise ValueError(f"{part} est plus grand que prévu : le supprimer et relancer")
    if have < size:
        r = requests.get(f"{BASE_URL}/{name}", headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=60)
        with r:
            r.raise_for_status()
            if have and r.status_code != 206:
                have = 0  # le serveur renvoie tout : repartir de zéro
            with open(part, "ab" if have else "wb") as f:
                for chunk in r.iter_content(8 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    print(f"\r{name} : {have / 1e9:.2f} / {size / 1e9:.2f} Go", end="", flush=True)
        print()
    part.replace(folder / name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Télécharge et vérifie les poids du modèle.")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--download", action="store_true", help="télécharge les fichiers absents")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    if a.download:
        a.folder.mkdir(parents=True, exist_ok=True)
        missing = {n: s for n, (s, _) in FILES.items() if not (a.folder / n).exists()}
        started = sum(p.stat().st_size for n in missing if (p := a.folder / (n + ".part")).exists())
        need, free = sum(missing.values()) - started, shutil.disk_usage(a.folder).free
        if need > free:
            print(f"ÉCHEC : il faut {need / 1e9:.1f} Go, il reste {free / 1e9:.1f} Go sur le disque")
            return 1
        try:
            for name, size in missing.items():
                download(name, size, a.folder)
        except (requests.RequestException, OSError, ValueError) as e:
            print(f"\nÉCHEC : {e}\nRelancer la même commande pour reprendre.")
            return 1

    bad = 0
    for name, (size, sha) in FILES.items():
        why = problem(a.folder / name, size, sha)
        bad += why is not None
        print(f"{'OK    ' if why is None else 'ÉCHEC '} {name}{'' if why is None else ' : ' + why}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
