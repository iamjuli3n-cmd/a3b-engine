"""État de la machine : relevé pour M0.2 et contrôle des conditions avant un bench.

Usage :
    python tools/machine.py            # relevé complet en Markdown (M0.2)
    python tools/machine.py --check    # seulement les conditions de bench

Le relevé est fait pour être publié : numéros de série, UUID, adresses MAC, nom
d'utilisateur et nom de la machine sont retirés. À relire quand même avant de
le committer.
"""

from __future__ import annotations

import argparse
import getpass
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

TARGET_GPU = "RTX 5060 Ti"
SECRET_LINE = re.compile(r"serial|uuid|asset tag|\bWWN\b|\bEUI\b", re.I)
MAC = re.compile(r"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b", re.I)

REPORT = [
    ["nvidia-smi"],
    ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,display_active,pcie.link.gen.max,pcie.link.width.max", "--format=csv"],
    ["nvcc", "--version"],
    ["cmake", "--version"],
    ["gcc", "--version"],
    ["uname", "-sr"],
    ["lscpu"],
    ["free", "-h"],
    ["swapon", "--show"],
    ["df", "-h", "-x", "tmpfs"],
    ["sudo", "-n", "dmidecode", "-t", "memory"],
    ["sudo", "-n", "smartctl", "-A", "/dev/nvme0"],
]


def run(cmd: list[str], timeout: float = 20) -> str | None:
    """Sortie d'une commande, ou None si elle est absente ou échoue."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def scrub(text: str, user: str | None = None, host: str | None = None) -> str:
    """Retire ce qui identifie la personne ou le matériel."""
    user = getpass.getuser() if user is None else user
    host = platform.node() if host is None else host
    text = "\n".join(line for line in text.splitlines() if not SECRET_LINE.search(line))
    text = MAC.sub("<mac>", text)
    for home in {str(Path.home()), Path.home().as_posix()}:
        text = text.replace(home, "~")
    for name, mask in ((user, "<user>"), (host, "<machine>")):
        if len(name) > 2:
            text = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", mask, text)
    return text


def gpu() -> dict:
    """Première carte vue par nvidia-smi ; dictionnaire vide sans carte NVIDIA."""
    keys = ["name", "driver_version", "memory.total", "memory.used", "display_active", "pcie.link.gen.max", "pcie.link.width.max", "temperature.gpu"]
    out = run(["nvidia-smi", f"--query-gpu={','.join(keys)}", "--format=csv,noheader,nounits"])
    return dict(zip(keys, (v.strip() for v in out.splitlines()[0].split(",")))) if out else {}


def gpu_programs() -> list[str]:
    """Programmes de calcul présents sur le GPU."""
    out = run(["nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader"])
    return [os.path.basename(line.strip().replace("\\", "/")) for line in (out or "").splitlines() if line.strip()]


def warnings(info: dict, programs: list[str], swaps: str | None, governor: str | None) -> list[str]:
    """Conditions qui faussent un bench (D-017, D-020)."""
    out = []
    if TARGET_GPU not in info.get("name", ""):
        out.append(f"ce n'est pas la machine cible ({info.get('name', 'aucune carte NVIDIA')}) : résultats à ne pas publier")
    if info.get("display_active") == "Enabled":
        out.append("un écran est actif sur la carte : passer en headless (sudo systemctl isolate multi-user.target)")
    if programs:
        out.append(f"autres programmes sur le GPU : {', '.join(sorted(set(programs)))}")
    if swaps and len(swaps.strip().splitlines()) > 1:
        out.append("swap actif : le couper pendant les benchs (sudo swapoff -a)")
    if governor and governor.strip() != "performance":
        out.append(f"CPU en mode « {governor.strip()} » : passer en « performance » (sudo cpupower frequency-set -g performance)")
    return out


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text()
    except OSError:
        return None


def bench_warnings() -> list[str]:
    return warnings(gpu(), gpu_programs(), _read("/proc/swaps"), _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"))


def report() -> str:
    parts = ["# Relevé de la machine\n"]
    for cmd in REPORT:
        out = run(cmd)
        body = scrub(out).strip() if out is not None else "(commande absente, ou droits insuffisants : lancer `sudo -v` avant)"
        parts.append(f"## `{' '.join(cmd)}`\n```text\n{body or '(vide)'}\n```\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Relevé de la machine et conditions de bench.")
    ap.add_argument("--check", action="store_true", help="n'affiche que les conditions qui faussent un bench")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if not a.check:
        print(report())
        return 0
    found = bench_warnings()
    print("\n".join(f"ATTENTION : {w}" for w in found) or "Conditions de bench correctes.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
