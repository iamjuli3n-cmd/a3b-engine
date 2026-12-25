#!/usr/bin/env bash
# Prépare la tour sous Ubuntu 24.04 (M0.2), étape par étape. Guide : docs/setup-tour.md
# Ne touche ni au driver NVIDIA, ni aux partitions. Chaque étape peut être relancée sans risque.
set -euo pipefail
cd "$(dirname "$0")/.."

CUDA=13.5        # sm_120 demande >= 12.8 ; 13.x demande un driver >= 580 (notes de version NVIDIA)
DRIVER_MIN=580
NVIDIA_REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
LLAMA=third_party/llama.cpp
BUILD=build-llama

say() { printf '\n== %s\n' "$*"; }
install() { sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"; } # sans question ni superflu
die() { printf 'ÉCHEC : %s\n' "$*" >&2; exit 1; }

submodule() { [ -f "$LLAMA/CMakeLists.txt" ] || git submodule update --init "$LLAMA"; }

step_deps() { # outils de compilation, de mesure, et accès SSH depuis le portable (D-020)
    sudo apt-get update
    install build-essential cmake ninja-build git curl ca-certificates libssl-dev \
        python3-venv dmidecode smartmontools linux-tools-generic openssh-server
    # sans cette limite, llama.cpp ne peut pas verrouiller ~18 Go de poids en RAM (--load-mode mmap+mlock)
    echo "$(id -un) - memlock unlimited" | sudo tee /etc/security/limits.d/90-a3b-engine.conf >/dev/null
    say "Fermer puis rouvrir la session pour activer la limite de mémoire verrouillée."
}

step_python() { # environnement Python et tests des outils
    submodule # le paquet gguf vient de là
    [ -d .venv ] || python3 -m venv .venv
    .venv/bin/pip install -q -r tools/requirements.txt
    .venv/bin/python -m pytest -q tools bench
}

step_cuda() { # CUDA Toolkit seul, sans driver
    command -v nvidia-smi >/dev/null || die "pas de driver NVIDIA (docs/setup-dual-boot.md, étape 5)"
    local driver
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    [ "${driver%%.*}" -ge "$DRIVER_MIN" ] || die "driver $driver, il faut >= $DRIVER_MIN pour CUDA $CUDA"
    modinfo -F license nvidia | grep -q GPL || die "modules noyau propriétaires : la RTX 5060 Ti exige la variante « open »"
    cuda_repo
    install "cuda-toolkit-${CUDA/./-}"
    echo "export PATH=/usr/local/cuda-$CUDA/bin:\$PATH" | sudo tee /etc/profile.d/a3b-cuda.sh >/dev/null
    "/usr/local/cuda-$CUDA/bin/nvcc" --version
}

cuda_repo() {
    # Le dépôt de NVIDIA contient aussi des drivers, qui remplaceraient celui d'Ubuntu à la prochaine mise à jour.
    sudo tee /etc/apt/preferences.d/a3b-no-nvidia-driver >/dev/null <<PIN
Package: nvidia-* libnvidia-* xserver-xorg-video-nvidia* cuda-drivers*
Pin: origin developer.download.nvidia.com
Pin-Priority: -1
PIN
    local tmp
    tmp=$(mktemp -d)
    curl -fsSL -o "$tmp/keyring.deb" "$NVIDIA_REPO/cuda-keyring_1.1-1_all.deb"
    sudo dpkg -i "$tmp/keyring.deb"
    rm -r "$tmp"
    sudo apt-get update
}

step_llama() { # llama.cpp au commit figé du sous-module
    export PATH="/usr/local/cuda-$CUDA/bin:$PATH"
    command -v nvcc >/dev/null || die "nvcc absent : lancer d'abord l'étape cuda"
    submodule
    cmake -S "$LLAMA" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON \
        -DCMAKE_CUDA_ARCHITECTURES=120a-real -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF
    cmake --build "$BUILD" --target llama-server llama-bench llama-perplexity llama-cli
    local sha
    sha=$(git -C "$LLAMA" rev-parse --short=7 HEAD)
    "$BUILD/bin/llama-server" --version 2>&1 | tee /dev/stderr | grep -q "$sha" || die "le binaire n'affiche pas le commit figé $sha"
    # enregistreur de tenseurs, compilé contre la même version (tools/dump/README.md)
    g++ -std=c++20 -O2 -I"$LLAMA/include" -I"$LLAMA/ggml/include" tools/dump/dump_tensors.cpp \
        -L"$BUILD/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/$BUILD/bin" -o "$BUILD/bin/dump_tensors"
}

step_model() { # ~34 Go, reprend si interrompu
    .venv/bin/python tools/model_files.py models --download
}

step_report() { # relevé à relire, puis à committer
    sudo -v
    .venv/bin/python tools/machine.py >docs/machine.md
    say "Relevé écrit dans docs/machine.md"
}

step_bench() { # conditions de mesure, jusqu'au prochain redémarrage
    sudo swapoff -a
    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null
    .venv/bin/python tools/machine.py --check
}

STEPS="deps python cuda llama model report bench"
if [ $# -eq 0 ]; then
    echo "Usage : bash tools/setup_tower.sh ÉTAPE..."
    echo "Dans l'ordre :"
    for s in $STEPS; do grep "^step_$s()" "$0" | sed 's/^step_\([a-z]*\)() { #/  \1 :/'; done
    exit 1
fi
[ "$(id -u)" -ne 0 ] || die "à lancer avec ton compte, pas en root (sudo est demandé quand il le faut)"
for s in "$@"; do
    case " $STEPS " in *" $s "*) ;; *) die "étape inconnue : $s (parmi : $STEPS)" ;; esac
done
for s in "$@"; do
    say "Étape $s"
    "step_$s"
done
