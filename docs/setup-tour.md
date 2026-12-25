# Préparer la tour sous Ubuntu (M0.2)

À suivre après `docs/setup-dual-boot.md`, une fois Ubuntu 24.04 et le driver NVIDIA installés. Tout passe par `tools/setup_tower.sh`, une étape à la fois. Chaque étape peut être relancée.

## 0. Récupérer le projet
```bash
sudo apt install -y git
git clone https://github.com/iamjuli3n-cmd/a3b-engine.git ~/a3b-engine && cd ~/a3b-engine
```

## 1. Outils et environnement Python
```bash
bash tools/setup_tower.sh deps      # compilateur, CMake, SSH, limite de mémoire verrouillée
# fermer puis rouvrir la session
bash tools/setup_tower.sh python    # .venv, puis tous les tests des outils
```
`deps` installe un serveur SSH, pour développer depuis le portable (D-020). Il accepte les mots de passe sur le réseau local : ne pas ouvrir le port 22 sur la box.

## 2. CUDA
```bash
bash tools/setup_tower.sh cuda      # 3,7 Go à télécharger
```
- **Version : 13.5**, la dernière au 2026-12-25. Elle demande un driver ≥ 580 ([notes de version NVIDIA](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html), tableau 3), et Ubuntu 24.04 propose `nvidia-driver-620-open`. llama.cpp publie lui-même ses binaires avec CUDA 13.5.
- **Le driver reste celui d'Ubuntu.** Le dépôt de NVIDIA contient aussi des drivers, que l'étape bloque dans `/etc/apt/preferences.d/a3b-no-nvidia-driver`.
- `nsys` et `ncu` (phase 1) sont inclus.

## 3. Mettre à jour le commit figé de llama.cpp (D-028)
Une seule fois, juste avant de compiler, puis on n'y touche plus jusqu'à la fin de M1.1.
```bash
git -C third_party/llama.cpp fetch --tags
git -C third_party/llama.cpp checkout <tag choisi>
.venv/bin/python -m pytest tools bench -q     # la politique de cache est comparée au nouveau C++
```
Puis committer le sous-module et mettre à jour `docs/baseline-llamacpp.md` (§ 4). Vérifié d'avance avec b13708 : format des logits, traces de routage, politique de cache et API du serveur conviennent à nos outils.

## 4. Compiler et télécharger
```bash
bash tools/setup_tower.sh llama     # dans build-llama/, vérifie que le binaire affiche le commit figé
bash tools/setup_tower.sh model     # ~34 Go dans models/, tailles et sha256 vérifiés
.venv/bin/python tools/corpus.py    # textes de bench dans corpus/, empreintes vérifiées
```

## 5. Relevé de la machine
```bash
bash tools/setup_tower.sh report    # écrit docs/machine.md : à relire, puis à committer
```
Corriger ensuite la section « Machine cible » de `CLAUDE.md`. Les numéros de série, le nom d'utilisateur et le nom de la machine sont retirés automatiquement.

## 6. Conditions de bench
Depuis le portable, en SSH :
```bash
nvidia-smi --query-gpu=memory.used --format=csv     # avec le bureau
sudo systemctl isolate multi-user.target            # ferme la session graphique (enregistrer son travail avant)
nvidia-smi --query-gpu=memory.used --format=csv     # sans : l'écart est à noter (D-020)
bash tools/setup_tower.sh bench                     # swap coupé, CPU en mode performance, puis contrôle
```
Pour revenir au bureau : `sudo systemctl isolate graphical.target`. Swap et mode du CPU reviennent au prochain redémarrage.

## Ce qui a été testé, et ce qui ne l'a pas été
Le 2026-12-25, dans une Ubuntu 24.04.5 minimale sous WSL :

| Étape | Testé | Pas testé |
|---|---|---|
| `deps`, `python` | En entier ; les 50 tests passent sous Linux | |
| `cuda` | Refus d'un driver trop vieux ou propriétaire, dépôt, blocage des drivers | Installation réelle (seulement simulée : 112 paquets, aucun driver) |
| `llama` | Options et cibles CMake de b13186, sans CUDA | Compilation avec CUDA pour sm_120 |
| `model` | Reprise, fichier abîmé, disque plein, avec un serveur local | Téléchargement réel |
| `report` | Oui, sous WSL | `dmidecode` et `smartctl` sur du vrai matériel |
| `bench` | Contrôle des conditions | Swap et mode du CPU |
