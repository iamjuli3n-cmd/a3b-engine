# tools/

Scripts Python : comparaison de logits, lecture du GGUF, stats de routage, KLD, corpus.

## Installation
```
uv venv .venv
uv pip install -r tools/requirements.txt      # ajouter --system-certs si un antivirus inspecte le HTTPS
.venv/Scripts/python -m pytest                # Windows ; .venv/bin/python sous Linux
```
Le paquet `gguf` vient du sous-module `third_party/llama.cpp/gguf-py` (même SHA que la baseline).

## Outils
| Script | Rôle | Issue |
|---|---|---|
| `logits_compare.py ref.npy test.npy` | Règle n°2 : top-1 ≥ 99,5 % et KLD moyenne < 1e-4 entre deux matrices de logits [n_pos, n_vocab] | #9 |
| `noise_floor.py measure\|check` | Règle n°2, niveau 3 (routage libre) : plancher de bruit de llama.cpp contre lui-même, puis KLD ≤ 1,2 × plancher et perplexité à ± 1 % | #13 |
| `llama_logits.py` | Lit et écrit les fichiers `--kl-divergence-base` de llama.cpp (module) | #13 |
| `moe_cache_sim.py eval.trace --calib calib.trace` | Rejoue des traces de routage dans un cache d'experts simulé : défauts et octets par passe selon la taille, la politique et le nombre de tokens. Donne aussi la couverture, la réutilisation et la prédiction L → L+1 | #14 |
| `setup_tower.sh ÉTAPE` | Prépare la tour : dépendances, CUDA, llama.cpp, poids. Guide : `docs/setup-tour.md` | #16 |
| `model_files.py models [--download]` | Télécharge et vérifie les poids (tailles et sha256 figés) | #16 |
| `ngram_lookup.py traces/…` | Tokens par passe qu'un spéculatif par n-gram accepterait sur des traces Claude Code. Résultats : `docs/PROFILING.md` | #18 |
| `corpus.py` | Construit le corpus de code (calibration 700K tokens, évaluation 300K) à partir des projets figés dans `corpus.json` | #17 |
| `machine.py [--check]` | Relevé de la machine sans donnée personnelle (M0.2) ; `--check` : conditions qui faussent un bench | #16 |
| `dump/dump_tensors.cpp` | Enregistre chaque étape de calcul de llama.cpp en `.npy` : le corrigé de la référence Python et des kernels. Voir `dump/README.md` | #20 |
| `make_golden.py chemin/vers/dump_tensors` | Régénère le corrigé chiffré de la référence Python (`reference/golden/`) | #21 |
| `mini_model.py models/mini [--quantize llama-quantize]` | Fabrique un Qwen4 miniature à poids aléatoires (21 Mo aux types du vrai fichier, 124 Mo en F32), et son MTP. Sert à tester la référence, le chargeur, les kernels et les outils sans les vrais poids. La structure vient de `model/*.json` | #19 |
| `gguf_header.py <url-ou-chemin>… [--md] [--json f] [--structure f]` | Lit métadonnées et table des tenseurs d'un GGUF par requêtes HTTP Range (quelques Mo au lieu de 33 Go) et vérifie la cohérence des tailles | #6 |
| `trace_proxy.py [--port 8787]` | Proxy local entre Claude Code et l'API : transmet tout à l'identique et enregistre chaque échange dans `traces/*.jsonl` (corps brut, réponse SSE horodatée). Les en-têtes d'authentification ne sont **jamais** écrits. `traces/` est ignoré par git. | #8 |
| `trace_replay.py trace.jsonl [--list] [--index N] [--target URL]` | Rejoue des requêtes d'une trace, corps identique à l'octet près, et mesure le temps jusqu'au premier octet et jusqu'au premier token (TTFT). | #8, #15 |
