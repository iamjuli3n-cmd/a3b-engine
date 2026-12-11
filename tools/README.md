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
| `gguf_header.py <url-ou-chemin>… [--md] [--json f]` | Lit métadonnées et table des tenseurs d'un GGUF par requêtes HTTP Range (quelques Mo au lieu de 33 Go) et vérifie la cohérence des tailles | #6 |
