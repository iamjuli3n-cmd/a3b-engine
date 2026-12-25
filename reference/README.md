# La référence Python

Ici, **c'est toi qui écris** (phase 1.5). Tu réécris Qwen4 en NumPy, le plus simplement possible. Cette version servira ensuite de corrigé à tous les kernels CUDA.

Pas besoin de la tour ni des 33 Go de poids : on travaille sur un **modèle miniature** de même architecture, à poids aléatoires. Il est fabriqué automatiquement.

## Comment ça marche
1. Ouvre `reference/blocks.py` : 7 fonctions vides t'attendent.
2. Lis la formule du bloc dans la [fiche](../docs/qwen4-35b-a3b-reference.md#blocs--formules-exactes-hyper-connections-deltanet-qsa-moe-ple-mtp), et l'idée dans le [cours 01](../docs/cours/01-architecture.md) si la section est écrite.
3. Écris la fonction, puis lance :
   ```bash
   .venv/Scripts/python reference/verifier.py      # Windows ; .venv/bin/python sous Linux
   ```
   Il s'arrête à la première étape à revoir. `--tout` les montre toutes.

Le corrigé vient des vrais calculs de llama.cpp. Une solution juste a un écart d'environ `1e-06` ; au-dessus de `1e-05`, il y a une erreur.

**L'astuce qui fait gagner du temps** : appelle `note("u", u)` dès que tu as calculé une valeur de la fiche. Le vérificateur la compare aussitôt, et tu vois **à quelle ligne** ça déraille, au lieu de chercher dans tout le bloc.

```python
def deltanet(x, W, p, hp, note=ignore):
    qkv_z = ...
    note("qkv_z", qkv_z)
```

## Lire les poids
Une ligne de la fiche comme `W_up [8192 × 256]` se lit « 8 192 sorties, 256 entrées ». C'est l'ordre de NumPy. Pour un lot de `T` tokens rangés en lignes, `W · x` s'écrit donc `x @ W.T`.

Les dimensions du modèle miniature :

| | Vrai modèle | Miniature |
|---|---|---|
| Taille du résidu `d` | 2 048 | 256 |
| Flux | 4 | 4 |
| Rang des hyper-connections | 256 | 32 |
| DeltaNet : têtes K, têtes V, taille | 16, 32, 128 | 4, 8, 32 |
| Experts, choisis | 256, 8 | 16, 4 |
| Couches | 40 | 8 |

N'écris jamais ces nombres en dur : prends-les dans `hp` ou dans la forme des tableaux. Ton code marchera alors tel quel sur le vrai modèle.

## Les étapes

### 1. `load_gguf` — lire le fichier
- **Outil** : le paquet `gguf`, déjà installé. Regarde `GGUFReader`, ses attributs `fields` et `tensors`, et la fonction `gguf.dequantize`.
- **À rendre** : `hp`, avec les clés sans leur préfixe `qwen4exp.`, et `W`, tout en `float32`.
- **Question** : pourquoi la forme d'un tenseur est-elle inversée entre `tensor.shape` et `tensor.data.shape` ?

### 2. `rms_norm` — la norme
- **Fiche** : début de « Hyper-connections ». Seulement la division, sans le gain γ.
- **Question** : à quoi sert le `1e-6` ? Le vérificateur te donne le cas où il compte.

### 3. `hc_mix` — lire les 4 flux
- **Fiche** : `HC_mix`. **Cours** : section 1.
- **Attention** à l'endroit exact de la division par 4, et à ce que l'on mélange : le résidu, ou le résidu normalisé ?
- `down_inject` contient deux matrices l'une sous l'autre.

### 4. `hc_combine` — écrire dans les 4 flux
- **Fiche** : `HC_combine`. Une ligne suffit.
- Ne modifie pas le `R` reçu, renvoie un nouveau tableau.

### 5. `deltanet` — la mémoire
Le plus gros morceau. **Cours** : section 2. Avance dans cet ordre, un `note` à chaque fois :
1. `qkv_z`, puis le découpage ;
2. `u` : la convolution. Le passé avant le premier token est nul. Vérifie dans quel sens on lit la fenêtre ;
3. `q`, `k`, `v` : quelle norme, et sur lesquels des trois ?
4. `beta` et `g` ;
5. la boucle sur les tokens. Écris-la vraiment comme une boucle, token par token, dans l'ordre des 4 étapes de la fiche. Note `o` et `S` **après** la boucle ;
6. la sortie `y`.

**Piège** : la fiche explique quelle tête K va avec quelle tête V.

### 6. `moe` — les experts
- **Fiche** : « MoE ». Commence par `p` et `E`, puis une boucle sur les tokens et les experts choisis.
- L'expert partagé tourne pour tous les tokens, avec sa propre porte.

### 7. `layer` — la couche 0
- **Fiche** : « Enchaînement d'une couche ». Il ne reste qu'à assembler.

## Quand tout est juste
Commite ton travail sur une branche et ouvre une PR (D-033). La suite, en M1.5b : la QSA et les couches 0 à 3.

---
Pour les curieux : `golden/couche0.npz` contient le corrigé chiffré (25 tokens de `def aire(r): return r`). Il se régénère avec `tools/make_golden.py`, qui demande [`dump_tensors`](../tools/dump/README.md).
