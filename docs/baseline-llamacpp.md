# Baseline llama.cpp : flags et configuration de départ (issue #10)

Lu dans le code du sous-module `third_party/llama.cpp`, tag **b13186** (`d3178706`), le 2026-12-11. Les références `fichier:ligne` valent pour ce SHA. **Aucun chiffre de perf ici** : la config se règle sur la tour (M0.3).

## 1. Les flags utiles, d'après le code

### Placement des poids
| Flag | Emplacement | Ce qu'il fait (d'après le code) |
|---|---|---|
| `-ngl, --n-gpu-layers N\|auto\|all` | `common/arg.cpp:2797` | Nombre de couches en VRAM. Défaut `auto`. |
| `-ot, --override-tensor motif=buft,…` | `common/arg.cpp:2741` | Force le type de buffer (ex. `CPU`) des tenseurs dont le nom correspond au motif (regex). Granularité : **un tenseur**, soit les 256 experts d'une couche d'un coup (`ffn_*_exps` est un tenseur 3D). |
| `-cmoe, --cpu-moe` | `common/arg.cpp:2747` | Tous les experts routés sur CPU. Motif `\.ffn_(up\|down\|gate\|gate_up)_(ch\|)exps` (`common/common.h:1301`). |
| `-ncmoe, --n-cpu-moe N` | `common/arg.cpp:2754` | Experts des **N premières couches** sur CPU (même motif). Granularité : couche. |
| `--moe-cache-mib N` | `common/arg.cpp:2764` | **Cache GPU des experts restés sur CPU**, de N Mio. Défaut 0 (désactivé). Voir § 2. |
| `--moe-cache-cpu-share F` | `common/arg.cpp:2774`, défaut `common/common.h:626` | Part (0 à 1) des défauts de cache **calculés par le CPU** au lieu d'être **téléversés** sur le GPU. Défaut **0.0** : tout défaut passe par le PCIe. |
| `-fit, --fit on\|off` | `common/arg.cpp:2876` | Ajuste automatiquement les arguments non fixés à la VRAM libre. `llama-fit-params` affiche les arguments trouvés (`tools/fit-params/README.md`). Bon point de départ, pas une config finale. |

### Chargement et PLE
| Flag | Emplacement | Ce qu'il fait |
|---|---|---|
| `-lm, --load-mode auto\|none\|mmap\|mlock\|mmap+mlock\|dio` | `common/arg.cpp:2678` | Mode de chargement. Défaut `auto` (mmap si possible). `mmap+mlock` verrouille en RAM (pas de swap). `dio` = Direct I/O. |
| `-lzm, --lazy-mode on\|auto\|off` | `common/arg.cpp:2697` | Lecture **à la demande** de certains tenseurs marqués par l'archi (le PLE `per_layer_token_embd`). `auto` (défaut) = activé pour les tenseurs **> 4 Gio**, donc pour le PLE de 11,5 Go. Mécanisme : mmap + `POSIX_MADV_RANDOM` sur ces plages, sans préchargement (`src/llama-mmap.cpp:745-747`). |
| `--ple, --shard FICHIER,…` | `common/arg.cpp:3052` | **Simple alias de `--shard`** : ajoute des fichiers GGUF au modèle, n'importe où sur le disque. Inutile pour le Q4_K_M ggml-org, dont le PLE est déjà dans le fichier 00002. Sert à remplacer le PLE par une autre précision (cf. veille, signet A). |
| `-ot "per_layer_token_embd=CPU"` | | Inutile en pratique : le PLE est déjà lu à la demande avec `lazy-mode auto`. |

### Contexte, attention, cache
| Flag | Emplacement | Ce qu'il fait |
|---|---|---|
| `-c, --ctx-size N` | `common/arg.cpp:1630` | Taille du contexte. |
| `-b` / `-ub` | `common/arg.cpp:1660` / `:1667` | Batch logique / physique (prefill). |
| `-fa, --flash-attn on\|off\|auto` | `common/arg.cpp:1746` | Flash attention. |
| `-ctk` / `-ctv TYPE` | `common/arg.cpp:2433` / `:2446` | Type du cache K / V. Défaut f16. |
| `-cram, --cache-ram N` | `common/arg.cpp:1707`, défaut `common/common.h:670` | Cache de prompts **en RAM** du serveur, défaut **8192 Mio**. À surveiller : 8 Go sur nos 32 Go de RAM. |
| `-np, --parallel N` | `common/arg.cpp:2531` | Nombre de slots du serveur. 1 pour nous. |
| `-t, --threads N` | `common/arg.cpp:1508` | Threads CPU (calcul des experts sur CPU). |

### Décodage spéculatif
| Flag | Emplacement | Ce qu'il fait |
|---|---|---|
| `--spec-type T1,T2,…` | `common/arg.cpp:4367`, noms `common/speculative.cpp:72-86` | Types disponibles : `draft-simple`, `draft-eagle3`, **`draft-mtp`**, **`draft-dflash`**, **`draft-dspark`**, **`draft-dflash2`**, `draft-lilicorr`, **`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`**. |
| `-md, --spec-draft-model FICHIER` | `common/arg.cpp:4359` | Modèle de brouillon (ex. le sidecar MTP). |
| `--spec-draft-n-max N` / `--spec-draft-n-min N` | `common/arg.cpp:4233` / `:4243` | Nombre de tokens proposés. Défaut n_max = **3** (`common/common.h:351`). La fiche de référence recommande 2 pour le MTP (non vérifié). |
| `--spec-ngram-mod-n-min/max` | `common/arg.cpp:4377` / `:4387` | Longueur des n-grammes du type `ngram-mod`. |

### Divers serveur
`--jinja` (`common/arg.cpp:3764`), `-rea, --reasoning on|off|auto` (`:3783`).

## 2. Ce que fait déjà `--moe-cache-mib` (important pour nos leviers)

`src/llama-moe-cache.h` et `src/llama-moe-cache.cpp` (2 143 lignes) :
- C'est un **cache GPU dynamique, expert par expert**, des experts dont le tenseur est resté sur CPU. Pour chaque couche, une « slot map » indique quels experts sont présents dans la VRAM.
- **Politique de remplacement** « ClassLRU » (`src/llama-moe-cache.cpp:45-50`) : un score CRF (récence + fréquence) avec une demi-vie de N tokens, conservé même après éviction ; une liste LRU par classe de fréquence (log2 du CRF) ; la victime est un slot vide, sinon celui qui maximise âge / 2^classe.
- **Défaut de cache** : soit **téléversé** sur le GPU (PCIe), soit **calculé par le CPU**, selon `--moe-cache-cpu-share`. Défaut : 100 % téléversé.
- Pour les petits ubatchs (décodage), le GPU fait la recherche et la copie **dans le graphe** quand il sait lire la mémoire hôte. Si les experts en mmap ne tiennent pas en RAM, les téléversements passent en Direct I/O.
- Pages verrouillées : au plus la moitié de la RAM, en laissant 4 Gio libres (`src/llama-moe-cache.cpp:880`).

**Conséquences pour le projet** (à noter dans DECISIONS au moment de M1.1) :
- La baseline a **déjà** un placement dynamique expert par expert. Notre levier 1 (placement statique par popularité) et notre levier 6 (cache dynamique) ne partent donc pas de zéro : ils doivent battre ce cache-là, pas `--n-cpu-moe` seul.
- Notre analyse disait que calculer les défauts **sur CPU** bat le PCIe (RAM lue ~3× plus vite). Or le défaut de llama.cpp est 100 % PCIe. **Il faut balayer `--moe-cache-cpu-share` de 0 à 1 dans le réglage de la baseline**, sinon on la sous-estime.
- Les drafters DFlash, DFlash2 et DSpark sont déjà intégrés (lien avec #12), ainsi que 5 variantes de spéculatif n-gram (lien avec le levier 4 élargi).

## 3. Configuration de départ proposée (à régler sur la tour en M0.3)

Principes : **qualité de référence** (pas de cache KV quantifié, Règle 2), batch 1, un seul slot, tour headless (D-020). On sépare deux baselines : sans spéculatif (métrique phare) et avec MTP.

### 3.1 Décodage sans spéculatif : balayage avec `llama-bench`
`llama-bench` connaît `-d` (profondeur de contexte, `tools/llama-bench/llama-bench.cpp:585`), `-ncmoe` (`:702`), `-ot` (`:912`), `-fa`, `-ctk`, `-lm`, `-lzm`, mais **pas** `--moe-cache-mib` ni le spéculatif (0 occurrence dans `llama-bench.cpp`).

```bash
M=models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf   # les fichiers 00002/00003 sont chargés automatiquement
./build/bin/llama-bench -m $M -ngl 99 -fa 1 -t 6 \
    -ncmoe 12,14,16,18,20,22 \
    -d 32768,65536 -p 0 -n 128 -r 5 -o jsonl
```
→ donne le meilleur `--n-cpu-moe` à 32K et 64K. À compléter par `llama-fit-params` comme point de départ.

### 3.2 Décodage avec le cache d'experts : balayage avec `llama-server`
```bash
./build/bin/llama-server -m $M -ngl 99 -fa on -t 6 -np 1 -c 32768 --jinja \
    --n-cpu-moe <N> --moe-cache-mib <M> --moe-cache-cpu-share <S> \
    --load-mode mmap+mlock --lazy-mode auto --cache-ram 0
```
Grille : N ∈ {meilleur N de 3.1, +4, +8}, M ∈ {0, 1024, 2048, 3072}, S ∈ {0, 0.5, 1}. Mesure : tok/s en décodage sur un prompt de 32K, médiane de 5 runs, par un script de bench (M0.3).
- `mmap+mlock` : les experts CPU restent en RAM (pas de swap, cf. D-017 amendé).
- `--cache-ram 0` pour les benchs de décodage (8 Go de RAM rendus). Pour le TTFT sur la trace Claude Code, faire une **variante avec cache de prompts** (c'est l'équivalent de notre cache de préfixes).

### 3.3 Avec MTP (baseline secondaire, à comparer à notre M4.1)
```bash
... (config 3.2 retenue) \
    --spec-type draft-mtp -md models/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-draft-n-max 2
```
Balayer `--spec-draft-n-max` ∈ {1, 2, 3}. Optionnel : ajouter `ngram-mod` (`--spec-type draft-mtp,ngram-mod`) et mesurer sur la trace Claude Code.

### 3.4 Points à trancher (décisions de l'utilisateur)
- **Cache KV** : f16 (proposé, référence qualité) ou q8_0 ? La fiche de référence signale que q8_0 passe par un kernel sparse-FA plus rapide (non vérifié dans le code). Proposition : baseline officielle en **f16**, et une ligne q8_0 en information dans `bench/RESULTS.md`.
- **Threads** : `-t 6` (cœurs physiques) proposé ; tester 5, 6 et 12.
- **Baseline officielle** = la meilleure des configs 3.1 et 3.2 (sans spéculatif). La config 3.3 est rapportée à part.
