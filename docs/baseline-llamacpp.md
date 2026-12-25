# Baseline llama.cpp : flags et configuration de départ (issue #10)

Lu dans le code du sous-module `third_party/llama.cpp`, tag **b13186** (`d3178706`), le 2026-12-11. Les références `fichier:ligne` valent pour ce SHA. **Aucun chiffre de perf mesuré chez nous ici** : la config se règle sur la tour (M0.3). Révisé le 2026-12-24 (D-026, D-028) : grille du cache d'experts, mode de chargement, mise à jour du commit, plancher de bruit.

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
| `-lzm, --lazy-mode on\|auto\|off` | `common/arg.cpp:2697` | Lecture **à la demande** de certains tenseurs marqués par l'archi (le PLE `per_layer_token_embd`). `auto` (défaut) = activé pour les tenseurs **> 4 Gio**, donc pour le PLE de 11,5 Go. Mécanisme : mmap + `POSIX_MADV_RANDOM` sur ces plages, sans préchargement (`src/llama-mmap.cpp:746-748`). |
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
- Pages verrouillées en mmap : au plus **RAM/2 − 4 Gio** (`src/llama-moe-cache.cpp:880-887`), soit ~12 Gio sur 32, pour ~17 Gio d'experts. Le reste est téléversé plus lentement.
- **Condition du chemin rapide** (recherche et remplissage dans le graphe, passes de 1 à 8 tokens) : les experts doivent être dans le buffer hôte de CUDA (`supports_in_graph`, `src/llama-moe-cache.cpp:1563-1595`). D'après le code, c'est le cas avec `--load-mode none`, pas en mmap. Signe à chercher dans les logs : `look up and fill the cache within the graph`.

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
build-llama/bin/llama-bench -m $M -ngl 99 -fa 1 -t 6 \
    -ncmoe 12,14,16,18,20,22 \
    -d 32768,65536 -p 0 -n 128 -r 5 -o jsonl
```
→ donne le meilleur `--n-cpu-moe` à 32K et 64K. À compléter par `llama-fit-params` comme point de départ.

### 3.2 Décodage avec le cache d'experts : balayage avec `llama-server`
```bash
build-llama/bin/llama-server -m $M -ngl 99 -fa on -t 6 -np 1 -c 32768 --jinja \
    -cmoe --moe-cache-mib <M> --moe-cache-cpu-share <S> \
    --load-mode <L> --lazy-mode auto --cache-ram 0
```
Tous les experts partent en RAM (`-cmoe`), et la VRAM libre va au cache. Balayage **un paramètre à la fois**, dans cet ordre :
1. **L** ∈ {`none`, `mmap+mlock`}, à M = 8192 et S = 0. `none` est attendu gagnant (§ 2).
2. **M** ∈ {4096, 6144, 8192, 9216, 10240, puis +512 jusqu'à la limite de VRAM}, à S = 0.
3. **S** ∈ {0, 0.25, 0.5, 0.75, 1}, au meilleur M.
4. `-ub` ∈ {512, 1024, 2048} et `-t` ∈ {5, 6, 12}, au meilleur couple (M, S).

Mesure, pour chaque point du balayage (prompts : `corpus/evaluation-1.txt` et `-2.txt`, construits par `tools/corpus.py`) :
```bash
python bench/bench_server.py --name "llama.cpp, cache <M>, part CPU <S>" --prompt corpus/evaluation-1.txt --prompt corpus/evaluation-2.txt --depth 32768 \
    --out bench/raw/llama-<M>-<S>.json -- build-llama/bin/llama-server -m $M ... -lv 4
```
Pour la ligne officielle : `--depth 32768 65536 --trace traces/<session>.jsonl`, avec `-c` ≥ 65 792. `-lv 4` donne le taux de succès réel du cache d'experts.
- **Le cache est plus grand que `--moe-cache-mib`** (b13708, `src/llama-moe-cache.cpp:2645`) : les dernières couches sont déplacées dans la mémoire réservée au prefill, inutilisée pendant le décodage. Il y a donc deux réservoirs séparés. Le journal le dit : `moved N layers … to the compute buffer`. Vérifié sur un modèle jouet : `tools/moe_cache_sim.py` retrouve exactement les 286 défauts annoncés avec ce partage, contre 1 593 sans lui. Idée à garder pour notre moteur.
- **RAM** : `none` charge ~17,4 Gio (experts et `token_embd`) en mémoire épinglée. Le PLE reste lu à la demande, car `lazy-mode auto` fonctionne aussi hors mmap (`src/llama-model-loader.cpp:1592`). Vérifier avec `free -h`, et couper le swap (D-017).
- `--cache-ram 0` pour les benchs de décodage (8 Go de RAM rendus). Pour le TTFT sur la trace Claude Code, faire une **variante avec cache de prompts** (c'est l'équivalent de notre cache de préfixes).
- **Ordre de grandeur externe**, non reproduit (`arczhi/5060ti-qwen4`, RTX 5060 Ti 16 Go, Ryzen 9 9950X, KV q8_0, MTP, prompt de ~1 500 tokens) : 49 tok/s sans cache, 67 avec `-ncmoe 24` et 2 Gio, 127 avec `-cmoe` et 10 Gio. L'ancienne grille s'arrêtait à 3 Gio.

**Outils déjà fournis par llama.cpp** (b13186) :
- `scripts/moe-cache-tune.py -- llama-server -m $M -cmoe …` choisit `--moe-cache-mib` et `--moe-cache-cpu-share` : 6 essais, un modèle de temps ajusté, puis une simulation des autres réglages. À lancer en M0.3 avant notre propre balayage, pour vérifier que la baseline est bien réglée.
- `LLAMA_MOE_CACHE_TRACE=fichier` enregistre les experts choisis à chaque passe (`src/llama-moe-cache.cpp:1163`, format `:1482`). C'est la source des traces de M1.2, à donner à `tools/moe_cache_sim.py`. **Ne pas mesurer de vitesse en même temps** : la trace désactive la recherche dans le graphe (`:1174`). Enregistrer sans spéculatif, et la calibration et l'évaluation dans deux fichiers.

### 3.3 Avec MTP (seconde baseline officielle, palier 3 de D-027)
```bash
... (config 3.2 retenue) \
    --spec-type draft-mtp -md models/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-draft-n-max 2
```
Balayer `--spec-draft-n-max` ∈ {1, 2, 3}, puis revérifier M : le brouillon MTP (~1,1 Go) prend de la place au cache d'experts. Optionnel : ajouter `ngram-mod` (`--spec-type draft-mtp,ngram-mod`) et mesurer sur la trace Claude Code.

### 3.4 Points à trancher (décisions de l'utilisateur)
- **Cache KV** : f16 (proposé, référence qualité) ou q8_0 ? La fiche de référence signale que q8_0 passe par un kernel sparse-FA plus rapide (non vérifié dans le code). Proposition : baseline officielle en **f16**, et une ligne q8_0 en information dans `bench/RESULTS.md`.
- **Threads** : `-t 6` (cœurs physiques) proposé ; tester 5, 6 et 12.
- **Baselines officielles** (D-027, D-028) : la meilleure des configs 3.1 et 3.2 (sans spéculatif, palier 2), et la config 3.3 (avec MTP, palier 3).

## 4. Mise à jour du commit figé (M0.2)

À faire juste avant le build, puis ne plus changer jusqu'à la fin de M1.1. Les références `fichier:ligne` de ce document valent pour b13186 : revérifier celles qu'on utilise encore. Changements fusionnés depuis, lus dans les PR le 2026-12-24 :

| PR | Fusionnée | Effet |
|---|---|---|
| #33473 | 2026-12-15 | Le cache d'experts occupe pendant le décodage la VRAM réservée au prefill |
| #34769 | 2026-12-15 | Kernels MoE plus larges sur Blackwell (prefill, +5 à 8 % pour `-ub` 128 à 512 selon la PR, rien en décodage) |
| #34267 | 2026-12-16 | Part CPU calculée **en parallèle** du GPU, dans le graphe (notre levier 3) |
| #34318 | 2026-12-17 | `--moe-cache-fit` : choisit seul les réglages du cache |
| #34973 | 2026-12-17 | Même fusion de kernels avec ou sans recherche dans le graphe |
| #35301 | 2026-12-21 | Préchauffage du cache au chargement (`LLAMA_MOE_CACHE_WARMUP=0` pour le couper) |
| #35512 | 2026-12-23 | Expert partagé calculé pendant les transferts PCIe |

Après la mise à jour, `--moe-cache-fit` devient le point de départ du balayage 3.2. Il ne règle pas `--moe-cache-cpu-share`, qui reste à balayer.

## 5. Plancher de bruit (Règle 2, niveau 3 de D-026)

À mesurer **avant** les baselines de vitesse : llama.cpp contre lui-même, même build, même fichier, corpus d'évaluation.

```bash
# 1. Référence CPU
build-llama/bin/llama-perplexity -m $M -f corpus/evaluation.txt -c 512 --chunks 32 \
    --device none -ngl 0 --kl-divergence-base kld-cpu.bin
# 2. CUDA, mêmes texte et découpage
build-llama/bin/llama-perplexity -m $M -f corpus/evaluation.txt -c 512 --chunks 32 -ngl 99 -fa on \
    -cmoe --moe-cache-mib 8192 --load-mode none \
    --kl-divergence-base kld-cuda.bin
# 3. Plancher, puis contrôle de notre moteur (qui écrira le même format)
python tools/noise_floor.py measure kld-cpu.bin kld-cuda.bin --out plancher-512.json
python tools/noise_floor.py check   kld-cpu.bin moteur.bin   --floor plancher-512.json
```
- **Outil vérifié** le 2026-12-25 contre b13708, sur un modèle jouet (stories15M MoE, CPU contre CUDA) : mêmes KLD moyenne (0,002298), maximum (0,019129) et top-1 (94,455 %) que `--kl-divergence`. Écart de 0,15 % sur le 99e centile, à cause du stockage 16 bits des deux côtés.
- **Procédure répétée** le 2026-12-25 sur le Qwen4 miniature (#19, poids aléatoires, portable, b13708) : le plancher ci-dessus, `bench_server.py` avec cache d'experts, puis avec `draft-mtp`, vont au bout. Les chiffres obtenus ne disent rien du vrai modèle.
- L'étape 2 écrit un second fichier au lieu d'utiliser `--kl-divergence`, qui n'affiche que des moyennes. Pour vérifier notre outil, relancer une fois l'étape 2 avec `--kl-divergence-base kld-cpu.bin --kl-divergence` : les KLD et le top-1 doivent concorder.
- Le cache GPU est nécessaire à l'étape 2 : avec `-cmoe` seul, les experts seraient calculés par le CPU des deux côtés, et le bruit serait sous-estimé.
- Flags propres à cette mesure (`common/arg.cpp`) : `--kl-divergence-base` `:2508`, `--kl-divergence` `:2501`, `--chunks` `:1740`, `--device` `:2725`.
- Refaire une mesure à `-c 4096` : au-delà de 2 048 tokens, l'indexer QSA commence à écarter des blocs, ce qui ajoute une source de bruit.
- **Taille du fichier de logits** : ~0,5 Mo par position évaluée (248 320 valeurs sur 16 bits), et la moitié de chaque bloc est évaluée. Soit ~4 Go pour 32 blocs de 512, et ~33 Go pour 32 blocs de 4 096 : réduire `--chunks` à 8 dans ce cas. Compter le double, car on garde deux fichiers.
- Résultat à noter dans `bench/RESULTS.md` : KLD moyenne, KLD au 99e centile, top-1 et rapport des perplexités.
- Ordre de grandeur externe : KLD 0,046 et top-1 93,1 % entre CPU et Vulkan sur ce même Q4_K_M (issue llama.cpp #34491).
