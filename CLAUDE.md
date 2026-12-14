# CLAUDE.md — a3b-engine : moteur d'inférence dédié Qwen4-35B-A3B

## Mission
Construire **from scratch** un moteur d'inférence local **spécialisé pour un seul modèle : Qwen4-35B-A3B**, qui maximise les tokens/seconde en décodage (batch 1, mono-utilisateur) sur la machine cible, **sans dégrader la qualité des sorties**. La baseline à battre est llama.cpp correctement réglé (Ollama n'est cité qu'à titre indicatif).

Le projet a trois buts, dans cet ordre :
1. **Apprendre** : la théorie et les concepts (architecture du modèle, kernels CUDA, profilage). L'utilisateur ne délègue pas le travail : il le comprend et en écrit une partie.
2. **Aller chercher le maximum** de tok/s, pas seulement un débit « suffisant ».
3. **Une vitrine GitHub** : repo public `a3b-engine`, licence MIT.

Le moteur n'améliore pas l'intelligence du modèle : il exécute les mêmes calculs, plus vite. Pas de fine-tuning ni d'entraînement dans le périmètre.

## Machine cible
⚠️ Ce n'est PAS le PC sur lequel ce fichier a été rédigé (portable RTX 4060 Laptop 8 Go / 16 Go de RAM, qui ne sert qu'à préparer). Aucun bench ni profil n'est valable ailleurs que sur la tour.
- GPU : NVIDIA **RTX 5060 Ti 16 Go** (PNY ; Blackwell grand public, **sm_120**, GDDR7 128 bits, ~448 Go/s, 32 Mo de L2 ; carte en PCIe 5.0 x8 mais **liaison en PCIe 4.0 x8** car la plateforme 5600X est en Gen4). Specs constructeur à confirmer par `nvidia-smi` sur la tour (D-024). Toolchain : **CUDA ≥ 12.8** et driver NVIDIA en modules noyau « open ». **Seul GPU** : le Ryzen 5600X n'a pas d'iGPU, la carte affiche aussi le bureau (VRAM perdue, à mesurer). Benchs et profils se font donc **en headless**, avec un développement en SSH depuis le portable (D-020).
- CPU : AMD Ryzen 5 5600X (Zen 3, 6 cœurs / 12 threads). SIMD : AVX2 + FMA. **Pas d'AVX-512, pas d'AVX-VNNI.**
- RAM : 32 Go DDR4 G.Skill 3600 MT/s, dual channel (~57 Go/s théoriques, à mesurer en effectif).
- Stockage : un seul SSD NVMe, partagé entre Windows et Linux.
- OS : **Ubuntu 24.04 LTS en dual-boot** (partition de ≥ 250 Go) pour le développement, le profilage et les benchs. Windows 11 sur l'autre partition. Un **portage Windows natif** est prévu plus tard : éviter les dépendances Linux-only inutiles. WSL2 est écarté (mmap lent depuis NTFS, ncu restreint, couche de plus).
- Au premier lancement sur la tour : vérifie ces infos (`nvidia-smi`, `nvcc --version`, `lscpu`, `free -h`, `sudo dmidecode -t memory`, `df -h`) et corrige cette section si besoin.

## Usage visé
- **Agent de code appelé depuis Claude Code**, qui exécute des tickets déjà cadrés par un modèle frontier (Opus). Langages : Python, Rust, C++, C#, C.
- Contexte : **optimisé pour 64K**, supporté jusqu'à 128K. Le prompt système et les outils de Claude Code consomment un socle fixe (~15-25K tokens, non vérifié).
- Thinking : tous les niveaux supportés (xhigh/high/low/off). Le niveau par défaut sera choisi **par la mesure** (qualité du ticket et temps total), pas a priori.
- Texte seul, pas de vision en v1.

## RÈGLE N°1 : ne pas halluciner
Ta date de coupure est antérieure à la sortie de Qwen4 (open weights publiés le 3-4 déc. 2026). Tes connaissances sur Qwen4, sur l'état actuel de llama.cpp, vLLM et SGLang, et sur les flags CLI récents sont donc **absentes ou périmées**.
- Avant d'affirmer quoi que ce soit sur le modèle, un flag, une PR, un format GGUF ou un benchmark : **vérifie** (web search/fetch, ou lecture du code source cloné).
- Sources de vérité, par ordre de priorité :
  1. Le `config.json` et le code de modélisation officiels (Hugging Face `Qwen/Qwen4-35B-A3B`, fichier `modeling_qwen4*.py` dans transformers).
  2. L'implémentation llama.cpp (arch `qwen4exp`, sous-module `third_party/llama.cpp`) : clone-la et lis le code.
  3. Le blog HF « Welcome Qwen 4 », la doc Unsloth, les model cards GGUF.
  4. Les articles de blog et les forums (à recouper, jamais suffisants seuls).
- Si tu ne peux pas vérifier : dis-le explicitement (« non vérifié »), ne devine pas.
- Toute info vérifiée qui sert au projet va dans `docs/qwen4-35b-a3b-reference.md`, avec sa source et sa date de vérification.
- N'invente jamais de numéro de PR, de nom de flag, de nom de tenseur GGUF ou de chiffre de benchmark.

## RÈGLE N°2 : « sans perte de qualité », défini précisément
- **Poids** : un seul fichier en v1, le **Q4_K_M de ggml-org** (+ son fichier MTP). On ne change pas de quantification sans accord explicite.
- **Référence qualité = llama.cpp sur ce même fichier.** À poids identiques, nos logits doivent correspondre aux siens : top-1 identique sur ≥ 99,5 % des positions, KL divergence moyenne < 1e-4 sur le corpus d'évaluation. Les écarts dus à l'ordre des opérations en flottant sont acceptables dans ces bornes ; au-delà, c'est un bug.
- Pas de référence Q8_0 : elle ne servirait qu'à comparer des quantifications entre elles, ce qui est hors périmètre (cf. `docs/DECISIONS.md`, D-008).
- **Interdit sans accord explicite** (ces techniques changent les sorties) : réduire le nombre d'experts actifs, sauter des experts ou des couches, recalibrer le routeur, quantifier le cache KV ou l'état DeltaNet plus que la baseline, faire de l'attention approximative au-delà de ce que QSA fait nativement, faire du décodage spéculatif sans vérification exacte.
- Décodage spéculatif (MTP) : la vérification doit garantir la même distribution de sortie (greedy exact ; échantillonnage par rejet correct en mode sampling).

## Ce qu'on sait du modèle (détails dans docs/qwen4-35b-a3b-reference.md)
- 40 couches = 10 × [3 Gated DeltaNet + 1 Qwen Sparse Attention], chaque couche suivie d'un MoE (256 experts, 8 routés + 1 partagé, intermediate 512). hidden 2048, vocab 248 320, 4 flux résiduels (hyper-connections).
- Table PLE n-gram (~20,5B params) à la couche d'indice 1 (la 2e) : lue par lookup (16 lignes de 128 dimensions par token).
- Tête MTP (~2B) pour le décodage spéculatif. Contexte natif 1M.
- Les points flous sont listés dans « Questions ouvertes » du fichier de référence : résous-les en lisant le code, pas en supposant.

## Modèle de performance (estimations à valider par la mesure)
- Le décodage batch 1 est limité par la bande passante mémoire. **Mesuré dans l'en-tête du GGUF** (2026-12-11) : ≈ 3,27 Go lus par token, dont 0,57 Go d'experts routés (Q4_K), 0,54 Go de LM head (Q8_0) et ~2,2 Go d'autres poids denses (surtout Q8_0). Plafond théorique tout-VRAM : **~137 tok/s** à 448 Go/s (calcul, D-024). Les poids denses dominent : ils restent en VRAM.
- Cœur Q4 ~21,4 Go (dont experts routés 18,1 Go, ~1,77 Mo par expert) contre ~14 Go de VRAM utilisable (moins le bureau, à mesurer) → une partie des experts en RAM. L'embedding `token_embd` (0,54 Go, une ligne lue par token) peut rester hors VRAM. PCIe x8 (~13 Go/s réels) : transférer des experts à la volée coûte cher.
- Budget RAM serré : experts CPU (~7-8 Go) + PLE (11,5 Go en IQ4_NL, mesuré ; ~1,2 Ko lus par token) + OS, sur 32 Go. Le PLE est en mmap avec **lecture anticipée asynchrone** (les n-grammes sont connus dès le token choisi ; le PLE n'est requis qu'à la couche 2). Les experts CPU sont verrouillés en RAM (`mlock`). Amendement envisagé (D-017, à confirmer en phase 1) : des lectures explicites depuis le NVMe au lieu du mmap. Le PLE est en lecture seule, donc aucune écriture sur le SSD ; pas de swap pendant les benchs.
- Cache KV : seules 10 couches en ont un (2 têtes KV × 256) → ≈ 20 Ko/token en fp16 (calcul maison), ~1,3 Go à 64K. Chaque Go de KV est un Go d'experts en moins en VRAM.
- Leviers sans perte, par gain attendu :
  1. Placement des experts expert par expert (et non couche par couche), guidé par les stats de routage mesurées sur le corpus de calibration. Vérifier d'abord ce que fait déjà `--moe-cache-mib` de llama.cpp.
  2. Fusion des kernels et capture de toute l'étape de décodage dans un CUDA graph ; à terme, kernels persistants / « megakernel » (possible car graphe statique, batch 1, un seul modèle).
  3. Recouvrement CPU/GPU dans chaque couche MoE, avec des kernels CPU AVX2 optimisés pour le 5600X.
  4. Décodage spéculatif exact : MTP en profondeur 2, plus un spéculatif par n-gram / prompt lookup (le code réécrit recopie souvent le contexte). Le gain est plus faible avec de l'offload : vérifier k tokens touche plus d'experts.
  5. Cache des préfixes entre les tours (crucial pour Claude Code : gros préfixe système répété).
  6. *(Conditionnel, selon M1.2)* Cache dynamique d'experts en VRAM, alimenté par le PCIe inoccupé : localité entre tokens et préchargement par prédiction du routage L → L+1. Sans effet sur les sorties, puisque le vrai routage décide toujours.
- Avec 448 Go/s côté GPU, la part CPU (experts en RAM, ~57 Go/s théoriques) pèse davantage dans le temps par token : chaque expert ramené en VRAM rapporte plus (D-024).
- Pas de transfert d'experts par PCIe à chaque token : le CPU lit la RAM ~3× plus vite que le PCIe x8. Les experts en RAM sont **calculés par le CPU**. Pas de quantification par expert en v1 (D-021).

## Métriques et critère de réussite
- **Métrique phare** : tok/s en décodage, batch 1, à **32K** de contexte.
- **Secondaires** : prefill tok/s ; temps jusqu'au premier token (TTFT) avec cache de préfixes, mesuré en **rejouant une vraie trace de session Claude Code** (enregistrée en phase 0) ; VRAM ; KLD.
- **Baseline** : llama.cpp réglé, sur un **commit figé**, re-benché à chaque jalon (il progresse chaque semaine sur ce modèle).
- **Réussite** : ≥ +10 % en décodage face au llama.cpp réglé de la même date, à qualité égale. Ce n'est pas un critère d'abandon : le projet continue même si le gain n'est pas garanti.

## Corpus
- Code uniquement. Répartition : **Python 35 %, Rust 35 %, C++ 12,5 %, C# 12,5 %, C 5 %**.
- Sources : les projets de l'utilisateur, du code open source sous licence permissive, des sessions Claude Code générées sur des tickets types (ajouter une feature, corriger un test, refactorer).
- Deux parties disjointes (sessions différentes) : **calibration ~70 %** (placement des experts) et **évaluation ~30 %** (benchs et KLD). Ne jamais optimiser sur la partie évaluation.

## Collaboration et apprentissage
- **L'utilisateur écrit** : la référence Python (phase 1.5), au moins un kernel CUDA par famille (GEMV dé-quantifiant, scan DeltaNet, top-k de l'indexer…), et prend les décisions d'architecture.
- **Claude écrit** : l'outillage (bench, KLD, dumps), le boilerplate (CMake, loader), des premières versions de kernels, des explications et des revues de code.
- **Règle** : rien n'est mergé que l'utilisateur ne sache expliquer.
- **Un cours par feature** : chaque merge s'accompagne d'un document `docs/cours/NN-sujet.md` qui explique les notions introduites (théorie, pourquoi ce choix, liens vers le code). Langue : français.
- Rythme : ~8-10 h/semaine ; **un jalon visible toutes les ~2 semaines**.

## Git et GitHub
- **Ne jamais t'ajouter en co-auteur** : pas de `Co-Authored-By: Claude`, pas de « Generated with Claude Code » dans les commits ni les PR. Les push se font uniquement au nom de l'utilisateur.
- Repo public dès la phase 0, licence MIT. Créditer ggml/llama.cpp (MIT) pour tout kernel repris ou adapté.
- Les poids du modèle ne vont jamais dans le repo.
- Ne présente « Qwen » que comme le modèle supporté, jamais comme si le projet était officiel.

## Principes de travail
- **Mesurer avant d'optimiser.** Aucune optimisation sans profil (nsys/ncu, perf) qui montre où va le temps.
- **Un changement à la fois**, benché, et noté dans `bench/RESULTS.md` (date, commit, config, tok/s décodage, tok/s prefill, VRAM, KLD).
- **Correctness d'abord** : chaque kernel a un test unitaire comparé à la référence Python ou à un kernel naïf.
- Les décisions d'architecture vont dans `docs/DECISIONS.md` (contexte, options, choix, raison).
- Tu tournes sur la machine de l'utilisateur : lance toi-même builds, tests et benchs. Ne présente jamais un chiffre de perf non mesuré comme mesuré.
- Avant toute opération longue (téléchargement > 10 Go, build > 10 min) ou destructive : demande.

## Architecture du moteur
- C++20 + CUDA (cible sm_120 ; binaires `89-real;120a-real` pour que les tests tournent aussi sur le portable en sm_89), CMake. Python pour les outils et la référence.
- Poids : GGUF chargé en mmap. Placement des tenseurs (VRAM / RAM verrouillée / mmap) décidé par un fichier de placement généré à partir des stats de routage.
- Tokenizer : **réutilisé** en v1 (HF `tokenizers` côté Python, une bibliothèque côté C++).
- Périmètre v1 : texte seul, batch 1, contexte ≤ 128K (optimisé 64K), thinking supporté. Hors v1 : vision, batching multi-requêtes, multi-GPU, format EXL3 (v2, D-023).
- **Contrainte de conception (D-023)** : dès la phase 2, la lecture des poids passe par une interface « format de poids » (chargeur + kernels de produit matrice-vecteur par type). Le reste du moteur (HC, DeltaNet, QSA, routage MoE, graphe, spéculatif) n'en dépend pas, pour que l'EXL3 s'ajoute comme un module.
- **Contrainte de conception (D-025)** : le chargeur lit et vérifie les hyperparamètres du GGUF (fichier incompatible = refus clair), et le placement, les stats de routage et le choix du MTP sont propres à chaque fichier de poids. But : accepter après la v1 une variante **abliterated** du même modèle, sans autre code de modèle.
- Arborescence :
  ```
  engine/      # cœur C++/CUDA (loader, graphe de décodage)
  kernels/     # kernels CUDA + CPU (AVX2) avec leurs tests
  reference/   # implémentation de référence Python (oracle)
  tools/       # scripts : comparaison de logits, stats de routage, KLD, corpus
  bench/       # scripts de bench + RESULTS.md
  docs/        # référence modèle, DECISIONS.md, PROFILING.md, cours/
  third_party/ # llama.cpp (référence/baseline), en sous-module
  ```

## Phases et critères de sortie
0. **Baseline et outillage.** Ubuntu installé (cf. `docs/setup-dual-boot.md`), driver + CUDA, llama.cpp buildé sur un commit figé, Q4_K_M + MTP téléchargés. Réglage optimal (flags vérifiés dans le code actuel). Enregistrement d'une trace Claude Code réelle. Scripts de bench reproductibles (décodage à 32K et 64K, prefill, TTFT). Harnais de qualité (top-1/KLD contre llama.cpp). Repo `a3b-engine` publié. → Sortie : chiffres baseline dans `bench/RESULTS.md`.
1. **Profilage.** nsys sur llama.cpp en décodage (GPU/CPU, kernels par token, temps par type d'op). Constitution du corpus (calibration/évaluation) et collecte des IDs d'experts routés par couche. → Sortie : `docs/PROFILING.md` + popularité des experts + estimation chiffrée des gains par levier.
1.5. **Référence Python** (écrite par l'utilisateur). Lecture du GGUF (paquet `gguf`), chaque couche implémentée simplement, en tranches verticales (voir phase 2). → Sortie : logits proches de llama.cpp, et un oracle pour tous les tests de kernels.
2. **Moteur C++/CUDA correct**, en tranches verticales, chacune validée contre les dumps de llama.cpp et la référence Python :
   1. embedding → couche 0 complète (hyper-connections + DeltaNet + MoE) ;
   2. couches 0-3 (premier bloc QSA + indexer) ;
   3. PLE à la couche 2 ;
   4. 40 couches + LM head → **premier token correct** ;
   → Sortie : génération identique à llama.cpp selon la Règle 2, même lente.
3. **Performance.** Leviers 1 à 3, chacun benché séparément. → Sortie : battre la baseline, sans régression de qualité.
4. **MTP + service.** Décodage spéculatif exact, cache de préfixes, serveur en streaming pour Claude Code, tests d'appels d'outils. → Sortie : cibles atteintes ou écart expliqué.
5. **Portage Windows natif** (MSVC + CUDA), après la v1.
6. **v2 : module de poids EXL3** (D-023). Le moteur lit en plus le format EXL3 (cible : `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB`, 2,5 bpw, tout en VRAM, sans offload) pour viser un débit nettement plus élevé, avec une perte de qualité acceptée (~2-3 points de top-1 face au BF16). → Sortie : sorties identiques à ExLlamaV3 sur le même fichier (critère à préciser), débit comparé au Q4_K_M et à ExLlamaV3.

## Points en suspens
- **API du serveur** : Anthropic Messages (`/v1/messages`) acceptée provisoirement, car Claude Code parle ce format (via `ANTHROPIC_BASE_URL`). À réexaminer en phase 4 : vérifier l'état de l'art à ce moment-là (proxy, support natif côté Claude Code, format des appels d'outils de Qwen4). Voir `docs/DECISIONS.md`, D-013.
