# Décisions d'architecture et de projet

Format : contexte, options, choix, raison. Les décisions D-001 à D-018 sont issues de la séance de cadrage (« grilling ») du 2026-12-09.

---

## D-001 — Machine cible
- **Contexte** : le premier CLAUDE.md a été rédigé sur un portable (RTX 4060 Laptop 8 Go, 16 Go de RAM) qui n'est pas la cible.
- **Choix** : la cible est la tour (RTX 5060 Ti 16 Go, Ryzen 5 5600X, 32 Go DDR4-3600 ; GPU corrigé le 2026-12-13, cf. D-024). Le portable sert uniquement à préparer.
- **Raison** : sur le portable, le cœur Q4 (~21 Go) ne tient pas dans VRAM + RAM. Le régime de performance serait tout autre, et les profils fausseraient les conclusions.

## D-002 — Moteur from scratch plutôt que fork de llama.cpp
- **Options** : (a) fork de llama.cpp avec les leviers 1 à 3 ; (b) moteur dédié from scratch.
- **Choix** : (b). llama.cpp sert de référence de qualité et de baseline.
- **Raison** : le but principal est d'apprendre, et on vise le maximum de tok/s, pas un débit « suffisant ». Un moteur dédié (un modèle, batch 1, graphe statique) permet des optimisations hors de portée de ggml : fusion de couches entières, kernels persistants, ordonnancement CPU/GPU sur mesure.
- **Coût accepté** : ~7 à 12 mois à ~8-10 h par semaine.

## D-003 — Référence Python avant le C++ (phase 1.5)
- **Choix** : l'utilisateur écrit une implémentation lente en PyTorch/numpy qui lit le GGUF.
- **Raison** : c'est là qu'on apprend la théorie (lecture du code officiel ligne par ligne), et elle devient l'oracle des tests de kernels.

## D-004 — Mode de collaboration
- **Choix** :
  - L'utilisateur écrit la référence Python et au moins un kernel par famille, et prend les décisions.
  - Claude écrit l'outillage et le boilerplate, et fait les explications et les revues.
  - Un document de cours accompagne chaque feature (`docs/cours/`).
  - Rien n'est mergé que l'utilisateur ne sache expliquer.
  - Aucun co-auteur Claude dans git, et les push se font au nom de l'utilisateur.
- **Raison** : apprentissage, et projet vitrine personnel.

## D-005 — OS : Ubuntu 24.04 LTS en dual-boot sur le SSD unique
- **Options** : (a) dual-boot Linux ; (b) Windows natif ; (c) WSL2 ; (d) Linux sur une clé USB.
- **Choix** : (a), sur une partition de ≥ 250 Go prise sur le SSD unique. Portage Windows natif après la v1 (phase 5).
- **Raison** : outillage complet (nsys/ncu, perf, hugepages, mlock) et pas de surcoût du pilote WDDM.
  - WSL2 ajoute une couche, avec un mmap lent depuis NTFS et un ncu restreint.
  - Une clé USB est 10 à 50 fois plus lente que le NVMe et s'use vite, ce qui fausserait les benchs (mmap du modèle, PLE lu à la demande).
  - Une partition sur le même NVMe a les mêmes performances qu'un disque dédié.

## D-006 — Rythme
- **Choix** : ~8-10 h par semaine, un jalon visible toutes les ~2 semaines.

## D-007 — Un seul fichier de poids : Q4_K_M de ggml-org
- **Options** : Q4_K_M de ggml-org (surtout Q4_K/Q6_K, PLE en IQ4_NL, MTP séparé) ou UD-Q4_K_XL d'Unsloth (types mélangés).
- **Choix** : Q4_K_M de ggml-org (+ sidecar MTP). Contenu exact à vérifier en phase 0.
- **Raison** : chaque type de quantification supplémentaire est un kernel de plus à écrire et à valider.

## D-008 — Pas de référence Q8_0
- **Choix** : la qualité se vérifie contre llama.cpp sur **le même fichier Q4_K_M** (top-1 ≥ 99,5 %, KLD < 1e-4).
- **Raison** : l'objectif est de prouver que l'optimisation ne dégrade rien. Une référence Q8_0 ne sert qu'à comparer des quantifications entre elles, ce qui est hors périmètre puisque D-007 fige le format. On économise ~51 Go et un long téléchargement. On la reprendra seulement si on change un jour de quantification.

## D-009 — Usage et contexte
- **Choix** : agent de code exécutant, depuis Claude Code, des tickets cadrés par Opus. Optimisé pour **64K**, supporté jusqu'à 128K. Texte seul.
- **Raison** : avec des tickets bien cadrés, 64K suffit en général. Le socle fixe de Claude Code fait ~15-25K tokens (non vérifié). Le KV coûte ~20 Ko par token en fp16 (calcul maison), donc chaque Go de contexte retire de la VRAM aux experts.

## D-010 — Niveau de thinking
- **Choix** : le moteur supporte tous les niveaux. Le niveau par défaut sera choisi par la mesure (qualité et temps total par ticket).
- **Raison** : pour un ticket bien spécifié, low/off peut suffire et génère beaucoup moins de tokens.

## D-011 — Baseline et critère de réussite
- **Choix** : baseline = llama.cpp réglé sur un commit figé, re-benché à chaque jalon. Ollama apparaît à titre indicatif seulement. Réussite = ≥ +10 % en décodage face au llama.cpp de la même date, à qualité égale.
- **Pas de critère d'abandon** : le projet continue même sans gain garanti (apprentissage + vitrine). Le gain futur de llama.cpp est de toute façon imprévisible.

## D-012 — Métriques
- **Choix** : la métrique phare est le décodage tok/s, en batch 1, à 32K. Métriques secondaires : prefill tok/s et TTFT avec cache de préfixes, mesurés en rejouant une vraie trace Claude Code ; VRAM ; KLD.

## D-013 — API du serveur — ⏸️ EN SUSPENS
- **Contexte** : Claude Code envoie ses requêtes au format Anthropic Messages (`/v1/messages`, redirigeable via `ANTHROPIC_BASE_URL`). Le serveur doit aussi traduire les appels d'outils entre le format de Qwen4 et celui de Claude Code.
- **Choix provisoire** : API Anthropic d'abord, OpenAI en option. Tests d'appels d'outils dans les critères de sortie de la phase 4.
- **À réexaminer en phase 4** : l'état de l'art à ce moment-là (proxy existant, support natif dans llama.cpp, format exact des appels d'outils de Qwen4). C'est de la plomberie, sans impact sur les phases 0 à 3.

## D-014 — Corpus de calibration et d'évaluation
- **Choix** : du code uniquement. Python 35 %, Rust 35 %, C++ 12,5 %, C# 12,5 %, C 5 %. Sources : les projets de l'utilisateur, de l'open source sous licence permissive, des sessions Claude Code générées sur des tickets types. Partage en calibration (~70 %) et évaluation (~30 %), avec des sessions disjointes.
- **Raison** : le placement des experts dépend des experts réellement activés. Séparer les deux parties évite de sur-ajuster le placement au benchmark. Le corpus n'affecte que la vitesse, jamais les capacités du modèle.

## D-015 — Tokenizer réutilisé en v1
- **Choix** : HF `tokenizers` côté Python, une bibliothèque côté C++.
- **Raison** : le tokenizer n'est pas sur le chemin critique des performances, et reproduire exactement le BPE et la regex de Qwen est fastidieux pour une valeur pédagogique moyenne. On pourra l'écrire plus tard.

## D-016 — Construction en tranches verticales
- **Choix** : couche 0 complète, puis premier bloc QSA, puis PLE, puis 40 couches + LM head (premier token correct). Le MTP vient en phase 4. Même ordre pour la référence Python et pour le C++.
- **Raison** : on valide tôt contre llama.cpp, les bugs restent localisés, et chaque étape donne un jalon visible.

## D-017 — PLE et placement mémoire
- **Choix** : le PLE est en mmap, avec une lecture anticipée asynchrone pendant les couches 0-1. Les experts CPU sont verrouillés en RAM (`mlock`).
- **Raison** : le budget RAM est serré (experts CPU + ~11 Go de PLE + OS, pour 32 Go), mais on ne lit que 16 lignes de PLE par token. À valider en phase 1 en mesurant les défauts de page.
- **Amendement (2026-12-11), à confirmer en phase 1** : remplacer le mmap du PLE par des **lectures explicites asynchrones** (`pread`/`io_uring` sous Linux, lectures « overlapped » sous Windows) vers un petit buffer « pinned », lancées dès que le token est choisi.
  - Volume estimé : ~18 Ko par token (16 lignes), négligeable pour un NVMe.
  - Le page cache ne gonfle plus jusqu'à ~11 Go, ce qui laisse de la marge aux experts CPU et à l'OS, et la latence est prévisible (pas de défauts de page).
  - **Aucune écriture sur le SSD** : le PLE est en lecture seule. Le seul risque d'écriture continue est le swap : experts en `mlock`, swap désactivé ou `vm.swappiness` bas pendant les benchs, écritures surveillées avec `smartctl -A`.
  - Mesures de décision (M1.1) : latence d'une lecture aléatoire 4K sur le NVMe, défauts de page en mmap.

## D-018 — Repo GitHub
- **Choix** : `a3b-engine`, public dès la phase 0, licence MIT, README avec un tableau de benchs honnête. Qwen n'est cité que comme le modèle supporté, sans laisser croire à un projet officiel. Les poids ne vont jamais dans le repo.

## D-019 — Suivi du projet sur GitHub (milestones + issues)
- **Contexte** : découper les phases en jalons de ~2 semaines et en tickets, avec un suivi visible sur le repo public.
- **Choix** :
  - Un **milestone** GitHub par jalon (M0.1 … M5), avec un critère de sortie ; une **issue** par ticket, avec une liste « Fait quand ».
  - Labels : `phase-N` et le type (`recherche`, `outillage`, `kernel`, `bench`, `cours`, `doc`). Pas de label « qui écrit ».
  - Les critères sont **vérifiables** : une commande qui passe, un chiffre et un seuil, ou, pour la recherche, une réponse sourcée (`fichier:ligne`) ou « non vérifié » avec la raison.
  - Le **détail se fait au fil de l'eau** : seul le milestone en cours est découpé en tickets précis. Ceux d'après ont un critère connu ou « à préciser », détaillé en fin de jalon précédent.
  - Les critères **peuvent être modifiés**, plus ou moins exigeants, mais **explicitement** : un commentaire dans l'issue ou le milestone dit ce qui change et pourquoi. On ne baisse jamais la barre en silence pour fermer un ticket.
- **Raison** : savoir sans ambiguïté quand un ticket est fini, sans figer trop tôt des tickets qui dépendent de mesures pas encore faites.

## D-020 — Tour headless pour le développement et les benchs
- **Contexte** : le 5600X n'a pas d'iGPU, donc la 5060 Ti affiche aussi le bureau, ce qui lui coûte de la VRAM. Or chaque Go de VRAM représente ~500 experts de plus hors de la RAM (estimation : ~1,9 Mo par expert en Q4_K_M).
- **Choix** : Ubuntu démarre sans session graphique (`multi-user.target`) pour les benchs et les profils, et on développe depuis le portable en SSH. La baseline llama.cpp est mesurée dans les mêmes conditions.
- **Raison** : un gain de VRAM gratuit et sans effet sur la qualité. À chiffrer en M0.2 (VRAM libre avec et sans session graphique).

## D-021 — Pas de quantification par expert en v1
- **Contexte** : idée examinée le 2026-12-11 : garder les experts « chauds » en Q4 et descendre les « froids » en 2-3 bits pour tout faire tenir en VRAM et supprimer l'offload.
- **Options** : (a) quantification mixte par expert, sans offload ; (b) Q4_K_M partout, offload recouvert par le moteur maison.
- **Choix** : (b) en v1. (a) est réévaluée après M1.2.
- **Raison** :
  - Le calcul (estimation) : experts ≈ 19,5 Go, cible ≈ 11,5 Go. Il ne resterait que 13 à 30 % des experts en Q4, tout le reste en 2-2,6 bits. C'est une perte nette, contraire à la Règle 2.
  - La littérature (MoPEQ, Colla-Q) indique que la fréquence d'activation est un mauvais critère seul : les experts rares sont souvent les plus fragiles.
  - Le gain du moteur maison (surcoût fixe réduit, CPU caché derrière le GPU) est estimé comparable au gain d'une suppression de l'offload, sans perte. Les deux leviers se cumulent.
  - (a) demanderait les poids BF16 (~70 Go), un quantificateur maison, de nouveaux kernels et la réouverture de D-007 et D-008.
- **Réévaluation** : avec la courbe de couverture des experts mesurée en M1.2, et le surcoût fixe de llama.cpp mesuré en M1.1.

## D-022 — Point de décision sur les priorités après M0.3 / M1.1
- **Contexte** (2026-12-11) :
  - L'en-tête du GGUF donne ≈ 3,27 Go lus par token, soit un plafond tout-VRAM de ~88 tok/s à 288 Go/s (**corrigé par D-024** : ~137 tok/s à 448 Go/s).
  - Une partie de nos leviers existe déjà ailleurs. Dans llama.cpp b13186 : `--moe-cache-mib`, un cache GPU dynamique d'experts ; le spéculatif MTP, DFlash et n-gram. Dans Atomic Engine (MIT) : un profil d'experts, un cache d'experts, des experts calculés par le CPU, un PLE lu en parallèle (cf. `docs/concurrents.md`).
  - 83 % des octets lus par token sont des poids denses, qu'un spéculatif à k tokens ne lit qu'une fois : sur ce modèle, le spéculatif exact est la seule voie sans perte au-delà du plafond.
- **Choix** : à la fin de M1.1, on calcule la **marge** = 1 − (meilleur moteur existant mesuré sur la tour, à qualité égale) / (plafond de bande passante mesuré), à partir de trois mesures :
  - le plafond de bande passante réel de la tour ;
  - le meilleur moteur existant sur la tour, à qualité égale, sans spéculatif (llama.cpp réglé, Atomic Engine s'il charge le Q4_K_M) ;
  - la part du surcoût fixe par token (lancements de kernels, temps morts) mesurée par nsys ;
  - **un point de comparaison avec perte, tout en VRAM** (ajouté le 2026-12-11) : `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB` (EXL3, 2,5 bpw, 12,03 Gio de poids en VRAM, Engram en RAM) sous ExLlamaV3, sur la tour. Qualité annoncée contre BF16 : KLD 0,0417, top-1 93,85 % (non vérifié). Il ne compte pas dans la marge, car la qualité n'est pas égale. Il sert à savoir **combien de tok/s on abandonne en restant sans perte**, et à décider s'il faut, en v2, rouvrir la Règle 2 (D-007, D-008, D-021) au profit d'une quantification plus forte tout en VRAM.
  - Si la marge est **< ~15 %**, les priorités de la phase 3 se recentrent sur le **surcoût fixe** (CUDA graph, megakernel) et le **spéculatif exact** (avancé avant les leviers 1, 3 et 6).
  - Sinon, l'ordre actuel est conservé.
  - Le critère de réussite (D-011) est réexaminé au même moment : « +10 % face à llama.cpp » ou « face au meilleur moteur existant ».
- **Raison** : décider sur des mesures et non sur des chiffres annoncés. Ce n'est pas un critère d'abandon (D-011) : c'est un choix de priorités.

## D-023 — v1 en Q4_K_M, puis un module EXL3 en v2
- **Contexte** (2026-12-11) : `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB` (EXL3, 2,5 bpw) tient entièrement en VRAM sur 16 Go et lit ≈ 2,37 Go par token, contre 3,27 Go pour le Q4_K_M (mesuré dans les fichiers). Débit estimé avec notre moteur : ~85-100 tok/s sans spéculatif, contre ~60-75 en Q4_K_M avec offload (estimations à confirmer en M0.3 ; **calculées pour 288 Go/s, à refaire**, cf. D-024). Qualité annoncée face au BF16 : top-1 93,85 %, contre ~96-97 % estimés pour le Q4_K_M. L'utilisateur accepte cette perte pour le gain de débit.
- **Options** : (a) rester en Q4_K_M ; (b) passer à l'EXL3 dès la v1 ; (c) v1 en Q4_K_M, puis l'EXL3 comme module en v2.
- **Choix** : (c).
- **Raison** :
  - Presque tout le moteur est indépendant du format des poids : hyper-connections, DeltaNet, QSA, routage MoE, CUDA graph, spéculatif. Seuls changent le chargeur et les kernels de lecture des poids.
  - Q4_K et Q8_0 sont plus simples pour les premiers kernels, et llama.cpp donne une référence exacte.
  - L'EXL3 (quantification en treillis) est plus complexe : on l'attaque avec un moteur déjà juste.
- **Conséquences** :
  - **Dès la phase 2**, la lecture des poids est isolée derrière une interface « format de poids ».
  - Milestone **M6 — v2 : module EXL3** : référence qualité = ExLlamaV3 sur le même fichier ; baseline = ExLlamaV3. Règle 2, D-007, D-008 et D-021 sont à adapter pour ce mode au début de M6.
  - À vérifier au début de M6 : le support de Blackwell grand public (sm_120) et de Qwen4 par ExLlamaV3, et le détail du format EXL3 (code ExLlamaV3, MIT).
  - Le point de comparaison de M0.3 (D-022) donne déjà la vitesse réelle de l'EXL3 sur la tour.

## D-024 — Correction de la machine cible : RTX 5060 Ti 16 Go (et non 4060 Ti)
- **Contexte** (2026-12-13) : l'utilisateur signale une erreur dans le cadrage : la tour contient une **PNY RTX 5060 Ti 16 Go**, pas une RTX 4060 Ti. Tous les calculs de bande passante et la cible CUDA reposaient sur la mauvaise carte.
- **Ce qui change** (specs constructeur, connues de Claude et non encore mesurées : à confirmer par `nvidia-smi` en M0.2) :
  - Architecture **Blackwell grand public, sm_120** (au lieu d'Ada, sm_89).
  - Mémoire **GDDR7, 128 bits, ~448 Go/s** (au lieu de ~288 Go/s), soit +55 %. VRAM 16 Go et L2 32 Mo inchangés.
  - Carte en PCIe 5.0 x8, mais le 5600X est en PCIe 4.0 : la liaison reste en **4.0 x8 (~13 Go/s réels)**. Rien ne change côté PCIe (levier 6).
- **Conséquences** :
  - **Plafond tout-VRAM** : 3,27 Go/token ÷ 448 Go/s ≈ **~137 tok/s** (calcul) au lieu de ~88. Les estimations de D-022 et D-023 calculées à 288 Go/s sont à refaire avec la bande passante mesurée en M0.2.
  - **Poids relatif du CPU** : la partie GPU accélère, pas la partie CPU (experts en RAM, DDR4 ~57 Go/s théoriques). Les experts calculés par le CPU pèsent donc une plus grande part du temps par token ; le placement expert par expert (levier 1) et le recouvrement CPU/GPU (levier 3) gagnent en importance.
  - **Toolchain** : CUDA ≥ 12.8 (minimum pour sm_120), driver NVIDIA ≥ 570 en modules noyau **« open »** (seuls supportés sur Blackwell), nsys/ncu de CUDA ≥ 12.8. `docs/setup-dual-boot.md` mis à jour.
  - **Cible de compilation** : `CMAKE_CUDA_ARCHITECTURES = 89-real;120a-real`. Le 120a-real reprend le choix de llama.cpp (vérifié dans `third_party/llama.cpp/ggml/src/ggml-cuda/CMakeLists.txt`, commit d3178706c : « 120 == Blackwell, needs CUDA v12.8, FP4 tensor cores », et 120a-real « should work with basically any CMake version »). Le 89-real permet de lancer les tests de correction sur le portable ; les perfs ne comptent que sur la tour.
  - **llama.cpp** : dans le commit figé, les chemins spécifiques à Blackwell (`BLACKWELL_MMA_AVAILABLE`, `ggml/src/ggml-cuda/common.cuh`) ne servent qu'aux formats FP4 (NVFP4/MXFP4) ; le Q4_K et le Q8_0 de notre fichier passent par les chemins communs. À confirmer au profil (M1.1).
  - **Tensor cores FP4** : disponibles sur sm_120, mais les utiliser changerait la quantification (Règle 2, D-007). Hors périmètre v1 ; piste éventuelle pour la v2.
  - **Concurrents** : Basalt (Blackwell uniquement, NVFP4, donc avec perte) tourne désormais sur la tour ; le bench d'Atomic Engine sur 4060 Ti 8 Go n'est plus représentatif de notre carte. ExLlamaV3 : support sm_120 non vérifié (D-023, M6).
- **Raison** : corriger toutes les hypothèses avant le premier bench (M0.2) ; aucun chiffre mesuré n'était encore enregistré, donc rien n'est invalidé dans `bench/RESULTS.md`.

## D-025 — Prévoir une variante abliterated du même modèle
- **Contexte** (2026-12-14) : l'utilisateur veut pouvoir lancer plus tard une version **abliterated** de Qwen4-35B-A3B. L'abliteration modifie certains poids pour retirer la « direction de refus », mais garde l'architecture : mêmes tenseurs, mêmes formes. Exemple repéré : `gbuzhf/Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-GGUF`. Ses types de quantification et l'existence d'un fichier MTP associé sont **non vérifiés**.
- **Options** : (a) ne rien prévoir ; (b) supporter la variante dès la v1 ; (c) une contrainte de conception dès la phase 2, avec le support effectif après la v1.
- **Choix** : (c).
- **Raison** :
  - Le moteur reste spécialisé pour une seule architecture (40 couches, 3 DeltaNet + 1 QSA, 256 experts, PLE à la couche 1). Une variante de même architecture ne demande qu'un autre fichier de poids, pas d'autre code de modèle.
  - Faire ce choix avant d'écrire le chargeur ne coûte presque rien ; le rattraper plus tard demanderait de retirer des constantes codées en dur.
  - Le v1 reste sur le Q4_K_M de ggml-org (Règle 2) : les benchs et la comparaison à llama.cpp ne changent pas.
- **Conséquences** :
  - **Chargeur** : il lit les hyperparamètres dans le GGUF et les **vérifie** contre ceux que le moteur attend (arch `qwen4exp`, nombre de couches, d'experts, dimensions, couches PLE…). Un fichier incompatible est refusé avec un message clair. Les formes restent des constantes à la compilation (CUDA graph, kernels spécialisés).
  - **Types de quantification** : ceux de la variante passent par l'interface « format de poids » (D-023). Un type non supporté est signalé au chargement, jamais ignoré.
  - **Artefacts propres à chaque fichier de poids** : le fichier de placement, les stats de routage et le choix du fichier MTP sont rattachés au fichier de poids (nom + empreinte), pas globaux. Une variante demande de relancer la collecte des stats de routage sur le corpus de calibration.
  - **Qualité** : la Règle 2 s'applique telle quelle à la variante. La référence est llama.cpp **sur le même fichier abliterated**, avec les mêmes bornes (top-1 ≥ 99,5 %, KLD < 1e-4).
  - **MTP** : si la variante n'a pas sa propre tête MTP, la tête d'origine reste exacte grâce à la vérification ; seul le taux d'acceptation peut baisser, à mesurer.
  - **Milestone** : support effectif après la v1 (après M4). Le choix du fichier précis se fera à ce moment-là, avec l'accord explicite de l'utilisateur (Règle 2).
  - Les fine-tunes de même architecture (par exemple les variantes « distilled » entraînées sur des traces d'un autre modèle) seraient couverts par le même mécanisme, mais ne sont pas une cible. Un modèle distillé d'une autre architecture (plus petit, dense…) est hors périmètre.
