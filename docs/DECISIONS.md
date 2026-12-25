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
- **Modifié le 2026-12-25** : la partition passe de ≥ 250 Go à **120 Go**, car le besoin est estimé à ~90 Go (détail dans `docs/setup-dual-boot.md`) et l'utilisateur veut garder de la place sur son SSD. Un SSD externe reste possible ; le choix se fera selon la place libre sur la tour.

## D-006 — Rythme
- **Choix** : ~8-10 h par semaine, un jalon visible toutes les ~2 semaines.
- **Amendement (2026-12-24)** : après D-029, il reste 16 jalons avant la v1 (18 avant), plus un conditionnel. À un jalon toutes les ~2 semaines : ~32 semaines, dans la fourchette de D-002.

## D-007 — Un seul fichier de poids : Q4_K_M de ggml-org
- **Options** : Q4_K_M de ggml-org (surtout Q4_K/Q6_K, PLE en IQ4_NL, MTP séparé) ou UD-Q4_K_XL d'Unsloth (types mélangés).
- **Choix** : Q4_K_M de ggml-org (+ sidecar MTP). Contenu exact à vérifier en phase 0.
- **Raison** : chaque type de quantification supplémentaire est un kernel de plus à écrire et à valider.

## D-008 — Pas de référence Q8_0
- **Choix** : la qualité se vérifie contre llama.cpp sur **le même fichier Q4_K_M** (top-1 ≥ 99,5 %, KLD < 1e-4).
- **Raison** : l'objectif est de prouver que l'optimisation ne dégrade rien. Une référence Q8_0 ne sert qu'à comparer des quantifications entre elles, ce qui est hors périmètre puisque D-007 fige le format. On économise ~51 Go et un long téléchargement. On la reprendra seulement si on change un jour de quantification.
- **Révisé par D-026 (2026-12-24)** : la référence reste llama.cpp sur le même fichier, mais les seuils s'appliquent désormais à routage imposé.

## D-009 — Usage et contexte
- **Choix** : agent de code exécutant, depuis Claude Code, des tickets cadrés par Opus. Optimisé pour **64K**, supporté jusqu'à 128K. Texte seul.
- **Raison** : avec des tickets bien cadrés, 64K suffit en général. Le socle fixe de Claude Code fait ~15-25K tokens (non vérifié). Le KV coûte ~20 Ko par token en fp16 (calcul maison), donc chaque Go de contexte retire de la VRAM aux experts.

## D-010 — Niveau de thinking
- **Choix** : le moteur supporte tous les niveaux. Le niveau par défaut sera choisi par la mesure (qualité et temps total par ticket).
- **Raison** : pour un ticket bien spécifié, low/off peut suffire et génère beaucoup moins de tokens.

## D-011 — Baseline et critère de réussite
- **Choix** : baseline = llama.cpp réglé sur un commit figé, re-benché à chaque jalon. Ollama apparaît à titre indicatif seulement. Réussite = ≥ +10 % en décodage face au llama.cpp de la même date, à qualité égale.
- **Pas de critère d'abandon** : le projet continue même sans gain garanti (apprentissage + vitrine). Le gain futur de llama.cpp est de toute façon imprévisible.
- **Révisé par D-027 (2026-12-24)** : le critère unique devient trois paliers.

## D-012 — Métriques
- **Choix** : la métrique phare est le décodage tok/s, en batch 1, à 32K. Métriques secondaires : prefill tok/s et TTFT avec cache de préfixes, mesurés en rejouant une vraie trace Claude Code ; VRAM ; KLD.

## D-013 — API du serveur — ⏸️ EN SUSPENS
- **Contexte** : Claude Code envoie ses requêtes au format Anthropic Messages (`/v1/messages`, redirigeable via `ANTHROPIC_BASE_URL`). Le serveur doit aussi traduire les appels d'outils entre le format de Qwen4 et celui de Claude Code.
- **Choix provisoire** : API Anthropic d'abord, OpenAI en option. Tests d'appels d'outils dans les critères de sortie de la phase 4.
- **À réexaminer en phase 4** : l'état de l'art à ce moment-là (proxy existant, support natif dans llama.cpp, format exact des appels d'outils de Qwen4). C'est de la plomberie, sans impact sur les phases 0 à 3.
- **Amendé par D-031 (2026-12-24)** : test dès la phase 0 avec llama.cpp, et critères de réexamen écrits.

## D-014 — Corpus de calibration et d'évaluation
- **Choix** : du code uniquement. Python 35 %, Rust 35 %, C++ 12,5 %, C# 12,5 %, C 5 %. Sources : les projets de l'utilisateur, de l'open source sous licence permissive, des sessions Claude Code générées sur des tickets types. Partage en calibration (~70 %) et évaluation (~30 %), avec des sessions disjointes.
- **Raison** : le placement des experts dépend des experts réellement activés. Séparer les deux parties évite de sur-ajuster le placement au benchmark. Le corpus n'affecte que la vitesse, jamais les capacités du modèle.

## D-015 — Tokenizer réutilisé en v1
- **Choix** : HF `tokenizers` côté Python, une bibliothèque côté C++.
- **Raison** : le tokenizer n'est pas sur le chemin critique des performances, et reproduire exactement le BPE et la regex de Qwen est fastidieux pour une valeur pédagogique moyenne. On pourra l'écrire plus tard.

## D-016 — Construction en tranches verticales
- **Choix** : couche 0 complète, puis premier bloc QSA, puis PLE, puis 40 couches + LM head (premier token correct). Le MTP vient en phase 4. Même ordre pour la référence Python et pour le C++.
- **Raison** : on valide tôt contre llama.cpp, les bugs restent localisés, et chaque étape donne un jalon visible.
- **Amendé par D-029 (2026-12-24)** : le MTP passe de la phase 4 à la phase 3 (M3.2).

## D-017 — PLE et placement mémoire
- **Choix** : le PLE est en mmap, avec une lecture anticipée asynchrone pendant les couches 0-1. Les experts CPU sont verrouillés en RAM (`mlock`).
- **Raison** : le budget RAM est serré (experts CPU + ~11 Go de PLE + OS, pour 32 Go), mais on ne lit que 16 lignes de PLE par token. À valider en phase 1 en mesurant les défauts de page.
- **Amendement (2026-12-11), à confirmer en phase 1** : remplacer le mmap du PLE par des **lectures explicites asynchrones** (`pread`/`io_uring` sous Linux, lectures « overlapped » sous Windows) vers un petit buffer « pinned », lancées dès que le token est choisi.
  - Volume estimé : ~18 Ko par token (16 lignes), négligeable pour un NVMe.
  - Le page cache ne gonfle plus jusqu'à ~11 Go, ce qui laisse de la marge aux experts CPU et à l'OS, et la latence est prévisible (pas de défauts de page).
  - **Aucune écriture sur le SSD** : le PLE est en lecture seule. Le seul risque d'écriture continue est le swap : experts en `mlock`, swap désactivé ou `vm.swappiness` bas pendant les benchs, écritures surveillées avec `smartctl -A`.
  - Mesures de décision (M1.1) : latence d'une lecture aléatoire 4K sur le NVMe, défauts de page en mmap.
- **Amendement (2026-12-24)** : critère de bascule chiffré, et volume corrigé.
  - Volume : 16 lignes × 72 octets ≈ **1,2 Ko par token** (mesuré dans l'en-tête du GGUF), et non ~18 Ko.
  - On garde le mmap, sauf si les lectures explicites font gagner **≥ 2 %** en décodage à 32K, si la lecture n'est pas prête à la couche d'indice 1 pour **> 1 %** des tokens, ou si des défauts de page majeurs touchent les experts.
  - Le RSS seul n'est pas un bon critère : les pages d'un mmap en lecture seule sont récupérables par le noyau.
  - Si on bascule : `pread` dans un thread d'abord (portable vers Windows), `io_uring` seulement si `pread` ne suffit pas.
  - Micro-bench en M1.1, choix confirmé dans le moteur en M2.3.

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
- **Amendement (2026-12-24)** : ce point de décision est maintenu, avec deux changements.
  - L'ordre par défaut des leviers est maintenant celui de D-029. D-022 peut encore le modifier.
  - Le critère de réussite est fixé par D-027. Il n'est plus rouvert ici.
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
- **Amendement (2026-12-24)** : le format de la v2 est **rouvert**, à trancher au début de M6 entre deux candidats. L'interface « format de poids » de la phase 2 convient aux deux.
  - **EXL3** : moins d'octets lus, tout en VRAM. Le support de Qwen4 par ExLlamaV3 est confirmé (v1.7.0, 2026-12-04). Annoncé à ~146 tok/s en 2,65 bpw avec MTP sur une RTX 4060 Ti 16 Go (`paul-loerch/Qwen4-35B-A3B-EXL3-16GB`, non reproduit).
  - **NVFP4** : format natif des tensor cores FP4 de sm_120, utilisé par Basalt. Annoncé à 116-128 tok/s en prose et 275-296 en code sur une RTX 5060 Ti 16 Go (`StephenLovino/qwen4-local-setup`, Basalt 0.7.3, non reproduit).
  - M0.3 mesure les deux sur la tour (D-028).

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

## D-026 — Règle 2 révisée : seuils stricts à routage imposé
- **Contexte** (2026-12-24) : la Règle 2 exigeait top-1 ≥ 99,5 % et KLD < 1e-4 face à llama.cpp. Or ce modèle a un plancher de bruit très élevé : de minuscules écarts d'arrondi changent les experts choisis (top-8 sur 256), et l'écart s'amplifie de couche en couche. Mesures publiées, non reproduites chez nous :

  | Comparaison | KLD moyenne | Top-1 | Source |
  |---|---|---|---|
  | llama.cpp CPU, build b13004 contre b13209 (UD-Q6_K_XL) | 0,0316 | 92,0 % | issue llama.cpp #34491 |
  | llama.cpp CPU contre Vulkan, même build (Q4_K_M ggml-org) | 0,046 | 93,1 % | même issue |
  | llama.cpp CUDA, même build, seule la fusion des kernels change (Q8) | 0,0147 | 98,1 % | PR llama.cpp #34973 |
  | ExLlamaV3, passe de 8 tokens contre 1 | 0,0071 | 97,1 % | issue ExLlamaV3 #724 |
  | Idem, **en imposant les mêmes experts** | **0,00002** | **100 %** (384 positions) | même issue |

  Un moteur parfaitement juste échouerait donc à la règle telle qu'elle était écrite.
- **Options** : (a) garder la règle ; (b) relever les seuils (par exemple KLD < 0,05) ; (c) garder les seuils stricts, mais à routage imposé, et contrôler le routage libre contre un plancher de bruit mesuré.
- **Choix** : (c), en trois niveaux.
  1. **Par kernel** : même entrée que la référence, sortie dans une tolérance écrite dans le test.
  2. **Modèle, routage imposé** : on rejoue les experts choisis par llama.cpp, et la sélection de l'indexer QSA au-delà de 2 048 tokens de contexte (en dessous, il garde tout). Seuils inchangés : **top-1 ≥ 99,5 %, KLD < 1e-4**.
  3. **Modèle, routage libre** : KLD ≤ **1,2 ×** le plancher de bruit de llama.cpp contre lui-même (CPU contre CUDA, même build, même fichier, corpus d'évaluation), et perplexité à **± 1 %**.
- **Raison** : (b) laisserait passer de vrais bugs. (c) sépare les bugs du bruit, et garde des seuils exigeants là où ils ont un sens.
- **Conséquences** :
  - **M0.3** mesure le plancher de bruit avant toute autre chose (cf. `docs/baseline-llamacpp.md`, § 5).
  - Le moteur et la référence Python ont une option de débogage « routage imposé ».
  - Les sélections se lisent dans llama.cpp b13186 : tenseurs `ffn_moe_topk` (`src/llama-graph.cpp:2525`) et `indexer_top_k` (`src/models/qwen4exp.cpp:962`). Les logits et les sélections viennent de la **même exécution** : un callback d'évaluation désactive la recherche dans le graphe (`src/llama-moe-cache.cpp:1719`), donc change les kernels.
  - Les seuils de `tools/logits_compare.py` restent valables pour le niveau 2. Le niveau 3 est à ajouter.
  - **Hypothèse à vérifier** : l'expérience #724 compare un moteur à lui-même. Entre deux moteurs, 1e-4 n'est pas encore prouvé atteignable. Premier contrôle en M1.5c ; si ça ne tient pas, le seuil est revu explicitement (D-019), jamais en silence.

## D-027 — Critère de réussite en trois paliers (révise D-011)
- **Contexte** (2026-12-24) : « +10 % face à llama.cpp » mélangeait trois questions : le moteur est-il juste, est-il plus rapide à travail égal, et l'est-il en usage réel (avec spéculatif) ? Une revue externe proposait aussi « ≥ 0,7 × ExLlamaV3 ».
- **Choix** :
  1. **Juste** (fin de M2.4) : Règle 2 révisée (D-026).
  2. **Plus rapide à travail égal** (fin de phase 3) : ≥ **+10 %** en décodage à 32K face à llama.cpp réglé de la même date, sur le même fichier, sans spéculatif des deux côtés.
  3. **Plus rapide en usage réel** (fin de phase 3) : **≥ llama.cpp + MTP** réglé de la même date, sur le corpus d'évaluation, spéculatif exact des deux côtés.
- **À titre indicatif, sans critère** : le rapport avec Basalt et ExLlamaV3, publié dans `bench/RESULTS.md` avec leur quantification.
- **Écarté** : « ≥ 0,7 × ExLlamaV3 ». Les poids sont différents (2,5-2,65 bpw), donc la qualité aussi : ce ne serait pas une comparaison à travail égal.
- **Positionnement** : le record absolu de vitesse n'est pas l'objectif, des moteurs avec perte le détiennent déjà sur cette carte. Le but est un moteur **exact sur le Q4_K_M d'origine**, mesuré et expliqué. Toujours pas de critère d'abandon.

## D-028 — Baseline recalée : commit, cache d'experts et bornes hautes
- **Contexte** (2026-12-24) : la configuration prévue pour M0.3 sous-estimait llama.cpp, pour trois raisons.
  - **Cache trop petit** : la grille s'arrêtait à 3 Gio. Sur une RTX 5060 Ti 16 Go, avec MTP et KV en q8_0, `arczhi/5060ti-qwen4` annonce 49 tok/s sans cache, 67 avec 24 couches sur CPU + 2 Gio de cache, et **127 avec 10 Gio** (prompt de ~1 500 tokens, Ryzen 9 9950X, non reproduit).
  - **Mauvais mode de chargement** : dans b13186, la recherche et le remplissage du cache dans le graphe exigent que les experts soient dans le buffer hôte de CUDA (`src/llama-moe-cache.cpp:1592`). D'après le code, `mmap+mlock` ne remplit pas cette condition : il faut `--load-mode none`. De plus, en mmap, llama.cpp n'épingle que RAM/2 − 4 Gio, soit ~12 Gio sur 32, pour ~17 Gio d'experts. À confirmer dans les logs en M0.3.
  - **Commit dépassé** : ~500 builds depuis b13186, dont plusieurs changements sur le cache d'experts (liste dans `docs/baseline-llamacpp.md`, § 4). Notre levier 3 (CPU et GPU en parallèle dans une couche MoE) y est fusionné depuis le 2026-12-16 (PR #34267).
- **Choix** :
  - Mettre à jour le commit figé **en M0.2**, juste avant le build, puis ne plus y toucher jusqu'à la fin de M1.1.
  - Deux baselines officielles, sans spéculatif et avec MTP (paliers 2 et 3 de D-027).
  - Deux bornes hautes avec perte, à titre indicatif : **Basalt** (NVFP4) et **ExLlamaV3** (EXL3, D-022).
- **Raison** : battre une baseline mal réglée ne prouverait rien.

## D-029 — Nouvel ordre des leviers en phase 3
- **Contexte** (2026-12-24) :
  - `sjjeong94/qwen4-cutile` (MIT, créé le 2026-12-21) est un moteur dédié à ce seul modèle, sur la même carte, le même PCIe 4.0 x8 et 32 Go de RAM. Poids : denses en int8, experts en int4. Chiffres annoncés, non reproduits : **73 tok/s sans MTP, 115 avec**. Un cache LRU tient ~69 % des experts en VRAM ; les défauts sont lus par le GPU directement en RAM épinglée, **sans synchronisation par couche**.
  - Dans ses simulations, un remplacement tenant compte de la fréquence fait à peine mieux que le LRU. Un placement statique par popularité (notre levier 1) a donc peu de chances de battre un cache.
  - Notre analyse « le PCIe est perdant » supposait 15 à 40 % des activations servies depuis la RAM. Un grand cache réduit fortement cette part.
- **Choix** : ordre par défaut, que D-022 peut encore modifier. Les numéros de leviers et de jalons cités dans les décisions antérieures suivent l'ancienne liste.

  | Jalon | Contenu | Avant |
  |---|---|---|
  | **M3.1** | Cache d'experts en VRAM (leviers 1 et 6 fusionnés) | M3.1 et M3.4 |
  | **M3.2** | Spéculatif exact : MTP, puis n-gram | M4.1 |
  | **M3.3** | Fusion de kernels et CUDA graph | M3.2 |
  | **M3.4** | *(Conditionnel)* Experts calculés par le CPU, en recouvrement | M3.3 |
  | **M4** | Cache de préfixes et serveur | M4.2 |

- **Condition de M3.4**, à vérifier à la fin de M3.1 : le coût des défauts (défauts par token × 1,77 Mo ÷ débit PCIe mesuré) dépasse **10 %** du temps par token, **et** le micro-bench de M1.1 montre que le CPU est plus rapide, synchronisation comprise. Ordre de grandeur (calcul) : à 100 tok/s et ~12,6 Go/s, 10 % correspondent à ~7 défauts par token, sur 320 activations.
- **M1.2** ajoute un **simulateur de cache** en Python, rejoué sur les traces de routage : politiques statique, LRU et ClassLRU (celle de llama.cpp) ; tailles de 4 à 11 Gio ; passes de 1 et de 3 tokens. Sortie : défauts par token, donc un gain chiffré **avant** d'écrire le moindre kernel.
- **Raison** : on commence par ce qui rapporte le plus d'après les mesures publiées, et on n'écrit une famille de kernels AVX2 que si une mesure la justifie.
- **Contre-exemple connu** : la PR llama.cpp #34318 rapporte qu'avec un petit cache (RTX PRO 6000 + Ryzen 9700X), confier 75 % des défauts au CPU réduit d'un tiers le temps de décodage. M3.4 est donc conditionnel, pas supprimé.
- **Apprentissage** : lire le code de qwen4-cutile **après** avoir écrit sa propre version de chaque partie.

## D-030 — Deux contraintes de conception pour la phase 2
- **Contexte** (2026-12-24) : M3.2 exige qu'en greedy, la sortie avec MTP soit identique token pour token. Sur ce modèle, ce n'est pas automatique : une passe de k tokens et k passes de 1 token arrondissent différemment, ce qui peut changer les experts choisis. ExLlamaV3 échoue à son propre test sur ce point dans une configuration ROCm (issue #752). Basalt annonce une sortie identique au bit près, donc c'est faisable si c'est prévu dès le départ.
- **Choix** :
  1. **Invariance à la largeur** : pour une position donnée, chaque kernel de décodage donne le même résultat **au bit près**, que la passe traite 1 ou k tokens. L'ordre des sommes ne dépend donc pas de k. Chaque kernel a un test qui compare les bits pour k = 1 à 4.
  2. **Pas de synchronisation CPU/GPU par couche** : la table « expert → emplacement en VRAM » vit sur le GPU, et les adresses sont fixes d'une passe à l'autre. C'est aussi la condition pour capturer un CUDA graph en M3.3.
- **Raison** : ajoutées après coup, ces deux propriétés demanderaient de réécrire les kernels.
- **Coût accepté** : une éventuelle perte de vitesse sur certains kernels, à mesurer. Le prefill n'est pas soumis à la contrainte 1.
- **Conséquence mémoire** : les experts en RAM doivent être épinglés (jusqu'à ~17 Gio sur 32). Le PLE ne peut donc pas résider en RAM (D-017).

## D-031 — API : test dès la phase 0 et critères de réexamen (amende D-013)
- **Contexte** (2026-12-24) : le llama.cpp figé (b13186) sert déjà l'API Anthropic : `/v1/messages` et `/v1/messages/count_tokens` (`tools/server/server.cpp:213` et `:231`). Basalt et Atomic Engine l'annoncent aussi. Le risque principal de D-013, la traduction des appels d'outils, est donc testable sans écrire de code.
- **Choix** :
  - **En M0.2** : faire exécuter un ticket type par Claude Code branché sur `llama-server`. Cette session fournit aussi la trace réelle attendue par l'issue #8.
  - Le serveur du moteur reste prévu en API Anthropic d'abord, OpenAI en option.
- **Critères de réexamen en M4** (seuils proposés) :
  - plus de **2 échecs d'appels d'outils sur 20** tickets types : on corrige le format avant d'optimiser quoi que ce soit ;
  - traduction de plus de **~300 lignes** : on réutilise le code de llama.cpp (MIT, crédité) au lieu d'écrire le nôtre.
- **À vérifier avec Claude Code** : l'issue llama.cpp #34859 (ouverte au 2026-12-24) signale un champ `input` absent au début des appels d'outils en streaming.

## D-032 — Règle d'égalité du top-k de l'indexer QSA
- **Contexte** (2026-12-25, issue #3) : le score d'un bloc est une somme de ReLU, donc il vaut exactement 0 pour tout bloc mal noté par les 4 têtes. Si moins de 512 blocs ont un score positif, le top-k complète avec des blocs à 0, sans règle définie. Contrôle fait avec des poids aléatoires : le code Hugging Face choisit alors des blocs différents en prefill et token par token, et la sortie change.
- **Options** :
  - ne rien fixer, comme les implémentations de référence : le résultat dépendrait de la façon dont le GPU découpe le travail, ce que D-030 interdit ;
  - écarter les blocs à score 0 : règle simple, mais elle retire des tokens que le modèle lit normalement ;
  - départager par l'indice du bloc.
- **Choix** : à score égal, on garde le **plus petit indice de bloc**. Le top-k trie donc par (score décroissant, indice croissant).
- **Raison** : le résultat ne dépend que des scores, pas du nombre de tokens par passe ni de l'ordre des threads. Le nombre de blocs lus reste celui du modèle.
- **Conséquences** :
  - test du kernel top-k avec beaucoup de scores à 0, et comparaison des sélections pour k = 1 à 4 (D-030) ;
  - Règle 2, niveau 2 : aucun effet, car la sélection est reprise de llama.cpp ;
  - Règle 2, niveau 3 : un écart avec llama.cpp est possible sur ces égalités. Il compte dans la KLD comme n'importe quel autre écart.
- **À mesurer** : la fréquence du cas sur le vrai modèle (M1.2, avec la collecte des traces de routage).

## D-033 — Méthode de travail : commits directs, puis PR dès le premier code
- **Contexte** (2026-12-25) : jusqu'ici, on écrit surtout de la doc et des décisions. Faut-il passer par des pull requests ?
- **Choix** :
  - **Doc, décisions, petits outils** : commit direct sur `main`, un sujet par commit, avec le numéro du ticket.
  - **Code dans `reference/`, `kernels/` ou `engine/`** : une branche et une PR par ticket. La première arrive en M1.5a.
  - **Une PR est mergée quand** : les tests passent ; le chiffre de bench est noté dans `bench/RESULTS.md`, si elle touche aux performances ; le cours est écrit ; l'utilisateur sait expliquer le code. **C'est l'utilisateur qui merge.**
  - **Autorisation permanente** : Claude commite, pousse et ferme un ticket sans demander, quand tous les critères « Fait quand » sont remplis, puis il résume. Il demande toujours avant une décision d'architecture ou un changement de critère (D-019).
- **Raison** : une PR n'apporte rien à un texte déjà validé dans la discussion. Pour le code, elle donne un moment précis où vérifier « rien n'est mergé que l'utilisateur ne sache expliquer » et « un cours par feature ».

## D-034 — Seuil du niveau 2 de la Règle 2 — ⏸️ PROPOSITION, à trancher en M1.5c
- **Contexte** (2026-12-25, #20) : le niveau 2 demande KLD < 1e-4 et top-1 ≥ 99,5 % face à llama.cpp, à routage imposé (D-026). Mesures sur le Qwen4 miniature (#19, poids **aléatoires**, b13708) :

  | Comparaison | KLD moyenne | Top-1 |
  |---|---|---|
  | Nos formules contre llama.cpp, poids F32, routage imposé | **5e-12** | 100 % |
  | Nos formules contre llama.cpp, poids Q4_K_M, routage imposé | **3,7e-4** | 96,3 % |
  | llama.cpp contre lui-même, Q4_K_M, même processeur : 150 tokens d'un coup ou un par un (routage libre) | 1,5e-4 | 98,7 % |
  | Idem sur CUDA | 6,0e-4 | 97,3 % |

- **Cause** : llama.cpp arrondit aussi les entrées en 8 bits (tableau dans la fiche de référence). Un écart de 1e-7 suffit à faire basculer un arrondi, et ces bascules s'accumulent. Un moteur juste peut donc dépasser 1e-4 avec des poids quantifiés.
- **Proposition** : séparer ce que le seuil actuel mélange.
  - **2a, les formules** : modèle miniature en F32, routage imposé, KLD < 1e-8. Aucun arrondi ne peut cacher un bug.
  - **2b, le vrai fichier** : routage imposé, seuil fixé par rapport au bruit de llama.cpp mesuré sur ce même fichier, au lieu d'une valeur absolue.
- **Ce qui n'est pas établi** : le comportement du vrai modèle. Des poids aléatoires peuvent amplifier davantage, et ExLlamaV3 atteint 2e-5 contre lui-même à routage imposé sur le vrai modèle (D-026). **Le seuil actuel reste donc en vigueur** jusqu'aux mesures de M1.5c.
- **Pour D-030** : la dépendance au nombre de tokens par passe vient, dans llama.cpp, de kernels différents qui n'arrondissent pas de la même façon. Notre moteur doit utiliser **la même règle d'arrondi** quelle que soit la largeur de la passe.
