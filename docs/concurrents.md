# Moteurs concurrents pour Qwen4-35B-A3B (issue #12)

Recherche du 2026-12-11 : README et rapports de bench des dépôts (lus directement), recherches web. **Les chiffres de perf sont ceux annoncés par les projets, non reproduits.** « Non vérifié » = pas de source primaire lue.

**Révisé le 2026-12-24** : carte de la tour corrigée (D-024 : RTX 5060 Ti, sm_120, donc Basalt y est utilisable), support de Qwen4 par KTransformers, formats lus par Strata et Atomic Engine, drafter DFlash 2 pour Qwen4.

## Synthèse

| Moteur | Licence | Qwen4-35B-A3B | Tourne sur notre 5060 Ti (sm_120) ? | Charge le Q4_K_M ggml-org ? | D'où vient le gain annoncé |
|---|---|---|---|---|---|
| **Atomic Engine** (`AtomicBot-ai/atomic-engine`, fork de PolyStrata/Strata) | MIT | oui | oui (CUDA ; mesuré avec Qwen4 sur une RTX 5090 Laptop, donc Blackwell) | **à tester en M0.3** : la doc annonce « any supported Qwen4-35B-A3B GGUF », mais toutes ses mesures portent sur les quants AtomicChat (`AD-*`) | placement automatique des experts + cache d'experts GPU + experts CPU, profil d'experts, MTP, PLE lu en parallèle |
| **Strata** (`Niko1221/Strata`) | MIT | oui (« Strata packs » + GGUF) | oui (RTX 20 à 50 listées) | **non listé** : builds GGUF pris en charge = Unsloth `UD-*` et ISTA-DASLab `GSQ-RCO-*` | même famille qu'Atomic Engine ; MTP par défaut, drafter DFlash 2 en option pour Qwen4 |
| **Basalt** (`jesdga95/basalt`) | MIT | oui (v0.7.0) | **oui** : Blackwell uniquement (sm_120 / sm_121) | non : format `.basalt` en **NVFP4** | NVFP4 sur Blackwell + DFlash 2 + MTP ; experts en RAM si besoin |
| **KTransformers** (`kvcache-ai/ktransformers`) | Apache-2.0 | oui (v0.7.3, 2026-12-22) | **non** : il faut plus de 32 Go de RAM (voir Détails) | non : checkpoints BF16 ou FP8 | experts sur CPU, expert partagé sur GPU, CUDA graphs |
| **qwen4-cutile** (`sjjeong94/qwen4-cutile`), ajouté le 2026-12-24 | MIT | oui (uniquement ce modèle) | oui : développé sur la même carte | non : ses propres poids (denses int8, experts int4) | cache LRU d'experts sans synchronisation par couche + MTP (cf. D-029) |
| **Atomic Chat** (l'app) | Apache-2.0 | via ses moteurs | — | — | ce n'est pas un moteur : l'app pilote llama.cpp (amont), son fork `atomic-llama-cpp-turboquant` et Atomic Engine |

## Détails

### Atomic Engine : le plus pertinent pour nous
- Description du dépôt : moteur local pour gros MoE sur PC grand public, « jusqu'à 3× plus rapide que llama.cpp sur les cartes de 8 à 12 Go ». MIT, C++.
- **Bench publié** (`docs/bench-results/2026-12-05-qwen4-35b-7-nvidia/`, CSV brut avec hash des fichiers) sur 7 cartes louées, même fichier AD-IQ3_S (31 Go), 512 tokens, température 0, thinking off. Extrait **RTX 4060 Ti 8 Go** (ce n'est **pas** notre carte : D-024 ; aucune 5060 Ti dans ce CSV) : Atomic Engine **74,2** tok/s ; llama.cpp **28,1** ; llama.cpp + MTP 2 **31,3** ; Strata 41,1 (sur UD-IQ3_XXS).
- ⚠️ **Le ×3 est mesuré contre llama.cpp avec les flags par défaut** : `llama-server -m … -c 32768 -np 1 --jinja`, sans `--n-cpu-moe` ni `--moe-cache-mib` réglés. Ce n'est pas notre baseline (llama.cpp **réglé**). L'écart réel face à un llama.cpp réglé est inconnu.
- **Méthode** (`docs/QWEN4_POLY.md`) : placement automatique des experts selon la VRAM (garde tout sur GPU si possible), **cache d'experts** avec des slots GPU redimensionnables à chaud, **experts calculés par des workers CPU** pendant que le pool charge les poids manquants, **profil d'experts** (`--expert-profile`, comptes d'experts sauvegardés), option de lecture **parallèle des 16 lignes PLE** par les workers CPU, MTP embarqué (`--qwen4-mtp --window 2`), cache KV « BasinKV QSA ». Ils vérifient l'égalité des tokens avec un placement fixe (« matched all 96 output IDs »).
- **Intérêt** : c'est presque exactement notre plan (levier 1 avec profil, levier 3 CPU/GPU, levier 6 cache, PLE parallèle). Le code est MIT : **lecture prioritaire avant la phase 3**, et candidat n°1 de baseline secondaire, s'il charge notre Q4_K_M.

### Strata
- MIT, C++, « gros modèles sur tout matériel grand public » (Intel, AMD, NVIDIA, Apple). Qwen4-35B-A3B listé, avec ses propres packs sur Hugging Face.
- v0.2.23 : drafter **DFlash 2** (0,55 Go) à la place de DSpark ; le ×3 du signet de la veille (80 → 261 tok/s sur 5060 Ti 16 Go) portait sur **Inkling 2 Mini**, pas sur Qwen4.
- Sur 4060 Ti 8 Go (bench d'Atomic Engine) : 41,1 tok/s, avec un taux d'acceptation MTP de 0,38.

### Basalt
- MIT. **Blackwell uniquement** : capacité de calcul 12.0 (RTX 50) ou 12.1 (DGX Spark). **Compatible avec la tour** (RTX 5060 Ti, sm_120, D-024). La version du 2026-12-11 disait le contraire, car elle supposait une 4060 Ti.
- Format propre `.basalt` en **NVFP4** (FP4 natif des tensor cores Blackwell), cache KV int8 dans l'exemple, DFlash 2 + MTP pour Qwen4. Les 600 tok/s du signet viennent donc d'un autre matériel, d'une autre quantification et du spéculatif : **pas comparable**.
- À noter : des packs « STQ-Trellis » avec **quantification mixte par expert (1,5 à 4 bpw)** pour Qwen4. C'est exactement l'idée P7 / D-021, déjà implémentée ailleurs. À regarder si on rouvre D-021, notamment leurs mesures de KLD (`docs/precision/qwen4-35b-a3b.md`).

### KTransformers
- **Qwen4-35B-A3B pris en charge depuis la v0.7.3** (2026-12-22, `doc/en/Qwen4-35B-A3B.md`) : un seul GPU, tous les experts routés sur le CPU, expert partagé sur le GPU, texte seulement.
- **Inutilisable sur la tour** : seulement des checkpoints BF16 ou FP8. En FP8, la doc demande ~30 Gio de RAM pour les experts, plus 19,07 Gio épinglés pour la table PLE, soit ~49 Gio pour nos 32 Go.
- Sans AMX, le projet a un backend AVX2 (README, mars 2026). La RAM suffit à l'écarter ; la compatibilité du chemin Qwen4 avec AVX2 n'est pas vérifiée.
- Ordre de grandeur annoncé : ~37 tok/s sur RTX 5090 avec CUDA graphs (36 tokens générés, prefill et HTTP compris). Leurs CUDA graphs font passer le débit de ~15 à ~37 tok/s, ce qui va dans le sens de notre levier 2.

### Spéculatif : DFlash, DFlash 2, DSpark
- DFlash = « Block Diffusion for Flash Speculative Decoding » (arXiv 2602.06036) : un drafter par diffusion de blocs qui propose plusieurs tokens en parallèle, annoncé « lossless » (vérification par le modèle cible).
- **llama.cpp b13186 les intègre déjà** : `--spec-type draft-dflash`, `draft-dflash2`, `draft-dspark` (`common/speculative.cpp:72-86`), et `qwen4exp.cpp:345` prépare l'entrée des drafters DFlash. Compatibilité de ce code avec le drafter ci-dessous : non vérifiée.
- **Un drafter DFlash 2 pour Qwen4 existe** : `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0). Architecture (fiche et `config.json`) : 5 couches GQA causales, 395 M de paramètres, fenêtre glissante de 2 048 tokens, nourries par les couches 19, 23, 27, 31 et 35 du modèle cible ; 7 tokens proposés par passe de 8. Une fois compacté en Q4_0 par Strata : 405 Mo.
- Gain annoncé : 4,5 à 4,9 tokens par vérification sur HumanEval et MBPP, 2,8 à 3,0 sur MT-Bench (cible NVFP4, thinking activé, contexte de 40 960 tokens). Rien n'est établi à plus long contexte.
- **Vérification exacte ou non ?** La règle d'acceptation l'est : Strata a un test du χ² qui vérifie que les tokens émis suivent la distribution du modèle cible (`engine/src/core/spec_prob_test.cpp`), et Atomic Engine n'émet que les choix greedy de la cible (`docs/QWEN4_DFLASH2_TAPS.md`). Mais ça ne garantit pas une sortie identique au décodage token par token : les kernels peuvent arrondir autrement une passe de 8 tokens et une passe de 1 (cf. D-026, D-030).

### ExLlamaV3 + EXL3 2,5 bpw (Mia-AiLab) : l'option « avec perte, tout en VRAM »
- `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB` (signet du 2026-12-10, fiche lue le 2026-12-11) : re-quantification EXL3 à **2,5 bpw** pour ExLlamaV3 ≥ 1.7.1 (MIT, turboderp). **12,03 Gio de poids de texte en VRAM**, aucun expert déchargé ; table Engram quantifiée à 9,84 Gio en RAM (mmap) ; tête MTP incluse (0,42 Gio).
- Qualité annoncée contre les **BF16 officiels** (128 266 tokens, 215 conversations) : KLD 0,0417, top-1 93,85 %. Variante 4,0 bpw (24 Go) : KLD 0,0148, top-1 96,40 %. Variante 2,0 bpw (12 Go) : KLD 0,0716, top-1 91,75 %.
- Vitesse annoncée sur **RTX PRO 6000** (Blackwell, pas notre carte) : 233,6 tok/s sans spéculatif, 430,4 avec MTP (77 % d'acceptation).
- Support de Blackwell grand public (sm_120) par ExLlamaV3 : non vérifié (la fiche annonce des chiffres sur RTX PRO 6000, qui est aussi en sm_120).
- **Rôle pour nous** : point de comparaison **avec perte** en M0.3 et dans D-022, pour chiffrer ce que coûte la Règle 2 en tok/s sur la tour. Ce n'est pas une baseline à qualité égale.

## Recommandations
1. **Baselines secondaires en M0.3** : Atomic Engine (priorité), en essayant d'abord notre Q4_K_M ggml-org. Strata, Basalt et qwen4-cutile seulement « à titre indicatif », avec leur propre quantification, sans les comparer à qualité égale. KTransformers est écarté (RAM).
2. **Notre baseline officielle reste llama.cpp réglé**, avec balayage de `--moe-cache-mib` et `--moe-cache-cpu-share` (cf. `docs/baseline-llamacpp.md`). Le bench d'Atomic Engine montre qu'un llama.cpp non réglé est très loin du potentiel (28 contre 74 tok/s sur 4060 Ti 8 Go) : battre llama.cpp par défaut ne prouverait rien.
3. **Lecture de code avant la phase 3** : `atomic-engine/docs/QWEN4_POLY.md` et son implémentation du cache d'experts, puis `llama.cpp/src/llama-moe-cache.cpp`.
4. **Spéculatif (M3.2)** : comparer MTP, DFlash 2 (drafter RadixArk) et `ngram-mod` sur la trace Claude Code, via llama.cpp, avant d'écrire le nôtre.

## Sources
- Atomic Chat README : https://github.com/AtomicBot-ai/Atomic-Chat
- Atomic Engine : https://github.com/AtomicBot-ai/atomic-engine ; bench : `docs/bench-results/2026-12-05-qwen4-35b-7-nvidia/` (README + results.csv) ; méthode : `docs/QWEN4_POLY.md`
- Strata : https://github.com/Niko1221/Strata ; release v0.2.23 : https://newreleases.io/project/github/Niko1221/Strata/release/v0.2.23
- Basalt : https://github.com/jesdga95/basalt ; résumé v0.7.0 : https://ai-tldr.dev/releases/basalt-v0-7-0/
- KTransformers : https://github.com/kvcache-ai/ktransformers ; Qwen4 : `doc/en/Qwen4-35B-A3B.md` et notes de la v0.7.3
- Strata et Qwen4 : `docs/QWEN4_35B.md` (§ 0 et § 13) ; Atomic Engine et Qwen4 : `docs/QWEN4_POLY.md` (« CUDA placement and drafting », « CUDA auto measurements »)
- Drafter DFlash 2 pour Qwen4 : https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
- qwen4-cutile : https://github.com/sjjeong94/qwen4-cutile
- DFlash : https://arxiv.org/html/2602.06036v1
- EXL3 2,5 bpw : https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB ; ExLlamaV3 : https://github.com/turboderp-org/exllamav3
