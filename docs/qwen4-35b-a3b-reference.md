# Qwen4-35B-A3B — fiche de référence vérifiée

Dernière vérification : 2026-12-09 (faite depuis claude.ai) ; nom d'arch et carte du code vérifiés le 2026-12-11 dans le sous-module. Toute info susceptible d'avoir changé (flags, PR, perfs, fichiers) doit être revérifiée avant usage. Mettre à jour la date et la source à chaque modification.

## Sortie
- Open weights publiés le 3-4 déc. 2026 (Qwen/Qwen4-35B-A3B + Qwen/Qwen4-35B-A3B-FP8), Apache-2.0.
- Seul modèle Qwen4 open-weight au 2026-12-09. Qwen4-Max = API uniquement (16 nov.). Pas encore de 27B / Flash / Plus open.
- Prévisualisation de l'archi : Qwen3.8-Flash-Next (août 2026).
- Support llama.cpp : arch **`qwen4exp`** (et non `qwen4_moe`, nom qui n'a jamais existé dans le dépôt). Elle a été introduite le 2026-08-27 pour Qwen3.8-Flash-Next (#27742), puis étendue à Qwen4 par la PR #33626 (« model: qwen4 », commit `74e7f4465`, 2026-12-03). Vérifié dans le sous-module le 2026-12-11.

## Architecture (config.json officiel, text_config)
- 40 couches = 10 blocs de [3 × Gated DeltaNet (linear attention) + 1 × Qwen Sparse Attention (QSA)], chaque couche suivie d'un MoE.
- hidden 2048, vocab 248 320, embeddings non liés (LM head séparée ≈ 0,5B params), RMSNorm eps 1e-6, SiLU.
- Full/QSA attention : 16 têtes Q, 2 têtes KV, head_dim 256, sans biais. RoPE partielle 0,25, theta 1e7, M-RoPE entrelacée, sections 11/11/10.
- Indexer QSA : budget 2048, compression 4 (blocs de 4 tokens, max 512 blocs + jusqu'à 3 tokens du dernier bloc incomplet), head_dim 128, 4 têtes, 1 tête KV.
- Gated DeltaNet : 16 têtes K, 32 têtes V, dims K/V 128, conv kernel 4, état SSM en fp32.
- MoE : 256 experts, 8 routés + 1 partagé, intermediate 512 (expert et partagé), coefficient d'aux loss 0,001.
- Hyper-connections : 4 flux résiduels, rang faible 256. Des portes apprises mélangent les 4 flux avant chaque bloc ; la sortie est rajoutée à chaque flux avec une échelle par flux.
- PLE / n-gram (« engram ») : ~20,5B params, appliqué à la couche 2. n-gram 3, base vocab 10M, 8 têtes par n-gram, 128 parts, dim 2048, conv kernel 4. 16 lignes lues par token (8 pour le bigramme, 8 pour le trigramme), concaténées, injectées dans chaque flux puis mélangées par une convolution courte.
- MTP : 1 couche full attention (~2B params), mode hybride, sans embeddings dédiés.
- Vision : ViT 27 couches, hidden 1152, 16 têtes, patch 16, merge 2×2, sortie 2048.
- Contexte natif : 1 048 576 tokens. Seules les 10 couches QSA ont un cache KV ; les 30 couches DeltaNet ont un état de taille fixe.
- Params : ~35B cœur, ~3B actifs (Unsloth) / ~3,8B actifs (blog HF), ~56B au total. Estimation maison : experts ≈ 32,2B, non-experts ≈ 2,5-3B.

## Fichiers GGUF
- ggml-org : Q2_K 27,9 Go ; Q4_K_M 32,9 Go (+ sidecar MTP Q4_0 1,09 Go) ; Q8_0 49 Go (+ MTP Q8_0 2,01 Go) ; MTP BF16 3,76 Go. Ces tailles incluent le PLE (en IQ4_NL), chargé à la demande depuis le disque. mmproj vision en Q8_0.
- Unsloth : UD-* (UD-Q4_K_XL, UD-Q3_K_XL…), MTP inclus dans chaque GGUF ; `--ple` permet de changer la précision du PLE.
- Cœur seul en Q4 : ~21 Go (estimation dev.to).

Note projet (2026-12-09) : le projet utilise uniquement le Q4_K_M de ggml-org (+ sidecar MTP). Le Q8_0 n'est pas téléchargé : la référence qualité est llama.cpp sur le même Q4_K_M (cf. docs/DECISIONS.md, D-007 et D-008).

## Flags llama.cpp utiles (au 2026-12-09)
- `-ot per_layer_token_embd=CPU` + `--lazy-mode on` (ou `auto`) : garde le PLE sur CPU/SSD.
- `--n-cpu-moe N` (experts de N couches sur CPU), `--moe-cache-mib` (cache GPU des experts).
- MTP : `--spec-type draft-mtp --spec-draft-n-max 2` (profondeur 2 recommandée ; 3-4 plus lents).
- Cache KV : q8_0 passe par le kernel sparse-FA rapide ; q4_0 reste sur le chemin lent.
- Binaires : on voit à la fois `llama-server` et `llama serve` / `llama cli` → vérifier la CLI actuelle.
- Sampling thinking : temp 1.0, top_p 0.95, top_k 20, min_p 0 ; non-thinking : 0.7 / 0.8 / 20 / 0 + presence_penalty 1.5.
- Niveaux d'effort de raisonnement : xhigh, high (défaut), low, off.

## Mesures publiées (non reproduites chez nous)
- RTX 4090, Q4_K_M, 32K : 158 tok/s sans MTP, 178 avec MTP ; 143 tok/s avec 20 couches MoE sur CPU + 6 Gio de cache d'experts (computingforgeeks).
- 16 Go VRAM + 16 Go DDR4 (AM4), UD-Q3_K_XL : 46 tok/s en décodage, 650 tok/s en prefill ; config : n-cpu-moe 25, moe-cache-mib 1536, ctk/ctv q8_0, MTP 2 (discussion HF Unsloth #43).
- MTP : ×1,2-1,35 sur du code, ×1,05-1,2 sur de la prose.
- Fork patché (gbuzhf) : 2 137 → 1 902 kernels GPU par token grâce à la fusion de la chaîne hyper-connections ; décodage 32,4 → 35,0 t/s grâce à de meilleurs transferts CPU↔GPU.
- llama.cpp récent : KV q8_0 dans le sparse-FA ≈ ×2 à 128K ; PR #33868 fusionne la glue GDN. Issue #27327 (historique) : le GDN fusionné était désactivé avec un offload partiel.

## Carte du code llama.cpp (sous-module)
Sous-module `third_party/llama.cpp`, figé sur le tag **b13186** (`d3178706c44cca43ac5f4c37b60715f9aa254938`, 2026-12-10). Les numéros de ligne valent pour ce SHA.

| Bloc | Emplacement |
|------|-------------|
| Hyperparamètres (HC, QSA, PLE…) | `src/models/qwen4exp.cpp:27` (`load_arch_hparams`) |
| Chargement des tenseurs | `src/models/qwen4exp.cpp:176` (`load_arch_tensors`) ; enum des tenseurs dans `src/llama-arch.h:788-814` |
| Graphe de décodage (boucle des 40 couches) | `src/models/qwen4exp.cpp:461` |
| Hyper-connections : mélange | `src/models/qwen4exp.cpp:362` (`build_hc_mix`) |
| Hyper-connections : recombinaison | `src/models/qwen4exp.cpp:431` (`build_hc_combine`) |
| Gated DeltaNet | `src/models/qwen4exp.cpp:1212` (`build_layer_attn_linear`), QKVZ `:686`, norme à porte sigmoïde `:719` ; base commune dans `src/models/delta-net-base.cpp:8` (`build_delta_net`) |
| QSA (attention) | `src/models/qwen4exp.cpp:1134` (`build_layer_attn`), `:1055` (`build_attn_qsa`) |
| Indexer QSA (sélection top-k des blocs) | `src/models/qwen4exp.cpp:895` (`build_qsa_sel`), entrées k-pool `:731` et `:803`, `qsa_top_k_rows` `:858` ; cache dans `src/llama-memory-hybrid-idx.cpp` |
| MoE | `src/models/qwen4exp.cpp:1344` (`build_layer_ffn`, appelle `build_moe_ffn` `:1357`) |
| PLE / n-gram | hparams `src/models/qwen4exp.cpp:86-150`, hash des n-grammes `:1428` (`llm_graph_input_qwen4exp_ple::set_input`), entrée `:1536`, application `:1559` (`build_ple`, appelée `:515-516` pour chaque couche listée dans la clé GGUF `LLM_KV_PLE_LAYERS` : la couche n'est pas codée en dur, couche 2 attendue, à confirmer dans l'en-tête du GGUF, cf. #6) |
| MTP | tenseurs `src/models/qwen4exp.cpp:323`, graphe `:591` (`graph_mtp`) |
| LM head (le mélangeur HC final sert d'output norm) | `src/models/qwen4exp.cpp:577-586` |
| Kernel CUDA fusionné des HC (partagé avec DeepSeek-V4) | `ggml/src/ggml-cuda/dsv4-hc.cu` |

## Questions ouvertes (à résoudre en lisant le code)
- Écart 3B / 3,8B actifs : qu'est-ce qui est compté ?
- Formules exactes des hyper-connections (ordre portes / norme / mélange).
- Indexer QSA : score exact, top-k par tête ou partagé, traitement du bloc incomplet, comportement en prefill.
- PLE : hashing des n-grammes, rôle des « 128 split parts », dim réelle d'une ligne, précision recommandée.
- MTP : quelles entrées (hidden state final ? quel flux ?), cache KV propre, partage de l'indexer (`index_share_for_mtp_iteration` côté vLLM).
- Noms exacts des tenseurs dans le GGUF `qwen4exp` (enum dans `src/llama-arch.h`, chargement dans `src/models/qwen4exp.cpp:176`).

## Sources
- https://huggingface.co/blog/qwen4
- https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json
- https://unsloth.ai/docs/models/qwen4
- https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
- https://computingforgeeks.com/run-qwen4-35b-a3b-locally/
- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/43
- https://huggingface.co/gbuzhf/Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-GGUF
- https://github.com/ggml-org/llama.cpp/issues/27327
