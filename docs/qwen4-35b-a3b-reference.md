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
- PLE / n-gram (« engram ») : ~20,5B params, appliqué à la couche d'indice 1 (la 2e couche ; `ple.layers = [1]` dans le GGUF). n-gram 3, base vocab 10M, 8 têtes par n-gram, 128 parts, dim 2048 une fois concaténées (16 lignes de 128, mesuré dans le GGUF), conv kernel 4. 16 lignes lues par token (8 pour le bigramme, 8 pour le trigramme), concaténées, injectées dans chaque flux puis mélangées par une convolution courte.
- MTP : 1 couche full attention (~2B params), mode hybride, sans embeddings dédiés.
- Vision : ViT 27 couches, hidden 1152, 16 têtes, patch 16, merge 2×2, sortie 2048.
- Contexte natif : 1 048 576 tokens. Seules les 10 couches QSA ont un cache KV ; les 30 couches DeltaNet ont un état de taille fixe.
- Params : ~35B cœur, ~3B actifs (Unsloth) / ~3,8B actifs (blog HF), ~56B au total. Estimation maison : experts ≈ 32,2B, non-experts ≈ 2,5-3B.

## Fichiers GGUF
- ggml-org : Q2_K 27,9 Go ; Q4_K_M 32,9 Go (+ sidecar MTP Q4_0 1,09 Go) ; Q8_0 49 Go (+ MTP Q8_0 2,01 Go) ; MTP BF16 3,76 Go. Ces tailles incluent le PLE (en IQ4_NL), chargé à la demande depuis le disque. mmproj vision en Q8_0.
- Unsloth : UD-* (UD-Q4_K_XL, UD-Q3_K_XL…), MTP inclus dans chaque GGUF ; `--ple` permet de changer la précision du PLE.
- Cœur seul en Q4 : ~21,4 Go (mesuré : 32,9 Go − 11,5 Go de PLE, cf. « Contenu mesuré »).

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

## Contenu mesuré du Q4_K_M ggml-org (en-tête GGUF)
Source : `tools/gguf_header.py` sur `huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF` (fichiers `Qwen4-35B-A3B-Q4_K_M-0000{1,2,3}-of-00003.gguf` et `mtp-Qwen4-35B-A3B-Q4_0.gguf`), le 2026-12-11. Données lues dans le fichier lui-même, donc **vérifiées**.

### Fichiers
- 3 fichiers (`split.count = 3`, `split.tensors.count = 882`) : 00001 = 10,9 Mo, **métadonnées seules** (63 clés, 0 tenseur) ; 00002 = 27,99 Go (118 tenseurs) ; 00003 = 4,90 Go (764 tenseurs). Total 32,9 Go.
- Les fichiers `Q4_K-*` et `Q4_K_M-*` du dépôt ont les **mêmes hash LFS** : c'est le même fichier.
- `general.file_type = 15` (MOSTLY_Q4_K_M), `general.architecture = qwen4exp`, `general.size_label = 256x23B`.
- Sidecar MTP `mtp-Qwen4-35B-A3B-Q4_0.gguf` : 1,09 Go, 51 clés, 32 tenseurs, sur une couche d'indice 40 ; il contient **sa propre LM head et son propre embedding en Q4_0** (273 Mio chacun) et des experts en Q4_0 (432 Mio).

### Répartition par type (Go décimaux)
| Partie | Type | Taille | Lu à chaque token ? |
|---|---|---|---|
| Experts routés (`ffn_{gate,up,down}_exps`, 40 couches × 256) | **Q4_K uniquement** | 18,12 | 8/256 → **0,566 Go/token** |
| Table PLE `per_layer_token_embd` [128, 160 003 584] | IQ4_NL | 11,52 | 16 lignes × 72 o ≈ **1,2 Ko/token** |
| LM head `output.weight` [2048, 248 320] | **Q8_0** | 0,54 | oui |
| Embedding `token_embd.weight` | Q8_0 | 0,54 | **non** : 1 ligne lue (~2 Ko) |
| Autres poids denses (DeltaNet, QSA, indexer, HC, routeurs, PLE key/value, expert partagé) | surtout Q8_0, un peu de BF16/F32 | ~2,17 | oui |
| **Total lu par token (hors MTP)** | | | **≈ 3,27 Go** |

Conséquences (calcul maison) :
- Plafond de décodage tout-VRAM à 448 Go/s (RTX 5060 Ti, bande passante constructeur, non mesurée) : **≈ 137 tok/s**. Le premier calcul (≈ 88 tok/s) supposait par erreur une 4060 Ti à 288 Go/s (D-024).
- Les experts routés ne pèsent que **~17 % des octets lus par token**. Les poids denses (~2,7 Go avec la LM head) dominent et doivent être en VRAM.
- `token_embd` (0,54 Go) n'est lu qu'à raison d'une ligne par token : il peut rester hors VRAM sans coût de bande passante.
- Taille d'un expert routé : 3 × 151 Mo / 256 ≈ **1,77 Mo**.

### Hyperparamètres clés lus dans le GGUF
- `block_count = 40`, `embedding_length = 2048`, `context_length = 1 048 576`.
- Attention : `head_count = 16`, `head_count_kv = 2`, `key_length = value_length = 256`, `rope.dimension_count = 64`, `rope.dimension_sections = [11, 11, 10, 0]`, `rope.freq_base = 1e7`, RMS eps 1e-6.
- `full_attention_interval = 4` ; `recurrent_layers` : QSA aux couches 3, 7, …, 39 (indices à partir de 0).
- Indexer : `head_count = 4`, `key_length = 128`, `top_k = 2048`, `compress_ratios = 4` sur les couches QSA.
- DeltaNet (`ssm.*`) : `conv_kernel = 4`, `state_size = 128`, `group_count = 16`, `time_step_rank = 32`, `inner_size = 4096`.
- MoE : `expert_count = 256`, `expert_used_count = 8`, `expert_feed_forward_length = 512`, `expert_shared_feed_forward_length = 512`.
- Hyper-connections : `count = 4`, `low_rank = 256`.
- **PLE** : `ple.layers = [1]`, donc appliqué à la couche **d'indice 1** (la 2e couche). `ngram_size = 3`, `heads_per_ngram = 8` → 16 têtes. **Dimension d'une ligne : 128** (`embedding_length_per_layer_input`), et non 2048 : les 16 lignes concaténées font 2048. 16 têtes de ~10 M lignes (`head_vocab_sizes` = nombres premiers proches de 10 000 000), `head_offsets` cumulés, `layer_multipliers` = 3 entiers de hachage, `eos_token_id = 248044`, `image_token_id = 248056`.
- Tokenizer : `gpt2` / pré-tokenizer `qwen4`, eos 248046, pas de BOS ajouté.

### Table des tenseurs du cœur (fichiers 00002 + 00003)
Ordre des formes : ggml (`ne0` = dimension contiguë en premier). « DeltaNet (30) » = couches 0-2, 4-6, …, 36-38 ; « QSA (10) » = couches 3, 7, …, 39.

| Tenseur | Couches | Forme (ne0, ne1, …) × type | Total |
|---|---|---|---|
| `blk.{i}.hc_attn_norm.weight` | 0-39 | [8192] F32 ×40 | 1.2 Mio |
| `blk.{i}.ffn_gate_exps.weight` | 0-39 | [2048, 512, 256] Q4_K ×40 | 5,760.0 Mio |
| `blk.{i}.ffn_up_exps.weight` | 0-39 | [2048, 512, 256] Q4_K ×40 | 5,760.0 Mio |
| `per_layer_token_embd.weight` | — | [128, 160003584] IQ4_NL | 10,986.6 Mio |
| `blk.{i}.ffn_down_exps.weight` | 0-39 | [512, 2048, 256] Q4_K ×40 | 5,760.0 Mio |
| `blk.{i}.ssm_conv1d.weight` | DeltaNet (30) | [4, 8192] F32 ×30 | 3.8 Mio |
| `blk.{i}.ffn_down_shexp.weight` | 0-39 | [512, 2048] Q8_0 ×40 | 42.5 Mio |
| `blk.{i}.hc_attn_up.weight` | 0-39 | [256, 8192] Q8_0 ×40 | 85.0 Mio |
| `blk.{i}.hc_ffn_norm.weight` | 0-39 | [8192] F32 ×40 | 1.2 Mio |
| `blk.{i}.ffn_gate_inp.weight` | 0-39 | [2048, 256] F32 ×40 | 80.0 Mio |
| `blk.{i}.hc_ffn_up.weight` | 0-39 | [256, 8192] BF16 ×40 | 160.0 Mio |
| `blk.{i}.indexer.q_proj.weight` | QSA (10) | [2048, 512] BF16 ×10 | 20.0 Mio |
| `blk.{i}.indexer.k_proj.weight` | QSA (10) | [2048, 128] BF16 ×10 | 5.0 Mio |
| `blk.{i}.ssm_out.weight` | DeltaNet (30) | [4096, 2048] Q8_0 ×30 | 255.0 Mio |
| `blk.{i}.attn_qkv_gate.weight` | DeltaNet (30) | [2048, 12288] Q8_0 ×30 | 765.0 Mio |
| `blk.{i}.ffn_gate_shexp.weight` | 0-39 | [2048, 512] Q8_0 ×40 | 42.5 Mio |
| `blk.{i}.ffn_up_shexp.weight` | 0-39 | [2048, 512] Q8_0 ×40 | 42.5 Mio |
| `blk.{i}.attn_output.weight` | QSA (10) | [4096, 2048] Q8_0 ×10 | 85.0 Mio |
| `blk.{i}.hc_ffn_down_inject.weight` | 0-39 | [8192, 260] BF16 ×40 | 162.5 Mio |
| `blk.{i}.ffn_gate_inp_shexp.weight` | 0-39 | [2048] F32 ×40 | 0.3 Mio |
| `output.weight` | — | [2048, 248320] Q8_0 | 515.3 Mio |
| `token_embd.weight` | — | [2048, 248320] Q8_0 | 515.3 Mio |
| `blk.{i}.ssm_beta_alpha.weight` | DeltaNet (30) | [2048, 64] BF16 ×30 | 7.5 Mio |
| `blk.{i}.ple_key.weight` | 1 | [2048, 8192] Q8_0 | 17.0 Mio |
| `blk.{i}.ple_norm_query.weight` | 1 | [8192] F32 | 0.0 Mio |
| `blk.{i}.ple_value.weight` | 1 | [2048, 2048] Q8_0 | 4.2 Mio |
| `blk.{i}.attn_k.weight` | QSA (10) | [2048, 512] Q8_0 ×10 | 10.6 Mio |
| `blk.{i}.attn_q.weight` | QSA (10) | [2048, 8192] Q8_0 ×10 | 170.0 Mio |
| `blk.{i}.attn_v.weight` | QSA (10) | [2048, 512] Q8_0 ×10 | 10.6 Mio |
| `blk.{i}.hc_attn_down_inject.weight` | 0-39 | [8192, 260] Q8_0 ×40 | 86.3 Mio |
| `blk.{i}.ssm_a` | DeltaNet (30) | [32] F32 ×30 | 0.0 Mio |
| `blk.{i}.ssm_dt.bias` | DeltaNet (30) | [32] F32 ×30 | 0.0 Mio |
| `blk.{i}.ssm_norm.weight` | DeltaNet (30) | [128] F32 ×30 | 0.0 Mio |
| `output_hc_norm.weight` | — | [8192] F32 | 0.0 Mio |
| `output_hc_down.weight` | — | [8192, 256] BF16 | 4.0 Mio |
| `output_hc_up.weight` | — | [256, 8192] BF16 | 4.0 Mio |
| `blk.{i}.ple_conv1d.weight` | 1 | [4, 8192] BF16 | 0.1 Mio |
| `blk.{i}.ple_norm_conv.weight` | 1 | [8192] F32 | 0.0 Mio |
| `blk.{i}.ple_norm_key.weight` | 1 | [8192] F32 | 0.0 Mio |
| `blk.{i}.indexer.k_norm.weight` | QSA (10) | [128] F32 ×10 | 0.0 Mio |
| `blk.{i}.indexer.q_norm.weight` | QSA (10) | [128] F32 ×10 | 0.0 Mio |
| `blk.{i}.attn_k_norm.weight` | QSA (10) | [256] F32 ×10 | 0.0 Mio |
| `blk.{i}.attn_q_norm.weight` | QSA (10) | [256] F32 ×10 | 0.0 Mio |

### Table des tenseurs du sidecar MTP (Q4_0)

| Tenseur | Couches | Forme (ne0, ne1, …) × type | Total |
|---|---|---|---|
| `output.weight` | — | [2048, 248320] Q4_0 | 272.8 Mio |
| `token_embd.weight` | — | [2048, 248320] Q4_0 | 272.8 Mio |
| `blk.{i}.attn_k.weight` | 40 | [2048, 512] Q8_0 | 1.1 Mio |
| `blk.{i}.attn_k_norm.weight` | 40 | [256] F32 | 0.0 Mio |
| `blk.{i}.attn_output.weight` | 40 | [4096, 2048] Q8_0 | 8.5 Mio |
| `blk.{i}.attn_q.weight` | 40 | [2048, 8192] Q8_0 | 17.0 Mio |
| `blk.{i}.attn_q_norm.weight` | 40 | [256] F32 | 0.0 Mio |
| `blk.{i}.attn_v.weight` | 40 | [2048, 512] Q8_0 | 1.1 Mio |
| `blk.{i}.ffn_down_exps.weight` | 40 | [512, 2048, 256] Q4_0 | 144.0 Mio |
| `blk.{i}.ffn_down_shexp.weight` | 40 | [512, 2048] Q8_0 | 1.1 Mio |
| `blk.{i}.ffn_gate_exps.weight` | 40 | [2048, 512, 256] Q4_0 | 144.0 Mio |
| `blk.{i}.ffn_gate_inp.weight` | 40 | [2048, 256] F32 | 2.0 Mio |
| `blk.{i}.ffn_gate_inp_shexp.weight` | 40 | [2048] F32 | 0.0 Mio |
| `blk.{i}.ffn_gate_shexp.weight` | 40 | [2048, 512] Q8_0 | 1.1 Mio |
| `blk.{i}.ffn_up_exps.weight` | 40 | [2048, 512, 256] Q4_0 | 144.0 Mio |
| `blk.{i}.ffn_up_shexp.weight` | 40 | [2048, 512] Q8_0 | 1.1 Mio |
| `blk.{i}.hc_attn_down_inject.weight` | 40 | [8192, 260] Q8_0 | 2.2 Mio |
| `blk.{i}.hc_attn_norm.weight` | 40 | [8192] F32 | 0.0 Mio |
| `blk.{i}.hc_attn_up.weight` | 40 | [256, 8192] Q8_0 | 2.1 Mio |
| `blk.{i}.hc_ffn_down_inject.weight` | 40 | [8192, 260] Q4_0 | 1.1 Mio |
| `blk.{i}.hc_ffn_norm.weight` | 40 | [8192] F32 | 0.0 Mio |
| `blk.{i}.hc_ffn_up.weight` | 40 | [256, 8192] Q4_0 | 1.1 Mio |
| `blk.{i}.indexer.k_norm.weight` | 40 | [128] F32 | 0.0 Mio |
| `blk.{i}.indexer.k_proj.weight` | 40 | [2048, 128] BF16 | 0.5 Mio |
| `blk.{i}.indexer.q_norm.weight` | 40 | [128] F32 | 0.0 Mio |
| `blk.{i}.indexer.q_proj.weight` | 40 | [2048, 512] BF16 | 2.0 Mio |
| `blk.{i}.nextn.eh_proj.weight` | 40 | [4096, 2048] Q4_0 | 4.5 Mio |
| `blk.{i}.nextn.enorm.weight` | 40 | [2048] F32 | 0.0 Mio |
| `blk.{i}.nextn.hc_head_down.weight` | 40 | [8192, 256] Q4_0 | 1.1 Mio |
| `blk.{i}.nextn.hc_head_norm.weight` | 40 | [8192] F32 | 0.0 Mio |
| `blk.{i}.nextn.hc_head_up.weight` | 40 | [256, 8192] Q4_0 | 1.1 Mio |
| `blk.{i}.nextn.hnorm.weight` | 40 | [8192] F32 | 0.0 Mio |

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
| PLE / n-gram | hparams `src/models/qwen4exp.cpp:86-150`, hash des n-grammes `:1428` (`llm_graph_input_qwen4exp_ple::set_input`), entrée `:1536`, application `:1559` (`build_ple`, appelée `:515-516` pour chaque couche listée dans la clé GGUF `qwen4exp.ple.layers` : `[1]` dans le Q4_K_M, soit la couche d'indice 1) |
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
