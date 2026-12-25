# Qwen4-35B-A3B — fiche de référence vérifiée

Dernière vérification : 2026-12-09 (faite depuis claude.ai) ; nom d'arch et carte du code vérifiés le 2026-12-11 dans le sous-module ; formules des blocs HC, DeltaNet, QSA, MoE, PLE et MTP vérifiées le 2026-12-25. Toute info susceptible d'avoir changé (flags, PR, perfs, fichiers) doit être revérifiée avant usage. Mettre à jour la date et la source à chaque modification.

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
- MTP : 1 couche QSA + MoE (~2B params annoncés, voir « Comptage des paramètres »), mode hybride, sans embeddings dédiés.
- Vision : ViT 27 couches, hidden 1152, 16 têtes, patch 16, merge 2×2, sortie 2048.
- Contexte natif : 1 048 576 tokens. Seules les 10 couches QSA ont un cache KV ; les 30 couches DeltaNet ont un état de taille fixe.
- Params : 35,0B cœur, ~56B au total avec la table PLE. Actifs : 3B (fiche officielle) ou ~3,8B (blog HF) selon ce qu'on compte, voir « Comptage des paramètres ».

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

## Blocs : formules exactes (hyper-connections, DeltaNet, QSA, MoE, PLE, MTP)
Vérifié le 2026-12-25 dans deux implémentations indépendantes, qui concordent (sources différentes pour le MTP, voir sa section) :
- **HF** : `modeling_qwen4_moe.py` de transformers **v5.27.1** (`7c10499824af65dad91c0f7e0122ab6282d5994c`), dossier `src/transformers/models/qwen4_moe/`. C'est la classe du `config.json` officiel (`model_type: qwen4_moe`). Ne pas confondre avec les dossiers voisins `qwen4` et `qwen4_exp`, prévus pour d'autres `model_type`.
- **llama.cpp** : sous-module b13186 (`d3178706`). Sauf mention contraire, les lignes sont celles de `src/models/qwen4exp.cpp`.

Notations : `T` tokens, `h = 2048`, `n_hc = 4` flux, `⊙` produit terme à terme. Les formes suivent l'ordre mathématique (lignes × colonnes) : `W [a × b]` va de `b` vers `a`, soit `[b, a]` dans la table GGUF. Aucun biais, sauf `ssm_dt.bias`.

### Enchaînement d'une couche
```
R [T × 4 × 2048]                         # résidu à 4 flux
R = répéter(embedding(token), 4 fois)    # avant la couche 0 : 4 copies identiques

pour chaque couche l = 0..39 :
    si l == 1 :  R = R + PLE(R, n-grammes)           # voir « PLE / n-grammes »
    x, w = HC_mix(R ; hc_attn_*)                     # x [T × 2048], w [T × 4]
    y    = DeltaNet(x)  ou  QSA(x) si l % 4 == 3
    R    = HC_combine(R, y, w)
    x, w = HC_mix(R ; hc_ffn_*)
    y    = MoE(x)
    R    = HC_combine(R, y, w)

x      = HC_mix(R ; output_hc_*)         # sans w : pas de tenseur inject
logits = output.weight · x               # [248320 × 2048]
```
- Il n'y a **aucune autre norme** : `hc_*_norm` remplace la norme d'entrée de chaque bloc, et `output_hc_norm` remplace la norme finale.
- Le MTP lit `R` **avant** le mélangeur final (l. 566).
- Sources : HF `:1540-1575` (couche), `:1663-1678` (modèle) ; llama.cpp `:501`, `:507-564`, `:578-586`.

### Hyper-connections
```
HC_mix(R) :
    pour chaque flux s :
        N[s] = R[s] / sqrt(moyenne(R[s]²) + 1e-6)  ⊙ γ[s]      # RMSNorm par flux (sur 2048, pas sur 8192)
    n  = aplatir(N)                                            # [8192]
    lo = SiLU( (W_down · n) / 4 )                              # [256]   la division est AVANT le SiLU
    G  = sigmoid( W_up · lo )                                  # [8192] → [4 × 2048], une porte par composante
    x  = (1/4) · Σ_s  G[s] ⊙ N[s]                              # [2048]  mélange du résidu NORMALISÉ
    w  = 2 · sigmoid( (W_inject · n) / 4 )                     # [4]     un poids par flux
    renvoyer x, w

HC_combine(R, y, w) :
    R[s] = R[s] + w[s] · y          pour chaque flux s         # résidu d'origine, NON normalisé
```
**Réponse à la question ouverte** : l'ordre est norme par flux → portes → moyenne. Les portes et `w` sont calculés à partir du même résidu normalisé, avant le bloc. `w` vaut 1 quand `W_inject · n = 0` : on retrouve alors un résidu classique.

| Symbole | Tenseur GGUF (`blk.{i}.`) | Forme | Rôle |
|---|---|---|---|
| γ | `hc_{attn,ffn}_norm` | [4 × 2048] (stocké [8192]) | gain de la norme, **déjà sous la forme 1 + w** |
| W_down ‖ W_inject | `hc_{attn,ffn}_down_inject` | [260 × 8192] | lignes 0-255 = W_down, lignes 256-259 = W_inject |
| W_up | `hc_{attn,ffn}_up` | [8192 × 256] | portes |
| sortie | `output_hc_{norm,down,up}` | [8192], [256 × 8192], [8192 × 256] | mélangeur final |

**Coût** (calculé depuis la table des tenseurs) : 81 mélanges par token, soit 0,53 Go lus, ~16 % des 3,27 Go. Aucun état d'un token à l'autre.

Sources : HF `:1494-1522` (mélange), `:1567-1568` (recombinaison), `:76-96` (norme) ; llama.cpp `:362` (`build_hc_mix`), `:431` (`build_hc_combine`).

### Gated DeltaNet (30 couches)
`H_k = 16` têtes K, `H_v = 32` têtes V, `d = 128`.
```
État par couche : C [3 × 8192] (3 dernières entrées de la conv), S [32 × 128 × 128], en fp32, nuls au départ

qkv ‖ z = W_qkvz · x                       # [8192] ‖ [4096]
β ‖ α   = W_ba · x                         # [32] ‖ [32]

# convolution causale, un filtre de 4 par canal, puis SiLU
u[c] = SiLU( Σ_{t=0..3} K[c, t] · fenêtre[t, c] )     # fenêtre = C (de la plus ancienne à la plus récente) puis qkv
C    = 3 dernières lignes de la fenêtre               # AVANT conv et SiLU

q [16 × 128], k [16 × 128], v [32 × 128] = découper(u, 2048, 2048, 4096)
q = q / sqrt(Σ q² + 1e-6) ;  k = k / sqrt(Σ k² + 1e-6)          # norme L2 par tête, sans gain

β = sigmoid(β)                             # [32]
g = A · softplus(α + b)                    # [32], A < 0 donc g ≤ 0 et 0 < e^g ≤ 1

pour chaque tête V j, avec la tête K  i = j mod 16 :            # ordre GGUF, voir le piège ci-dessous
    S[j] = e^{g[j]} · S[j]                                      # 1. oubli
    δ    = β[j] · ( v[j] − S[j]ᵀ · k[i] )                       # 2. erreur de lecture, sur l'état DÉJÀ oublié
    S[j] = S[j] + k[i] ⊗ δ                                      # 3. écriture de rang 1
    o[j] = S[j]ᵀ · q[i] / sqrt(128)                             # 4. lecture, APRÈS l'écriture

o[j] = o[j] / sqrt(moyenne(o[j]²) + 1e-6) ⊙ γ_o ⊙ sigmoid(z[j])     # norme par tête, puis porte
y    = W_out · aplatir(o)                  # [2048 × 4096]
```
- La porte de sortie est une **sigmoïde** (`output_gate_type` du `config.json`), et non un SiLU comme dans Qwen3.5.
- z, β et α viennent directement de `x` : ils ne passent pas par la convolution.
- llama.cpp stocke `S` transposé (`s_out[j·128 + i] = S[i][j]`) : les étapes 2 et 4 sont alors des produits scalaires sur des lignes contiguës.

| Symbole | Tenseur GGUF (`blk.{i}.`) | Forme |
|---|---|---|
| W_qkvz | `attn_qkv_gate` | [12288 × 2048] : q 2048, k 2048, v 4096, z 4096 |
| W_ba | `ssm_beta_alpha` | [64 × 2048] : β 0-31, α 32-63 |
| K | `ssm_conv1d` | [8192 × 4] |
| b, A | `ssm_dt.bias`, `ssm_a` | [32], [32] ; **`ssm_a` = −exp(A_log)**, déjà calculé |
| γ_o | `ssm_norm` | [128], commun aux 32 têtes ; **pas** de 1 + w ici |
| W_out | `ssm_out` | [2048 × 4096] |

⚠️ **Piège : ordre des têtes V.** HF associe la tête V `j` à la tête K `j // 2` (ordre groupé). Le convertisseur réordonne les têtes V dans tous les tenseurs concernés (v, z, β, α, A, b, conv, colonnes de W_out) pour que ce soit `j mod 16` dans le GGUF. La sortie du bloc est la même. En revanche, comparer `v`, `S` ou `o` entre HF et llama.cpp demande la permutation `j_GGUF = 16·(j_HF mod 2) + j_HF // 2`.

**Coût des poids** (calculé depuis la table des tenseurs) : 1,08 Go lus par token, ~33 % des 3,27 Go. C'est la plus grosse part des octets lus par token.

**Coût de l'état** (calcul maison) : `S` pèse 2 Mio par couche, soit 62,9 Mo pour les 30 couches, **lus et réécrits à chaque token**. Cela fait ~126 Mo de trafic par token, soit ~4 % de plus que les 3,27 Go de poids, qui ne les comptent pas. `C` est négligeable (~2,9 Mo au total).

Sources : HF `:461-648` (bloc), `:385-449` (récurrence), `:104-120` (norme à porte), `:236-239` (L2) ; llama.cpp `:1212-1342` (bloc), `:686` (qkvz), `:719` (norme à porte), `src/models/models.h:14` (L2), `ggml/src/ggml-cpu/ops.cpp:11297` (récurrence) et `:10084` (conv). Permutation : `conversion/qwen.py:562-587` et `:688-742`.

### Qwen Sparse Attention (10 couches : 3, 7, …, 39)
Le bloc a deux étapes : un **indexer** choisit au plus 2 051 tokens passés, puis une attention classique ne lit que ceux-là. Les deux partent du même `x` (sortie du mélange HC).

**Réponses aux questions ouvertes**

| Question | Réponse |
|---|---|
| Score | Somme sur les 4 têtes de `ReLU(q · k_bloc)`, divisée par √128. Pas de softmax, pas de poids par tête. |
| Top-k par tête ou partagé ? | **Partagé** : une seule sélection par token et par couche, commune aux 16 têtes d'attention. Chaque couche QSA a son propre indexer. |
| Bloc incomplet | Jamais noté. Ses 0 à 3 tokens sont **toujours** gardés, en plus du budget de 512 blocs. |
| Prefill | **Aucune approximation** : chaque token a sa propre sélection, limitée aux blocs terminés à sa position. Même résultat qu'en décodage token par token, aux égalités près (voir plus bas). |

```
État par couche : K, V [n × 2 × 256] ; clés de blocs B [n/4 × 128] ; clés brutes des 0 à 3 tokens du bloc en cours

# --- indexer, token de rang t (à partir de 0) ---
k_brut[t] = W_ik · x                                          # [128], ni norme ni RoPE à ce stade
si (t+1) % 4 == 0 :                                           # le token termine le bloc g = t // 4
    B[g] = RoPE( norme(moyenne(k_brut[t-3 .. t])) ⊙ γ_ik ; position t-3 )     # position du 1er token du bloc
q  = RoPE( norme(W_iq · x) ⊙ γ_iq ; position t )              # [4 × 128], norme par tête

n_b  = (t+1) // 4                                             # blocs terminés, celui de t compris
s[g] = Σ_{h=0..3} max(0, q[h] · B[g]) / √128                  pour g < n_b
G    = indices des min(512, n_b) plus grands s
J    = { 4g .. 4g+3 pour g ∈ G }  ∪  { 4·n_b .. t }           # blocs choisis, puis bloc incomplet

# --- attention ---
Q ‖ P = W_q · x                                               # par tête : 256 valeurs de Q, puis 256 de porte P
Q     = RoPE( norme(Q) ⊙ γ_q ; t )                            # [16 × 256]
K[t]  = RoPE( norme(W_k · x) ⊙ γ_k ; t ) ;  V[t] = W_v · x    # [2 × 256] chacun
o[h]  = Σ_{j ∈ J} softmax_j( Q[h] · K[j, h // 8] / 16 ) · V[j, h // 8]
y     = W_o · ( aplatir(o) ⊙ sigmoid(aplatir(P)) )            # [2048]
```
- `norme` = RMSNorm par tête (eps 1e-6). La porte de sortie est une sigmoïde, appliquée **avant** `W_o`.
- **RoPE** : θ = 1e7, sur les **64 premières dimensions** seulement (sur 256 pour l'attention, sur 128 pour l'indexer), avec les mêmes fréquences. Les paires sont (i, i + 32). En texte seul, les trois positions M-RoPE sont égales, ce qui donne une RoPE ordinaire.
- Jusqu'à 2 048 tokens, tous les blocs sont gardés : l'attention est alors dense.

| Symbole | Tenseur GGUF (`blk.{i}.`) | Forme |
|---|---|---|
| W_iq, W_ik | `indexer.q_proj`, `indexer.k_proj` | [512 × 2048], [128 × 2048], BF16 (un seul tenseur `index_qk_proj` côté HF) |
| γ_iq, γ_ik | `indexer.q_norm`, `indexer.k_norm` | [128], déjà sous la forme 1 + w |
| W_q | `attn_q` | [8192 × 2048] : Q et porte **entrelacés par tête** |
| W_k, W_v | `attn_k`, `attn_v` | [512 × 2048] |
| γ_q, γ_k | `attn_q_norm`, `attn_k_norm` | [256], déjà sous la forme 1 + w |
| W_o | `attn_output` | [2048 × 4096] |

**Trois pièges pour notre moteur**
1. **Un token sur quatre peut ne pas se voir lui-même.** Quand `t` termine un bloc, la queue est vide et son propre bloc passe par le top-k comme les autres. Ne jamais supposer que les tokens récents sont visibles.
2. **Égalités à 0.** Le ReLU donne exactement 0 à tout bloc mal noté par les 4 têtes. Si moins de 512 blocs ont un score positif, le top-k complète avec des blocs à 0, choisis arbitrairement. HF n'est alors pas d'accord avec lui-même entre prefill et décodage, et la sortie change. Le kernel CPU de llama.cpp n'a pas non plus de règle d'égalité (`ggml/src/ggml-cpu/ops.cpp:8942`) ; CUDA non vérifié. **Notre top-k aura une règle fixe** : à score égal, le plus petit indice de bloc (D-032). Sans elle, D-030 n'est pas tenue. La fréquence du cas sur le vrai modèle n'est pas mesurée.
3. **Couper une séquence au milieu d'un bloc** (rejet d'un token spéculatif, reprise d'un préfixe) demande les clés brutes du bloc coupé, car on ne peut pas les retrouver depuis la moyenne. Les blocs sont comptés depuis le début de la séquence : leurs limites ne bougent pas quand on ajoute des tokens.

**Coût** (calcul maison, fp16)
- **Lecture par token** : K et V des tokens choisis = 42 Mo pour les 10 couches, constant au-delà de 2 048 tokens. Clés de blocs = 21 Mo à 32K, 42 Mo à 64K, 84 Mo à 128K. Total à 32K : ~63 Mo, soit ~2 % des 3,27 Go de poids. Une attention dense lirait 671 Mo.
- **Mémoire** : llama.cpp garde une clé brute **et** une place de clé de bloc par token (`src/llama-memory-hybrid-idx.cpp:53-56`), au type du cache K. Cela fait 5,1 Ko par token, soit 0,34 Go à 64K, en plus des 1,34 Go de K et V. Une clé par bloc et quelques clés brutes suffisent : 0,04 Go. Le gain, ~0,29 Go à 64K, représente ~165 experts de plus en VRAM.

**Choix d'implémentation de llama.cpp** : en décodage (≤ 8 tokens par séquence), chaque token a sa liste de cellules. En prefill, 8 tokens partagent une liste (l'union de leurs choix), avec un masque par token : le résultat est le même. Une nouvelle clé de bloc est calculée tous les 4 tokens, puis relue du cache.

Sources : HF `:1295-1362` (indexer), `:1117-1181` (blocs), `:1184-1247` (sélection), `:1402-1491` (attention), `:1041-1102` et `:1257-1292` (RoPE) ; llama.cpp `:895-1052` (`build_qsa_sel`), `:1134-1210` (attention), `:778` (listes partagées), `src/llama-memory-hybrid-idx.cpp:640-734` (blocs à recalculer) et `:937-1002` (blocs visibles et queue), `ggml/src/ggml-cpu/ops.cpp:12909-12989` (score).

### MoE (40 couches)
```
p       = softmax( W_r · x )                        # [256], softmax sur les 256 experts, en fp32
E       = indices des 8 plus grands p
a[e]    = p[e] / Σ_{e' ∈ E} p[e']                   # renormalisés : somme = 1
routés  = Σ_{e ∈ E} a[e] · D_e · ( SiLU(G_e · x) ⊙ (U_e · x) )
partagé = sigmoid( w_s · x ) · D_s · ( SiLU(G_s · x) ⊙ (U_s · x) )
y       = routés + partagé
```

| Symbole | Tenseur GGUF (`blk.{i}.`) | Forme |
|---|---|---|
| W_r | `ffn_gate_inp` | [256 × 2048], **F32** : le routage lui-même n'est pas quantifié |
| G_e, U_e | `ffn_{gate,up}_exps` | [256 × 512 × 2048] |
| D_e | `ffn_down_exps` | [256 × 2048 × 512] |
| G_s, U_s, D_s | `ffn_{gate,up,down}_shexp` | [512 × 2048] ×2, [2048 × 512] |
| w_s | `ffn_gate_inp_shexp` | [1 × 2048] |

- La renormalisation (`norm_topk_prob`) n'est pas écrite dans le `config.json` : c'est la valeur par défaut de la classe (`configuration_qwen4_moe.py:164`, `True`).
- Seul écart entre les deux codes : llama.cpp borne la somme à ≥ 6,1e-5 (`src/llama-graph.cpp:2563`). Sans effet ici, car la somme des 8 plus grands parmi 256 vaut au moins 8/256.
- L'ordre d'addition des 8 experts diffère : par rang dans llama.cpp, par indice d'expert dans HF. L'écart est de l'ordre de l'arrondi, mais il compte pour l'identité au bit près (D-030) : notre moteur devra fixer un ordre.

Sources : HF `:668-747` ; llama.cpp `:1344-1398` et `src/llama-graph.cpp:2409` (softmax `:2456`, top-k `:2522`, SwiGLU `:2680`, poids `:2791`).

### PLE / n-grammes (couche d'indice 1 seulement)
Une table de 160 003 584 lignes × 128 (20,5 B de paramètres). Chaque token y lit 16 lignes, choisies par un hachage des 3 derniers tokens. Le résultat est ajouté au résidu **avant** le premier mélange HC de la couche.

**Réponses aux questions ouvertes**

| Question | Réponse |
|---|---|
| Hachage | Multiplication de chaque token par une constante impaire, XOR, puis modulo un nombre premier par tête (formule ci-dessous). |
| « 128 split parts » | **Stockage seulement** : le checkpoint HF découpe la table en 128 fichiers logiques de 1 250 028 lignes, recollés dans l'ordre au chargement. Aucun rôle dans le calcul, et aucun lien avec la dimension 128. |
| Dimension d'une ligne | **128**. Les 16 lignes concaténées font 2 048 (`ple_embed_dim`). |
| Précision recommandée | Aucune recommandation officielle trouvée (recherche par mots-clés dans la fiche du modèle et le blog HF, le 2026-12-25). Seules mesures publiées : Unsloth, ci-dessous. |

**Les 16 lignes lues par le token de rang t**
```
EOS = 248044
c0 = tok[t]
c1 = tok[t-1]                      ou EOS si t-1 n'existe pas
c2 = EOS si c1 == EOS, sinon tok[t-2]   ou EOS si t-2 n'existe pas

m2 = (c0 · M[0]) xor (c1 · M[1])           # bigramme,  entiers 64 bits
m3 = m2 xor (c2 · M[2])                    # trigramme
ligne[h] = (m2 si h < 8, sinon m3) mod P[h] + D[h]        h = 0..15
```
- `M` = 23703573157769, 20109073645365, 8052911324071 (`ple.layer_multipliers`). Les produits restent sous 2^63.
- `P` = les 16 premiers nombres premiers ≥ 10 000 000 (`ple.head_vocab_sizes`), `D` = leur somme cumulée (`ple.head_offsets`).
- Un EOS **avant** le token coupe l'historique. Si le token courant est lui-même un EOS, son historique est gardé.
- ⚠️ Cet EOS est **248044**, pas le 248046 que le tokenizer du GGUF déclare comme eos. Un token 248046 est donc haché comme les autres et ne coupe rien.
- Adresse dans le GGUF : début du tenseur + 72 × ligne (IQ4_NL : 4 blocs de 18 octets par ligne).

**Le bloc**
```
État : 2 derniers tokens ; F [9 × 8192] (9 dernières entrées de la conv), nul au départ

e = concaténer(table[ligne[0]], …, table[ligne[15]])          # [2048]
k = norme_par_flux(W_pk · e) ⊙ γ_pk                           # [4 × 2048]
v = W_pv · e                                                  # [2048], commun aux 4 flux
q = norme_par_flux(R) ⊙ γ_pq                                  # [4 × 2048]

pour chaque flux s :
    a    = Σ (k[s] ⊙ q[s]) / √2048                            # un scalaire
    a    = sigmoid( signe(a) · √max(|a|, 1e-6) )
    G[s] = a · v
f = aplatir( norme_par_flux(G) ⊙ γ_pc )                       # [8192]
C[c] = SiLU( K[c,0]·f_{t-9}[c] + K[c,1]·f_{t-6}[c] + K[c,2]·f_{t-3}[c] + K[c,3]·f_t[c] )
R    = R + G + C                                              # C remis en forme [4 × 2048]
```
La convolution est causale, par canal, et **dilatée de 3** (la taille du n-gramme) : elle regarde les tokens t, t-3, t-6 et t-9.

| Symbole | Tenseur GGUF | Forme |
|---|---|---|
| table | `per_layer_token_embd` | [160 003 584 × 128], IQ4_NL |
| W_pk, W_pv | `blk.1.ple_key`, `blk.1.ple_value` | [8192 × 2048], [2048 × 2048] |
| γ_pk, γ_pq, γ_pc | `blk.1.ple_norm_{key,query,conv}` | [4 × 2048] (stocké [8192]), déjà sous la forme 1 + w |
| K | `blk.1.ple_conv1d` | [8192 × 4] |

**Précision de la table : mesures d'Unsloth** (non reproduites, sur leur UD-Q4_K_XL, pas sur notre fichier)

| Type | Taille | Erreur RMS relative | KLD moyenne |
|---|---|---|---|
| BF16 | 40,96 Go | 0 | 0,0352 |
| Q8_0 | 21,76 Go | 0,0053 | 0,0352 |
| Q5_1 | 15,36 Go | 0,0377 | 0,0358 |
| **IQ4_NL** (notre fichier) | 11,52 Go | 0,0758 | 0,0375 |

Une table Q8_0 baisserait donc la KLD d'environ 6 % pour 10 Go de disque en plus, à nombre de lectures égal. On garde l'IQ4_NL en v1 (D-007) : c'est un autre fichier de poids, donc un accord explicite est nécessaire (Règle n°2).

**Conséquences pour notre moteur**
1. Les 16 adresses ne dépendent que des tokens : elles sont connues dès que le token est choisi, et aussi pour les tokens **proposés** par le spéculatif. La lecture anticipée (D-017) peut donc partir avant la vérification.
2. Les lignes sont dispersées par le hachage : 1,2 Ko utiles, mais en général **16 pages de 4 Ko** différentes, soit ~64 Ko lus sur le disque si rien n'est en cache (calcul). C'est la latence de 16 lectures aléatoires qui compte, pas le volume.
3. Après le rejet de j tokens spéculatifs, il faut revenir de j lignes dans `F` : garder 9 + j lignes. `F` pèse 295 Ko en fp32.
4. Le MTP ne lit pas la table (`conversion/qwen4exp.py`, `set_gguf_parameters`).

Sources : HF `:750-908` (constantes et hachage), `:912-991` (bloc), `:1550-1553` (ajout au résidu), `configuration_qwen4_moe.py:63-65` et `conversion_mapping.py:2617-2619` (128 parts) ; llama.cpp `:1428-1499` (hachage), `:1536-1557` (lecture), `:1559-1643` (bloc), `src/llama-impl.cpp:22` (lecture anticipée) ; [Unsloth](https://unsloth.ai/docs/models/qwen4), « Engram Table Swaps », lu le 2026-12-25.

### MTP (proposition de tokens, bloc d'indice 40)
Un bloc de plus, identique à une couche QSA + MoE du modèle, qui propose le token suivant à partir du résidu du modèle principal. Il sert au décodage spéculatif : le modèle principal vérifie, donc une erreur du MTP coûte du temps, jamais de la qualité.

transformers **ignore** ces poids (`modeling_qwen4_moe.py:1002`). La section repose donc sur trois autres implémentations, qui concordent : llama.cpp (b13186), vLLM (v0.35.0, `vllm/models/qwen4_exp/nvidia/mtp.py`) et SGLang (v1.0.1, `python/sglang/srt/models/qwen4_exp_mtp.py`).

**Réponses aux questions ouvertes**

| Question | Réponse |
|---|---|
| Quel hidden state ? | Le résidu `R` à la sortie de la couche 39, **avant** le mélangeur final. |
| Quel flux ? | **Les 4** : `[4 × 2048]`, soit 8 192 valeurs par token. |
| Cache KV propre ? | **Oui.** K, V et clés d'indexer du bloc 40, séparés de ceux du modèle. Aucun état récurrent. |
| Partage de l'indexer ? | Le MTP a **son propre indexer** (poids `blk.40.indexer.*`) et ne réutilise jamais la sélection du modèle principal. Le « partage » concerne les étapes du MTP entre elles, voir ci-dessous. |

**Une étape**
```
MTP(h, tok, p) :            # tok = token de rang p, h = R du rang p-1 [4 × 2048]
    a    = aplatir(h) / sqrt(moyenne(h²) + 1e-6) ⊙ γ_h        # UNE seule norme sur les 8192 valeurs
    e    = norme(embedding(tok)) ⊙ γ_e                        # [2048]
    R[s] = W_eh · (e ‖ a[s])           pour chaque flux s     # = W_e · e + W_h · a[s], mêmes poids pour les 4 flux

    x, w = HC_mix(R ; blk.40.hc_attn_*) ;  R = HC_combine(R, QSA(x) au rang p, w)
    x, w = HC_mix(R ; blk.40.hc_ffn_*)  ;  R = HC_combine(R, MoE(x), w)

    logits = LM_head · HC_mix(R ; blk.40.nextn.hc_head_*)     # propose le token de rang p+1
    renvoyer logits, R                                        # R devient le h de l'étape suivante
```
⚠️ La norme de `h` porte sur les **8 192** valeurs ensemble, alors que toutes les normes des hyper-connections se font par flux. Avec une norme par flux, le résultat est faux (écart relatif de 100 % sur notre essai, avec 4 flux aléatoires d'amplitudes différentes).

**Enchaînement dans llama.cpp** (`common/speculative.cpp`)
1. **Proposer** (`draft`, l. 2275) : étape 1 avec le vrai `h` du dernier token vérifié ; étape 2 avec le `R` rendu par l'étape 1, et ainsi de suite.
2. **Effacer** du cache du MTP les positions proposées (`tools/server/server-context.cpp:3941`), car elles viennent d'un `h` approché.
3. **Vérifier** : le modèle principal traite le dernier token et les k propositions.
4. **Rattraper** (`process`, l. 2128) : le MTP repasse sur ces tokens avec les **vrais** `h`, sans LM head. Le prompt entier passe aussi par là.
5. **Accepter** (`accept`, l. 2441) : garder le `h` du dernier token accepté pour le tour suivant.

**Partage de la sélection QSA entre étapes** (`index_share_for_mtp_iteration`) : l'étape 1 choisit les blocs, les suivantes reprennent ce choix.
- vLLM : possible, avec la valeur lue dans la configuration du modèle, `False` si la clé est absente. Elle est absente du `config.json` officiel ; la recette vLLM du modèle (branche `main`) l'active par option.
- SGLang : la classe de configuration la met à `True` par défaut.
- llama.cpp : non, chaque étape refait sa sélection.
- Ce réglage change les propositions, pas le texte final. Pour nous, c'est une option à mesurer en M3.2 (temps gagné contre taux d'acceptation).

| Symbole | Tenseur GGUF (`blk.40.`) | Forme |
|---|---|---|
| W_eh | `nextn.eh_proj` | [2048 × 4096], colonnes 0-2047 = W_e (`mtp.fc_embedding`), 2048-4095 = W_h (`mtp.fc_hidden`) |
| γ_e, γ_h | `nextn.enorm`, `nextn.hnorm` | [2048], [8192], déjà sous la forme 1 + w |
| mélangeur final | `nextn.hc_head_{norm,down,up}` | mêmes formes que `output_hc_*` |
| bloc | `attn_*`, `indexer.*`, `ffn_*`, `hc_*` | mêmes formes que la couche 39 |
| embedding, LM head | `token_embd`, `output` du sidecar | copies en Q4_0 : le checkpoint HF n'a qu'un exemplaire, partagé avec le modèle |

**Coût** (calculé depuis l'en-tête du sidecar Q4_0, non mesuré)
- **Lu par étape** : 351 Mo, soit ~11 % des 3,27 Go d'un token du modèle. La LM head en fait 286 Mo à elle seule.
- **VRAM** : 1,08 Go pour tout garder, soit autant que ~600 experts du modèle. L'embedding (286 Mo, une ligne lue) peut rester en RAM.
- **Cache** : 2 Ko par token pour K et V en fp16, soit 0,13 Go à 64K, plus les clés d'indexer.

**Conséquences pour notre moteur**
1. Garder `R` (32 Ko par token en fp32) pour **chaque** token vérifié, sur le GPU : on ne sait lequel servira qu'après l'acceptation.
2. Après un rejet, le MTP n'a qu'un cache à tronquer. C'est l'état du DeltaNet et du PLE, dans le modèle principal, qui demande un vrai retour arrière.
3. La précision du MTP ne joue que sur le taux d'acceptation : le Q4_0 ne touche pas à la Règle n°2.

Sources : llama.cpp `:323-335` (tenseurs), `:566-569` (`R` transmis), `:591-684` (graphe), `src/llama-model.cpp:3499-3506` (cache propre), `conversion/qwen4exp.py:190-196` (`eh_proj`) ; vLLM `mtp.py:222-260`, `:289-300`, `:321-377`, `vllm/v1/worker/gpu/spec_decode/mtp/speculator.py:31-39`, `vllm/config/speculative.py:1078` ; SGLang `qwen4_exp_mtp.py:80-122`, `configs/qwen4_exp.py:40`.

### Contrôles effectués
**Exécution** (2026-12-25) : une version naïve de ces pseudo-codes a été comparée au code HF (v5.27.1, PyTorch CPU, fp32), avec des poids aléatoires et les vraies dimensions, sauf 32 experts au lieu de 256 et un budget QSA réduit à 64 tokens.
- Écart relatif maximal ≤ 9e-7 pour HC, DeltaNet (70 tokens, têtes dans l'ordre GGUF), MoE et QSA (hors égalités).
- QSA : 3 tirages de 203 tokens. Sélection identique à HF, sauf sur 3 tokens au total, tous des égalités à 0 au seuil du top-k. HF diffère de lui-même (prefill contre token par token) sur ces mêmes 3 tokens.
- PLE : constantes recalculées depuis la configuration (`seed` 1234) égales à celles du GGUF ; 16 lignes identiques à HF sur 4 000 tokens aléatoires, dont 589 EOS ; bloc à 4e-7 près (table réduite).
- Ce contrôle porte sur les formules, pas sur les vrais poids : ce sera M1.5.

**Contre llama.cpp** (2026-12-25, #20) : le modèle entier, réécrit en NumPy depuis ces pseudo-codes, a été comparé étape par étape aux calculs de llama.cpp b13708 (processeur) sur le Qwen4 miniature (#19 : 8 couches, 16 experts, poids aléatoires en F32, 150 tokens, routage imposé).
- Écart relatif ≤ 2e-6 sur toutes les étapes des couches 0 à 2, PLE compris, et ≤ 1e-5 ensuite, sauf autour de l'attention (≤ 1e-4), où K et V sont arrondis en fp16.
- Logits : KLD moyenne **5e-12**, top-1 100 %, aucun routage différent sur 1 200. Une sélection QSA sur 300 diffère : une égalité à 0, le cas de D-032.
- MTP, sur les mêmes 150 tokens avec les vrais résidus du modèle : KLD moyenne **4,6e-12**, top-1 100 %. Étape suivante, enchaînée avec son propre résidu : 6,6e-13. Avec une norme de `h` par flux au lieu d'une seule, la KLD monte à 1,1e-5 : la fiche a la bonne version.

### Ce que llama.cpp arrondit en plus des poids
Mesuré le 2026-12-25 (b13708, #20), une multiplication à la fois, avec l'entrée exacte de llama.cpp. Avec un poids quantifié, llama.cpp arrondit aussi **le vecteur d'entrée**, et la façon dépend du processeur et du nombre de tokens par passe. Écart relatif sans tenir compte de cet arrondi : 5e-3 à 2e-2. En le reproduisant : ≤ 1e-6, sauf mention contraire.

| Poids | Processeur | CUDA, 1 token | CUDA, 150 tokens |
|---|---|---|---|
| Q8_0 | 8 bits par bloc de 32, échelle fp16 | idem | 8 bits par bloc de 32, échelle **fp32** |
| Q4_K (experts) | 8 bits par bloc de **256**, échelle fp32 | 8 bits par bloc de 32, échelle fp16 (`down` : non expliqué, reste 1e-3) | non expliqué en entier (reste 8e-4) ; échelles des poids en fp16 |
| BF16 | entrée en BF16 | pas d'arrondi | entrée en BF16 |
| F32 | pas d'arrondi | pas d'arrondi | reste 2e-4 |

- K et V sont en fp16 dans l'attention, même avec un cache en fp32.
- Notre moteur n'a pas à copier ces arrondis : ils servent la vitesse de llama.cpp et l'éloignent un peu du calcul exact.
- Conséquences pour la Règle n°2 : D-034.

**Fichiers réels**

Le 2026-12-25, de petits tenseurs F32 du GGUF ggml-org ont été comparés à ceux du checkpoint `Qwen/Qwen4-35B-A3B` (`c93e56b8`), par HTTP Range, sur les couches 0, 1 et 38 :
- écart **nul** pour `hc_{attn,ffn}_norm` = 1 + w, `output_hc_norm` = 1 + w (tenseur unique, hors couches), `ssm_norm` = w (sans + 1), `ssm_dt.bias` et `ssm_conv1d` permutés, `ffn_gate_inp`, `ffn_gate_inp_shexp` ;
- `ssm_a` = −exp(A_log) permuté : écart max 1,5e-5 (arrondi de `exp`). Sans la permutation, l'écart monte à 236, donc l'ordre des têtes est bien celui décrit.

Même contrôle pour QSA sur les couches 3 et 39 : écart nul pour `indexer.{q,k}_proj` (BF16, lignes 0-511 et 512-639 de `index_qk_proj`), `indexer.{q,k}_norm` et `attn_{q,k}_norm` = 1 + w.

Table PLE : 8 lignes du GGUF, prises dans plusieurs têtes et aux limites des 128 parts, comparées à la même ligne du checkpoint : cosinus de 0,997 à chaque fois, contre 0,2 au plus avec une ligne voisine. L'ordre des lignes est donc le bon, et l'écart est celui de l'IQ4_NL. `ple_norm_*` = 1 + w et `ple_conv1d` : écart nul.

Sidecar MTP (Q4_0) : écart **nul** avec le checkpoint actuel (`c93e56b8`, 8 décembre) pour `nextn.hnorm`, `nextn.enorm` et `nextn.hc_head_norm` = 1 + w, contre 0,05 à 0,19 avec celui du 4 décembre. Notre fichier contient donc bien le MTP **mis à jour le 7 décembre** par Qwen. `eh_proj` : cosinus de 0,998 dans l'ordre (embedding, hidden), 0,00 dans l'ordre inverse. La fusion d'entrée, exécutée avec les vrais poids, donne le même résultat que la fonction de SGLang à 1e-6 près. Le reste du bloc MTP n'a pas été exécuté : il réutilise les blocs contrôlés plus haut.

Non contrôlé de cette façon : les autres tenseurs quantifiés et les autres tenseurs BF16 (projections, experts). Leur transformation est lue dans le code du convertisseur.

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

## Comptage des paramètres
Compté le 2026-12-25 depuis les formes des 1 466 tenseurs du checkpoint HF (`c93e56b8`).

| Partie | Paramètres | Lus par token |
|---|---|---|
| Experts routés | 32,212 B | 1,007 B (8 sur 256) |
| DeltaNet | 1,012 B | 1,012 B |
| LM head | 0,509 B | 0,509 B |
| Embedding | 0,509 B | une ligne |
| Hyper-connections | 0,343 B | 0,343 B |
| Attention QSA + indexer | 0,286 B | 0,286 B |
| Expert partagé + routeurs | 0,147 B | 0,147 B |
| PLE, hors table | 0,021 B | 0,021 B |
| **Cœur** | **35,04 B** | **3,32 B** |
| Table PLE | 20,480 B | 16 lignes |
| MTP | 0,859 B | hors modèle principal |
| Vision | 0,447 B | hors périmètre |

- **3,8B actifs** (blog HF) : cœur sans les experts non routés, **embedding compté en entier** = 3,832 B, soit 0,8 % d'écart.
- **3B actifs** (fiche officielle) : le même compte **sans embedding ni LM head** donne 2,81 B, qui s'arrondit à 3. C'est notre explication : la fiche ne dit pas ce qu'elle compte.
- **2B pour le MTP** (fiche officielle) : le checkpoint n'en contient que 0,86 B. En ajoutant une copie de l'embedding et de la LM head, on trouve 1,88 B, ce que contient le GGUF MTP en BF16 (3,76 Go). Explication probable, non confirmée.
- Pour la vitesse, le chiffre utile est **3,32 B** : ce qui est vraiment lu à chaque token.

## Questions ouvertes (à résoudre en lisant le code)
Aucune pour l'instant. Toutes celles de M0.1 sont résolues dans ce fichier. Les noms exacts des tenseurs sont dans les deux tables lues dans les fichiers eux-mêmes (« Table des tenseurs du cœur » et « du sidecar MTP »), et leur rôle est donné bloc par bloc dans « Blocs : formules exactes ».

## Sources
- https://arxiv.org/abs/2412.06464 (Gated Delta Networks ; résumé lu le 2026-12-25)
- https://arxiv.org/abs/2409.19606 (Hyper-Connections, article d'origine ; résumé lu le 2026-12-25)
- https://huggingface.co/blog/qwen4
- https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json
- https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
- https://unsloth.ai/docs/models/qwen4
- https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/qwen4_exp/nvidia/mtp.py
- https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/models/qwen4_exp_mtp.py
- https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
- https://computingforgeeks.com/run-qwen4-35b-a3b-locally/
- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/43
- https://huggingface.co/gbuzhf/Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-GGUF
- https://github.com/ggml-org/llama.cpp/issues/27327
