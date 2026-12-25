# Enregistrer les calculs de llama.cpp (#20)

`dump_tensors` fait tourner un modèle avec llama.cpp et enregistre chaque étape en `.npy`. C'est le corrigé de la référence Python (phase 1.5) et des kernels (phase 2).

## Compiler
Les en-têtes doivent venir de la **même version** que les bibliothèques.
```bash
# Linux, après `tools/setup_tower.sh llama` (pas encore testé sur la tour)
L=third_party/llama.cpp ; LIB=build-llama/bin
g++ -std=c++20 -O2 -I$L/include -I$L/ggml/include tools/dump/dump_tensors.cpp \
    -L$LIB -lllama -lggml -lggml-base -Wl,-rpath,$PWD/$LIB -o $LIB/dump_tensors
```
Sous Windows (testé avec g++ 15 et les binaires officiels b13708) : remplacer les `-l` par les chemins de `llama.dll`, `ggml.dll` et `ggml-base.dll`, ajouter `-static`, et poser l'exécutable à côté des DLL.

## Utiliser
```bash
python tools/mini_model.py models/mini                      # modèle miniature, voir #19
echo "72 101 108 108 111" > tokens.txt
dump_tensors models/mini/mini-F32.gguf tokens.txt dumps/a --match '^(hc_mixed|l_last)-0$'
```
```python
R = np.load("dumps/a/p000/l_last-0.0.npy")                  # [T, 4 flux, 256]
```
- **Toujours sur le processeur** (`--ngl 0`, par défaut) pour un corrigé : l'enregistrement n'y change pas un bit. Sur CUDA, il empêche la fusion de certaines opérations et les logits changent un peu.
- `--list` affiche tous les noms ; `--decode K` fait passer les K derniers tokens un par un.
- `--mtp mtp-mini-F32.gguf` fait ensuite tourner la tête MTP. Passe `m000` : tous les tokens, avec les vrais résidus du modèle (`h.npy`). Passe `m001` : le token qu'elle propose, avec son propre résidu. Logits des deux dans `mtp_logits.npy`.
- `--cache-f32` ne concerne que l'indexer : llama.cpp reconvertit K et V en fp16 juste avant l'attention.

## Correspondance avec la fiche
`i` est la couche. Le dernier chiffre distingue les répétitions d'un même nom dans une passe. Symboles : `docs/qwen4-35b-a3b-reference.md`.

| Bloc | Fichier | Symbole de la fiche |
|---|---|---|
| HC | `hc_norm-i.{0,1}` | `n`, avant le mélangeur de tokens (0) ou avant le MoE (1) |
| | `hc_gate-i.{0,1}` | `W_up · lo`, **avant** la sigmoïde |
| | `hc_inject-i.{0,1}` | `(W_inject · n) / 4`, **avant** `2 · sigmoid` |
| | `hc_mixed-i.{0,1}` | `x` |
| | `hc_combine-i.0`, `l_last-i.0` | `R` après le mélangeur de tokens, puis en sortie de couche |
| DeltaNet | `linear_attn_qkvz-i.0` | `qkv ‖ z` |
| | `conv_output_silu-i.0` | `u` |
| | `beta_sigmoid-i.0`, `gate-i.0` | `β`, `g` |
| | `attn_output-i.0` | `o`, avant la norme (sur une couche QSA, ce nom désigne `y`) |
| | `new_state-i.0` | `S` après le dernier token, **transposé** |
| | `final_output-i.0`, `linear_attn_out-i.0` | `o` après norme et porte, puis `y` |
| QSA | `indexer_k_raw-i.0`, `indexer_k-i.0` | `k_brut`, `B` (lignes au-delà du dernier bloc : remplissage) |
| | `indexer_q-i.0`, `indexer_score-i.0` | `q`, `s` (blocs pas encore visibles : à ignorer) |
| | `indexer_top_k-i.0` | `G`, sans ordre ; ignorer les indices ≥ `n_b` |
| | `Qcur-i.0`, `Kcur-i.1`, `Vcur-i.0` | `Q` et `K` après RoPE, `V` |
| | `attn_pregate-i.0`, `attn_output-i.0` | `o`, `y` |
| MoE | `ffn_moe_probs-i.0`, `ffn_moe_topk-i.0` | `p`, `E` (par probabilité décroissante) |
| | `ffn_moe_weights_norm-i.0` | `a` |
| | `ffn_moe_out-i.0`, `ffn_shexp_gated-i.0`, `ffn_out-i.0` | `routés`, `partagé`, `y` |
| PLE | `ple_embd.0` | `e` |
| | `ple_gate-1.0`, `ple_gated_value-1.0`, `ple_conv_out-1.0` | `a`, `G`, `C` |
| MTP | `mtp_tok_embd-i.0`, `mtp_enorm-i.0`, `mtp_hnorm-i.0` | `embedding(tok)`, `e` (répété 4 fois), `a` |
| | `mtp_eh_proj-i.0`, `h_nextn-i.0` | `R` à l'entrée du bloc, puis `R` rendu |
| Sortie | `result_norm.0`, `logits.npy` | `x` final, `logits` |
