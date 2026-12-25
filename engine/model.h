#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

#include "gguf.h"

namespace a3b {

// Dimensions de l'architecture. Le moteur n'en connaît que deux jeux, fixés à la compilation (D-025) : le
// vrai modèle, et le modèle miniature des tests (tools/mini_model.py). Tout autre fichier est refusé.
struct Dims {
    std::string_view name;
    std::int64_t layers;           // sans le bloc MTP
    std::int64_t width;            // taille d'un flux résiduel, d dans la fiche
    std::int64_t streams;          // flux des hyper-connections
    std::int64_t hc_rank;
    std::int64_t vocab;
    // Gated DeltaNet
    std::int64_t dn_key_heads, dn_value_heads, dn_head, dn_conv;
    // Qwen Sparse Attention et son indexer
    std::int64_t heads, kv_heads, head, rope;
    std::int64_t index_heads, index_head, index_top, index_block;
    // MoE
    std::int64_t experts, experts_used, expert_width, shared_width;
    // PLE
    std::int64_t ple_layer, ple_ngram, ple_heads, ple_width, ple_conv;

    // Dans chaque groupe de 4 couches, les 3 premières sont des DeltaNet et la dernière une QSA.
    bool is_attention(std::int64_t layer) const { return layer % 4 == 3; }
};

inline constexpr Dims kReal{
    .name = "Qwen4-35B-A3B", .layers = 40, .width = 2048, .streams = 4, .hc_rank = 256, .vocab = 248320,
    .dn_key_heads = 16, .dn_value_heads = 32, .dn_head = 128, .dn_conv = 4,
    .heads = 16, .kv_heads = 2, .head = 256, .rope = 64,
    .index_heads = 4, .index_head = 128, .index_top = 2048, .index_block = 4,
    .experts = 256, .experts_used = 8, .expert_width = 512, .shared_width = 512,
    .ple_layer = 1, .ple_ngram = 3, .ple_heads = 8, .ple_width = 128, .ple_conv = 4,
};
inline constexpr Dims kMini{
    .name = "miniature de test", .layers = 8, .width = 256, .streams = 4, .hc_rank = 32, .vocab = 320,
    .dn_key_heads = 4, .dn_value_heads = 8, .dn_head = 32, .dn_conv = 4,
    .heads = 4, .kv_heads = 2, .head = 64, .rope = 16,
    .index_heads = 4, .index_head = 32, .index_top = 32, .index_block = 4,
    .experts = 16, .experts_used = 4, .expert_width = 256, .shared_width = 256,
    .ple_layer = 1, .ple_ngram = 3, .ple_heads = 4, .ple_width = 32, .ple_conv = 4,
};

// Les poids, rangés par bloc. Les formules qui les utilisent : docs/qwen4-35b-a3b-reference.md.
struct HyperConnection {
    Tensor norm, down, up;  // `down` contient aussi W_inject, dans ses dernières lignes (sauf en sortie de modèle)
};
struct DeltaNet {
    Tensor qkv_gate, beta_alpha, conv, dt_bias, decay, norm, out;
};
struct Attention {
    Tensor q, k, v, out, q_norm, k_norm;
    Tensor index_q, index_k, index_q_norm, index_k_norm;
};
struct Moe {
    Tensor router, gate, up, down;  // gate, up, down : tous les experts à la suite, ne[2] = numéro d'expert
    Tensor shared_router, shared_gate, shared_up, shared_down;
};
struct PleMixer {
    Tensor key, value, norm_key, norm_query, norm_conv, conv;
};
struct Layer {
    HyperConnection hc_mixer, hc_moe;     // avant le mélangeur de tokens, avant le MoE
    std::optional<DeltaNet> deltanet;     // l'un
    std::optional<Attention> attention;   // ou l'autre
    std::optional<PleMixer> ple;
    Moe moe;
};

// Table n-gram du PLE, et les constantes de son calcul d'indices, lues dans le fichier.
struct PleTable {
    Tensor rows;
    std::vector<std::int64_t> multipliers, head_offsets, head_sizes;
    std::int64_t eos_token, image_token;
};

struct Model {
    Dims dims;
    Tensor embedding, lm_head;
    HyperConnection out;
    PleTable ple;
    std::vector<Layer> layers;
};

// Tête de décodage spéculatif, dans son propre fichier.
struct Mtp {
    Dims dims;
    Tensor embedding, lm_head;
    Tensor projection, embedding_norm, hidden_norm;
    HyperConnection out;
    Layer layer;
};

// Vérifie tout le fichier : chaque hyperparamètre, puis le nom, la forme et le type de chaque tenseur. Une
// clé ou un tenseur que le moteur ne connaît pas est aussi une erreur, car l'ignorer pourrait changer les
// sorties. L'erreur liste tout ce qui ne va pas. Le résultat pointe dans `file`, qui doit rester ouvert.
Model load_model(const Gguf& file);
Mtp load_mtp(const Gguf& file);
bool is_mtp(const Gguf& file);

}  // namespace a3b
