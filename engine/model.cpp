#include "model.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <string>

#include "error.h"

namespace a3b {
namespace {

const std::string kArch = "qwen4exp";
constexpr double kRopeBase = 10'000'000.0;
constexpr float kNormEps = 1e-6f;

// Rassemble les problèmes au lieu de s'arrêter au premier : un fichier incompatible en a souvent plusieurs,
// et c'est leur liste qui dit de quel fichier il s'agit.
class Problems {
public:
    template <class... Args>
    void add(std::format_string<Args...> message, Args&&... args) {
        list_.push_back(std::format(message, std::forward<Args>(args)...));
    }
    void stop_if_any(std::string_view title) const {
        constexpr std::size_t shown = 10;
        if (list_.empty()) return;
        std::string text(title);
        for (std::size_t i = 0; i < std::min(shown, list_.size()); ++i) text += "\n  - " + list_[i];
        if (list_.size() > shown) text += std::format("\n  - … et {} autres", list_.size() - shown);
        throw Error(text);
    }

private:
    std::vector<std::string> list_;
};

std::string join(const std::vector<std::int64_t>& values) {
    std::string out;
    for (std::size_t i = 0; i < std::min<std::size_t>(8, values.size()); ++i) out += (i ? ", " : "") + std::to_string(values[i]);
    return "[" + out + (values.size() > 8 ? ", …]" : "]");
}

// Compare les clés « qwen4exp.* » à ce que le moteur attend.
class Hyperparameters {
public:
    Hyperparameters(const Gguf& file, Problems& problems) : file_(file), problems_(problems) {}

    void expect(const std::string& name, std::int64_t wanted) {
        check(name, [&](const std::string& key) {
            if (const auto v = file_.integer(key); v != wanted) problems_.add("{} vaut {}, attendu {}", key, v, wanted);
        });
    }
    void expect(const std::string& name, const std::vector<std::int64_t>& wanted) {
        check(name, [&](const std::string& key) {
            if (const auto v = file_.integers(key); v != wanted) problems_.add("{} vaut {}, attendu {}", key, join(v), join(wanted));
        });
    }
    void expect_real(const std::string& name, double wanted) {
        check(name, [&](const std::string& key) {
            if (const auto v = file_.real(key); v != wanted) problems_.add("{} vaut {}, attendu {}", key, v, wanted);
        });
    }
    std::int64_t read(const std::string& name) {
        std::int64_t out = 0;
        check(name, [&](const std::string& key) { out = file_.integer(key); });
        return out;
    }
    std::vector<std::int64_t> read_list(const std::string& name, std::size_t size) {
        std::vector<std::int64_t> out;
        check(name, [&](const std::string& key) {
            out = file_.integers(key);
            if (out.size() != size) problems_.add("{} a {} valeurs, {} attendues", key, out.size(), size);
        });
        out.resize(size);
        return out;
    }
    // Une clé inconnue peut changer le calcul (une variante de RoPE, par exemple).
    void refuse_unknown() {
        for (const auto key : file_.keys())
            if (key.starts_with(kArch + ".") && !seen_.contains(key)) problems_.add("{} : clé inconnue de ce moteur", key);
    }

private:
    template <class F>
    void check(const std::string& name, F&& f) {
        const std::string key = kArch + "." + name;
        seen_.insert(key);
        try {
            f(key);
        } catch (const Error& e) {  // absente, ou du mauvais genre
            problems_.add("{}", e.what());
        }
    }

    const Gguf& file_;
    Problems& problems_;
    std::set<std::string, std::less<>> seen_;
};

// Associe chaque tenseur attendu à sa place dans le modèle, en vérifiant sa forme.
class Tensors {
public:
    Tensors(const Gguf& file, Problems& problems) : problems_(problems) {
        for (const Tensor& t : file.tensors()) left_.emplace(t.name, &t);
    }

    // Matrice : `outputs` lignes de `inputs` valeurs contiguës.
    Tensor matrix(const std::string& name, std::int64_t inputs, std::int64_t outputs) { return take(name, {inputs, outputs, 1, 1}); }
    Tensor experts(const std::string& name, std::int64_t inputs, std::int64_t outputs, std::int64_t count) { return take(name, {inputs, outputs, count, 1}); }
    // Vecteur (gains, biais) : toujours en F32, les kernels le lisent directement.
    Tensor vector(const std::string& name, std::int64_t size) {
        const Tensor t = take(name, {size, 1, 1, 1});
        if (t.type != Type::F32) problems_.add("tenseur {} : type {}, F32 attendu", name, info(t.type).name);
        return t;
    }
    void refuse_unknown() {
        for (const auto& [name, tensor] : left_) problems_.add("tenseur {} : inconnu de ce moteur", name);
    }

private:
    Tensor take(const std::string& name, const Shape& wanted) {
        const auto it = left_.find(name);
        if (it == left_.end()) {
            problems_.add("tenseur {} : absent", name);
            return {};
        }
        const Tensor t = *it->second;
        left_.erase(it);
        if (t.ne != wanted) problems_.add("tenseur {} : forme {}, attendu {}", name, to_string(t.ne), to_string(wanted));
        return t;
    }

    Problems& problems_;
    std::map<std::string_view, const Tensor*, std::less<>> left_;
};

HyperConnection hyper_connection(Tensors& in, const Dims& d, const std::string& prefix, const std::string& down, std::int64_t rows) {
    const auto all = d.streams * d.width;
    return {.norm = in.vector(prefix + "norm.weight", all), .down = in.matrix(prefix + down + ".weight", all, rows), .up = in.matrix(prefix + "up.weight", d.hc_rank, all)};
}

Layer layer(Tensors& in, const Dims& d, std::int64_t index, bool attention, bool ple) {
    const std::string p = std::format("blk.{}.", index);
    const auto w = d.width;
    Layer out;
    out.hc_mixer = hyper_connection(in, d, p + "hc_attn_", "down_inject", d.hc_rank + d.streams);
    out.hc_moe = hyper_connection(in, d, p + "hc_ffn_", "down_inject", d.hc_rank + d.streams);
    if (attention) {
        out.attention = {
            .q = in.matrix(p + "attn_q.weight", w, 2 * d.heads * d.head),  // Q et sa porte
            .k = in.matrix(p + "attn_k.weight", w, d.kv_heads * d.head),
            .v = in.matrix(p + "attn_v.weight", w, d.kv_heads * d.head),
            .out = in.matrix(p + "attn_output.weight", d.heads * d.head, w),
            .q_norm = in.vector(p + "attn_q_norm.weight", d.head),
            .k_norm = in.vector(p + "attn_k_norm.weight", d.head),
            .index_q = in.matrix(p + "indexer.q_proj.weight", w, d.index_heads * d.index_head),
            .index_k = in.matrix(p + "indexer.k_proj.weight", w, d.index_head),
            .index_q_norm = in.vector(p + "indexer.q_norm.weight", d.index_head),
            .index_k_norm = in.vector(p + "indexer.k_norm.weight", d.index_head),
        };
    } else {
        const auto qkv = (2 * d.dn_key_heads + d.dn_value_heads) * d.dn_head;
        const auto values = d.dn_value_heads * d.dn_head;
        out.deltanet = {
            .qkv_gate = in.matrix(p + "attn_qkv_gate.weight", w, qkv + values),
            .beta_alpha = in.matrix(p + "ssm_beta_alpha.weight", w, 2 * d.dn_value_heads),
            .conv = in.matrix(p + "ssm_conv1d.weight", d.dn_conv, qkv),
            .dt_bias = in.vector(p + "ssm_dt.bias", d.dn_value_heads),
            .decay = in.vector(p + "ssm_a", d.dn_value_heads),
            .norm = in.vector(p + "ssm_norm.weight", d.dn_head),
            .out = in.matrix(p + "ssm_out.weight", values, w),
        };
    }
    if (ple) {
        const auto all = d.streams * w;
        out.ple = {
            .key = in.matrix(p + "ple_key.weight", w, all),
            .value = in.matrix(p + "ple_value.weight", w, w),
            .norm_key = in.vector(p + "ple_norm_key.weight", all),
            .norm_query = in.vector(p + "ple_norm_query.weight", all),
            .norm_conv = in.vector(p + "ple_norm_conv.weight", all),
            .conv = in.matrix(p + "ple_conv1d.weight", d.ple_conv, all),
        };
    }
    out.moe = {
        .router = in.matrix(p + "ffn_gate_inp.weight", w, d.experts),
        .gate = in.experts(p + "ffn_gate_exps.weight", w, d.expert_width, d.experts),
        .up = in.experts(p + "ffn_up_exps.weight", w, d.expert_width, d.experts),
        .down = in.experts(p + "ffn_down_exps.weight", d.expert_width, w, d.experts),
        .shared_router = in.vector(p + "ffn_gate_inp_shexp.weight", w),
        .shared_gate = in.matrix(p + "ffn_gate_shexp.weight", w, d.shared_width),
        .shared_up = in.matrix(p + "ffn_up_shexp.weight", w, d.shared_width),
        .shared_down = in.matrix(p + "ffn_down_shexp.weight", d.shared_width, w),
    };
    return out;
}

void check_architecture(const Gguf& file) {
    if (const auto arch = file.text("general.architecture"); arch != kArch) fail("architecture « {} » : ce moteur ne fait tourner que « {} »", arch, kArch);
}

// Le jeu de dimensions le plus proche du fichier. La comparaison complète vient ensuite.
const Dims& closest(const Gguf& file) {
    const std::string key = kArch + ".embedding_length";
    return file.has(key) && file.integer(key) == kMini.width ? kMini : kReal;
}

// Hyperparamètres communs au modèle et au MTP. `mtp` : le fichier compte un bloc de plus, le seul présent.
void check_common(Hyperparameters& hp, const Dims& d, bool mtp) {
    std::vector<std::int64_t> recurrent, ratios;
    for (std::int64_t i = 0; i < d.layers + mtp; ++i) {
        const bool attention = i == d.layers || d.is_attention(i);
        recurrent.push_back(!attention);
        ratios.push_back(attention ? d.index_block : 0);
    }
    hp.expect("block_count", d.layers + mtp);
    if (mtp) hp.expect("nextn_predict_layers", 1);
    hp.expect("embedding_length", d.width);
    hp.expect("hyper_connection.count", d.streams);
    hp.expect("hyper_connection.low_rank", d.hc_rank);
    hp.expect("full_attention_interval", 4);
    hp.expect("attention.recurrent_layers", recurrent);
    hp.expect("attention.compress_ratios", ratios);
    hp.expect("attention.head_count", d.heads);
    hp.expect("attention.head_count_kv", d.kv_heads);
    hp.expect("attention.key_length", d.head);
    hp.expect("attention.value_length", d.head);
    hp.expect("attention.indexer.head_count", d.index_heads);
    hp.expect("attention.indexer.key_length", d.index_head);
    hp.expect("attention.indexer.top_k", d.index_top);
    hp.expect_real("attention.layer_norm_rms_epsilon", kNormEps);
    hp.expect("rope.dimension_count", d.rope);
    // Trois axes de position. En texte seul, ils portent la même position, mais le découpage compte.
    const auto half = d.rope / 2, third = (half + 2) / 3;
    hp.expect("rope.dimension_sections", {third, third, half - 2 * third, 0});
    hp.expect_real("rope.freq_base", kRopeBase);
    hp.expect("ssm.conv_kernel", d.dn_conv);
    hp.expect("ssm.state_size", d.dn_head);
    hp.expect("ssm.group_count", d.dn_key_heads);
    hp.expect("ssm.time_step_rank", d.dn_value_heads);
    hp.expect("ssm.inner_size", d.dn_value_heads * d.dn_head);
    hp.expect("expert_count", d.experts);
    hp.expect("expert_used_count", d.experts_used);
    hp.expect("expert_feed_forward_length", d.expert_width);
    hp.expect("expert_shared_feed_forward_length", d.shared_width);
    hp.read("context_length");  // sans effet sur le calcul
}

PleTable read_ple(Hyperparameters& hp, const Dims& d, Problems& problems) {
    const auto heads = static_cast<std::size_t>((d.ple_ngram - 1) * d.ple_heads);
    hp.expect("ple.layers", std::vector<std::int64_t>{d.ple_layer});
    hp.expect("ple.ngram_size", d.ple_ngram);
    hp.expect("ple.heads_per_ngram", d.ple_heads);
    hp.expect("ple.conv_kernel", d.ple_conv);
    hp.expect("embedding_length_per_layer_input", d.ple_width);
    PleTable ple{
        .rows = {},
        .multipliers = hp.read_list("ple.layer_multipliers", static_cast<std::size_t>(d.ple_ngram)),
        .head_offsets = hp.read_list("ple.head_offsets", heads),
        .head_sizes = hp.read_list("ple.head_vocab_sizes", heads),
        .eos_token = hp.read("ple.eos_token_id"),
        .image_token = hp.read("ple.image_token_id"),
    };
    // Chaque tête a sa zone dans la table, juste après la précédente. Sinon, on lirait n'importe où.
    std::int64_t next = 0;
    for (std::size_t h = 0; h < heads; ++h) {
        if (ple.head_offsets[h] != next || ple.head_sizes[h] < 1 || ple.head_sizes[h] > (std::int64_t{1} << 40)) {
            problems.add("qwen4exp.ple.head_offsets et ple.head_vocab_sizes ne se suivent pas, à la tête {}", h);
            break;
        }
        next += ple.head_sizes[h];
    }
    return ple;
}

}  // namespace

bool is_mtp(const Gguf& file) { return file.has(kArch + ".nextn_predict_layers"); }

Model load_model(const Gguf& file) {
    check_architecture(file);
    if (is_mtp(file)) fail("c'est un fichier MTP, pas le modèle");
    Problems problems;
    Model m{.dims = closest(file), .embedding = {}, .lm_head = {}, .out = {}, .ple = {}, .layers = {}};
    const Dims& d = m.dims;

    Hyperparameters hp(file, problems);
    check_common(hp, d, false);
    m.ple = read_ple(hp, d, problems);
    hp.refuse_unknown();
    problems.stop_if_any("hyperparamètres incompatibles avec ce moteur :");

    Tensors in(file, problems);
    m.embedding = in.matrix("token_embd.weight", d.width, d.vocab);
    m.lm_head = in.matrix("output.weight", d.width, d.vocab);
    m.out = hyper_connection(in, d, "output_hc_", "down", d.hc_rank);
    // Le fichier complète la table jusqu'à un multiple de 512 lignes.
    const auto rows = m.ple.head_offsets.back() + m.ple.head_sizes.back();
    m.ple.rows = in.matrix("per_layer_token_embd.weight", d.ple_width, (rows + 511) / 512 * 512);
    for (std::int64_t i = 0; i < d.layers; ++i) m.layers.push_back(layer(in, d, i, d.is_attention(i), i == d.ple_layer));
    in.refuse_unknown();
    problems.stop_if_any("tenseurs incompatibles avec ce moteur :");
    return m;
}

Mtp load_mtp(const Gguf& file) {
    check_architecture(file);
    if (!is_mtp(file)) fail("ce n'est pas un fichier MTP");
    Problems problems;
    Mtp m{.dims = closest(file), .embedding = {}, .lm_head = {}, .projection = {}, .embedding_norm = {}, .hidden_norm = {}, .out = {}, .layer = {}};
    const Dims& d = m.dims;

    Hyperparameters hp(file, problems);
    check_common(hp, d, true);
    hp.refuse_unknown();
    problems.stop_if_any("hyperparamètres incompatibles avec ce moteur :");

    Tensors in(file, problems);
    const std::string p = std::format("blk.{}.nextn.", d.layers);
    m.embedding = in.matrix("token_embd.weight", d.width, d.vocab);
    m.lm_head = in.matrix("output.weight", d.width, d.vocab);
    m.projection = in.matrix(p + "eh_proj.weight", 2 * d.width, d.width);
    m.embedding_norm = in.vector(p + "enorm.weight", d.width);
    m.hidden_norm = in.vector(p + "hnorm.weight", d.streams * d.width);
    m.out = hyper_connection(in, d, p + "hc_head_", "down", d.hc_rank);
    m.layer = layer(in, d, d.layers, true, false);
    in.refuse_unknown();
    problems.stop_if_any("tenseurs incompatibles avec ce moteur :");
    return m;
}

}  // namespace a3b
