// Enregistre les calculs intermédiaires de llama.cpp en fichiers .npy (issue #20).
//
// C'est le corrigé de la référence Python (phase 1.5) et des kernels (phase 2) : mêmes poids, mêmes
// tokens, et la valeur exacte de chaque étape. N'utilise que l'API publique (llama.h, ggml.h).
//
//   dump_tensors MODELE.gguf TOKENS.txt DOSSIER [options]
//
//   TOKENS.txt     identifiants de tokens séparés par des espaces ou des retours à la ligne
//   --match REGEX  tenseurs à enregistrer (répétable, défaut : tous). Le nom est « nom-couche », ex. hc_mixed-0
//   --list         affiche les tenseurs de la première passe, sans rien enregistrer
//   --decode K     les K derniers tokens passent un par un, après le reste en une fois (défaut : 0)
//   --ngl N        couches sur le GPU (défaut : 0, tout sur le CPU)
//   --threads N    (défaut : 4)
//   --cache-f32    cache K/V et clés de l'indexer en fp32, au lieu du fp16 par défaut : sépare l'arrondi du
//                  cache d'une vraie erreur de formule. Ce n'est plus le réglage normal de llama.cpp.
//   --mtp FICHIER  fait ensuite tourner cette tête MTP : sur tous les tokens d'un coup avec les vrais résidus
//                  du modèle, puis sur un token de plus, celui qu'elle propose, avec son propre résidu
//
// Sortie : DOSSIER/pNNN/nom-couche.K.npy, un dossier par passe. K = 0, 1… quand un nom revient plusieurs
// fois dans la passe (hc_norm-0.0 : avant le mélangeur de tokens, hc_norm-0.1 : avant le MoE).
// DOSSIER/logits.npy [n_tokens, n_vocab] et DOSSIER/tokens.npy.
// Avec --mtp : DOSSIER/mNNN/ pour ses deux passes, h.npy [n_tokens, 4 × d] (résidu du modèle avant le mélangeur
// final), mtp_logits.npy [n_tokens + 1, n_vocab] et mtp_token.npy (le token proposé).
//
// Les dimensions des .npy sont dans l'ordre de numpy, donc inversées par rapport à ggml.

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void write_npy(const fs::path & path, const char * descr, const std::vector<int64_t> & shape, const void * data, size_t nbytes) {
    std::string dims;
    for (int64_t d : shape) {
        dims += std::to_string(d) + ", ";
    }
    std::string head = "{'descr': '" + std::string(descr) + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    head.append(63 - (10 + head.size()) % 64, ' '); // le format veut un en-tête multiple de 64 octets
    head += '\n';
    const uint16_t len = (uint16_t) head.size();

    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    f.write((const char *) &len, 2);
    f.write(head.data(), (std::streamsize) head.size());
    f.write((const char *) data, (std::streamsize) nbytes);
    if (!f) {
        throw std::runtime_error("écriture impossible : " + path.string());
    }
}

struct dumper {
    fs::path                   out;
    std::vector<std::regex>    match;
    bool                       list = false;
    int                        pass = 0;
    char                       kind = 'p'; // p : modèle, m : MTP
    std::map<std::string, int> seen;    // occurrences du nom dans la passe
    std::map<std::string, int> skipped; // types non gérés
    std::string                error;
    size_t                     n_files = 0;

    bool wants(const ggml_tensor * t) const {
        if (match.empty()) {
            return true;
        }
        for (const auto & r : match) {
            if (std::regex_search(t->name, r)) {
                return true;
            }
        }
        return false;
    }

    void save(const ggml_tensor * t) {
        const int k = seen[t->name]++;
        if (list) {
            if (pass == 0) {
                printf("%-40s %-6s %-14s [%lld, %lld, %lld, %lld]\n", t->name, ggml_type_name(t->type), ggml_op_name(t->op),
                       (long long) t->ne[3], (long long) t->ne[2], (long long) t->ne[1], (long long) t->ne[0]);
            }
            return;
        }
        const char * descr = t->type == GGML_TYPE_F32 ? "<f4" : t->type == GGML_TYPE_F16 ? "<f2" : t->type == GGML_TYPE_I32 ? "<i4" : nullptr;
        if (!descr) {
            skipped[ggml_type_name(t->type)]++;
            return;
        }
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());

        // une vue peut avoir des trous ou des axes échangés : on recopie dans l'ordre des indices
        const size_t         es = ggml_type_size(t->type);
        std::vector<uint8_t> dense(ggml_nelements(t) * es);
        uint8_t *            dst = dense.data();
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                    const uint8_t * row = raw.data() + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
                    if (t->nb[0] == es) {
                        std::memcpy(dst, row, t->ne[0] * es);
                        dst += t->ne[0] * es;
                    } else {
                        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0, dst += es) {
                            std::memcpy(dst, row + i0 * t->nb[0], es);
                        }
                    }
                }
            }
        }
        std::vector<int64_t> shape;
        for (int d = ggml_n_dims(t) - 1; d >= 0; --d) {
            shape.push_back(t->ne[d]);
        }
        std::string name = t->name;
        for (char & c : name) {
            if (!std::isalnum((unsigned char) c) && !std::strchr("-_.", c)) {
                c = '_'; // « cache_k_l3 (view) » par exemple
            }
        }
        char dir[16];
        snprintf(dir, sizeof(dir), "%c%03d", kind, pass);
        fs::create_directories(out / dir);
        write_npy(out / dir / (name + "." + std::to_string(k) + ".npy"), descr, shape, dense.data(), dense.size());
        n_files++;
    }
};

// ggml appelle deux fois : « veux-tu ce tenseur ? », puis « le voici, calculé »
static bool on_tensor(ggml_tensor * t, bool ask, void * user) {
    auto & d = *(dumper *) user;
    if (ask) {
        return d.wants(t);
    }
    try {
        d.save(t);
    } catch (const std::exception & e) { // ne pas traverser le code C de ggml
        d.error = e.what();
        return false;
    }
    return true;
}

static int run(int argc, char ** argv) {
    std::vector<std::string> pos;
    dumper                   d;
    int                      n_decode = 0, ngl = 0, threads = 4;
    bool                     cache_f32 = false;
    std::string              mtp;
    for (int i = 1; i < argc; ++i) {
        const std::string a     = argv[i];
        auto              value = [&]() -> std::string {
            if (++i >= argc) {
                throw std::runtime_error("valeur manquante après " + a);
            }
            return argv[i];
        };
        if (a == "--match") {
            d.match.emplace_back(value());
        } else if (a == "--list") {
            d.list = true;
        } else if (a == "--cache-f32") {
            cache_f32 = true;
        } else if (a == "--mtp") {
            mtp = value();
        } else if (a == "--decode") {
            n_decode = std::stoi(value());
        } else if (a == "--ngl") {
            ngl = std::stoi(value());
        } else if (a == "--threads") {
            threads = std::stoi(value());
        } else if (a.rfind("--", 0) == 0) {
            throw std::runtime_error("option inconnue : " + a);
        } else {
            pos.push_back(a);
        }
    }
    if (pos.size() != 3) {
        throw std::runtime_error("usage : dump_tensors MODELE.gguf TOKENS.txt DOSSIER [--match REGEX] [--list] [--decode K] [--ngl N] [--threads N] [--cache-f32] [--mtp FICHIER]");
    }
    std::vector<llama_token> tokens;
    std::ifstream            in(pos[1]);
    for (llama_token t; in >> t;) {
        tokens.push_back(t);
    }
    const int n = (int) tokens.size();
    if (n == 0 || n_decode < 0 || n_decode > n) {
        throw std::runtime_error("aucun token lu, ou --decode plus grand que le nombre de tokens");
    }
    d.out = pos[2];
    fs::create_directories(d.out);

    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_CONT) fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers       = ngl;
    ggml_backend_dev_t no_devices[] = { nullptr };
    if (ngl == 0) {
        mp.devices = no_devices; // sinon le GPU calcule quand même une partie du prefill
    }
    auto load = [&](const std::string & path) {
        llama_model * m = llama_model_load_from_file(path.c_str(), mp);
        if (!m) {
            throw std::runtime_error("modèle illisible : " + path);
        }
        return m;
    };
    llama_model * model = load(pos[0]);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (llama_token t : tokens) {
        if (t < 0 || t >= n_vocab) {
            throw std::runtime_error("token hors du vocabulaire : " + std::to_string(t));
        }
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = (uint32_t) (n + 256) / 256 * 256; // au moins n + 1, pour le MTP
    cp.n_threads = cp.n_threads_batch = threads;
    if (cache_f32) {
        cp.type_k = cp.type_v = GGML_TYPE_F32;
    }
    cp.cb_eval           = on_tensor;
    cp.cb_eval_user_data = &d;
    auto open_context = [&](llama_model * m) {
        llama_context * c = llama_init_from_model(m, cp);
        if (!c) {
            throw std::runtime_error("contexte refusé");
        }
        // la création du contexte peut faire tourner le graphe à vide : on oublie ce qui a été vu
        d.seen.clear();
        return c;
    };
    auto check = [&](int rc) {
        if (rc != 0 || !d.error.empty()) {
            throw std::runtime_error("llama_decode a échoué (" + std::to_string(rc) + ") " + d.error);
        }
        d.pass++;
        d.seen.clear();
    };
    llama_context * ctx = open_context(model);
    char            streams[16] = "0";
    llama_model_meta_val_str(model, "qwen4exp.hyper_connection.count", streams, sizeof(streams));
    const size_t       n_h = (size_t) llama_model_n_embd(model) * std::stoi(streams);
    std::vector<float> h; // résidu de chaque token avant le mélangeur final, que lit le MTP
    if (!mtp.empty()) {
        llama_set_embeddings_nextn(ctx, true, false);
    }

    std::vector<int> passes;
    if (n > n_decode) {
        passes.push_back(n - n_decode);
    }
    passes.insert(passes.end(), n_decode, 1);

    std::vector<float> logits;
    llama_batch        batch = llama_batch_init(n, 0, 1);
    int                p0    = 0;
    for (int size : passes) {
        batch.n_tokens = size;
        for (int i = 0; i < size; ++i) {
            batch.token[i]     = tokens[p0 + i];
            batch.pos[i]       = p0 + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1;
        }
        check(llama_decode(ctx, batch));
        if (!mtp.empty()) {
            const float * r = llama_get_embeddings_nextn(ctx);
            h.insert(h.end(), r, r + (size_t) size * n_h);
        }
        const float * l = llama_get_logits(ctx);
        logits.insert(logits.end(), l, l + (size_t) size * n_vocab);
        p0 += size;
    }
    if (!mtp.empty()) {
        d.kind = 'm';
        d.pass = 0;
        mp.load_mtp        = true;
        llama_model * head = load(mtp);
        cp.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other       = ctx;
        llama_context * ctx_mtp = open_context(head);
        llama_set_embeddings_nextn(ctx_mtp, true, false);

        std::vector<float> out;
        auto               step = [&](int first, const std::vector<llama_token> & toks, const float * state) {
            llama_batch_ext * b = llama_batch_ext_init(ctx_mtp);
            for (int i = 0; i < (int) toks.size(); ++i) {
                const llama_pos p   = first + i;
                const int32_t   idx = llama_batch_ext_add_token(b, 0, toks[i]);
                if (idx < 0 || !llama_batch_ext_set_pos(b, idx, &p) || !llama_batch_ext_set_embd_state(b, idx, { state + i * n_h, 1, n_h }) ||
                    !llama_batch_ext_set_output_logits(b, idx, true)) {
                    throw std::runtime_error("entrée refusée par le MTP");
                }
            }
            check(llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, b));
            llama_batch_ext_free(b);
            const float * l = llama_get_logits(ctx_mtp);
            out.insert(out.end(), l, l + toks.size() * n_vocab);
        };
        // le token de rang p va avec le résidu du rang p-1 ; zéro avant le premier, comme common/speculative.cpp
        std::vector<float> shifted(n_h, 0.0f);
        shifted.insert(shifted.end(), h.begin(), h.end() - n_h);
        step(0, tokens, shifted.data());
        const float *            last     = out.data() + (size_t) (n - 1) * n_vocab;
        const llama_token        proposed = (llama_token) (std::max_element(last, last + n_vocab) - last);
        const float *            own      = llama_get_embeddings_nextn(ctx_mtp) + (size_t) (n - 1) * n_h;
        const std::vector<float> own_h(own, own + n_h);
        step(n, { proposed }, own_h.data());
        if (!d.list) {
            write_npy(d.out / "h.npy", "<f4", { n, (int64_t) n_h }, h.data(), h.size() * sizeof(float));
            write_npy(d.out / "mtp_logits.npy", "<f4", { n + 1, n_vocab }, out.data(), out.size() * sizeof(float));
            write_npy(d.out / "mtp_token.npy", "<i4", { 1 }, &proposed, sizeof(proposed));
        }
        llama_free(ctx_mtp);
        llama_model_free(head);
        d.pass = (int) passes.size() + 2; // pour le résumé
    }
    if (!d.list) {
        write_npy(d.out / "logits.npy", "<f4", { n, n_vocab }, logits.data(), logits.size() * sizeof(float));
        write_npy(d.out / "tokens.npy", "<i4", { n }, tokens.data(), tokens.size() * sizeof(llama_token));
        printf("%zu tenseurs enregistrés, %d passe(s), dans %s\n", d.n_files, d.pass, d.out.string().c_str());
    }
    for (const auto & [type, count] : d.skipped) {
        printf("ignorés : %d tenseurs de type %s\n", count, type.c_str());
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "ÉCHEC : %s\n", e.what());
        return 1;
    }
}
