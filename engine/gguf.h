#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mapped_file.h"

namespace a3b {

// Types de poids présents dans nos fichiers. Les numéros sont ceux de ggml (ggml/include/ggml.h).
enum class Type : std::uint32_t { F32 = 0, Q4_0 = 2, Q8_0 = 8, Q4_K = 12, IQ4_NL = 20, BF16 = 30 };

// Un tenseur quantifié est une suite de blocs : `block` valeurs voisines rangées dans `bytes` octets.
struct TypeInfo {
    std::string_view name;
    std::int64_t block;
    std::int64_t bytes;
};
const TypeInfo* find_type(std::uint32_t id);  // nullptr si le moteur ne gère pas ce type
const TypeInfo& info(Type type);

// Dimensions dans l'ordre de ggml : ne[0] est la dimension contiguë. Toujours 4, complétées par des 1,
// car certains fichiers écrivent ces 1 et d'autres non.
using Shape = std::array<std::int64_t, 4>;
std::string to_string(const Shape& shape);  // « 2048 × 512 »

struct Tensor {
    std::string_view name;
    Type type{};
    Shape ne{};
    std::size_t file = 0;      // numéro du morceau, si le modèle est découpé en plusieurs fichiers
    std::uint64_t offset = 0;  // position dans ce fichier
    std::uint64_t bytes = 0;
    const std::byte* data = nullptr;  // nullptr si seul l'en-tête a été lu
};

enum class Read { everything, header_only };

// Un GGUF ouvert : ses clés et ses tenseurs. Les noms, les textes et les poids pointent dans le fichier
// projeté : ils ne vivent pas plus longtemps que cet objet.
// Le vrai modèle est découpé en « …-00001-of-00003.gguf », etc. : on ouvre le premier morceau, les autres
// suivent. `header_only` accepte des fichiers coupés après l'en-tête.
class Gguf {
public:
    explicit Gguf(const std::filesystem::path& path, Read read = Read::everything);

    const std::vector<Tensor>& tensors() const { return tensors_; }

    bool has(std::string_view key) const { return values_.contains(key); }
    std::vector<std::string_view> keys() const;

    // Lecture d'une clé. Erreur si elle manque ou n'a pas le bon genre.
    std::string_view text(std::string_view key) const;
    double real(std::string_view key) const;
    std::int64_t integer(std::string_view key) const;                // tous les types entiers
    std::vector<std::int64_t> integers(std::string_view key) const;  // tableau d'entiers ou de booléens

private:
    struct Value {
        std::uint32_t type;
        bool array;
        std::uint64_t count;
        std::span<const std::byte> raw;
    };
    using Values = std::map<std::string_view, Value>;

    Values read_file(const std::filesystem::path& path, Read read);  // ajoute aussi ses tenseurs
    static const Value& at(const Values& values, std::string_view key);
    static std::int64_t integer(const Values& values, std::string_view key);

    std::vector<MappedFile> files_;
    Values values_;
    std::vector<Tensor> tensors_;
};

}  // namespace a3b
