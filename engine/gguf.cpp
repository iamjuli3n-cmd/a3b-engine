#include "gguf.h"

#include <bit>
#include <cstring>
#include <limits>
#include <set>

#include "error.h"

namespace a3b {
namespace {

static_assert(std::endian::native == std::endian::little, "le GGUF est lu tel quel, en petit-boutiste");

constexpr std::uint32_t kVersion = 3;
constexpr std::uint64_t kDefaultAlignment = 32;
constexpr std::uint64_t kMaxBytes = std::uint64_t{1} << 62;  // en dessous, aucune addition de positions ne déborde

// Types des clés (ggml/include/gguf.h).
enum : std::uint32_t { kU8, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kString, kArray, kU64, kI64, kF64 };

std::uint64_t fixed_size(std::uint32_t type) {  // 0 : taille variable ou type inconnu
    switch (type) {
        case kU8: case kI8: case kBool: return 1;
        case kU16: case kI16: return 2;
        case kU32: case kI32: case kF32: return 4;
        case kU64: case kI64: case kF64: return 8;
        default: return 0;
    }
}

template <class T>
T load(const std::byte* p) {  // memcpy : rien n'est aligné dans l'en-tête
    T value;
    std::memcpy(&value, p, sizeof(T));
    return value;
}

// Lecture de l'en-tête, du début à la fin. Aucune taille lue dans le fichier n'est crue sur parole.
class Cursor {
public:
    explicit Cursor(std::span<const std::byte> bytes) : bytes_(bytes) {}

    std::uint64_t position() const { return position_; }

    std::span<const std::byte> take(std::uint64_t n) {
        if (n > bytes_.size() - position_) fail("en-tête coupé ou abîmé : {} octets demandés à la position {}", n, position_);
        const auto out = bytes_.subspan(position_, n);
        position_ += n;
        return out;
    }
    template <class T>
    T read() {
        return load<T>(take(sizeof(T)).data());
    }
    std::string_view string() {
        const auto raw = take(read<std::uint64_t>());
        return {reinterpret_cast<const char*>(raw.data()), raw.size()};
    }

private:
    std::span<const std::byte> bytes_;
    std::uint64_t position_ = 0;
};

// a × b, ou une erreur si le résultat ne tient pas dans un entier signé.
std::uint64_t multiply(std::uint64_t a, std::uint64_t b, std::string_view name) {
    constexpr std::uint64_t limit = std::numeric_limits<std::int64_t>::max();
    if (b != 0 && a > limit / b) fail("tenseur {} : dimensions absurdes", name);
    return a * b;
}

std::int64_t to_integer(std::uint32_t type, const std::byte* p, std::string_view key) {
    switch (type) {
        case kU8: case kBool: return load<std::uint8_t>(p);
        case kI8: return load<std::int8_t>(p);
        case kU16: return load<std::uint16_t>(p);
        case kI16: return load<std::int16_t>(p);
        case kU32: return load<std::uint32_t>(p);
        case kI32: return load<std::int32_t>(p);
        case kI64: return load<std::int64_t>(p);
        case kU64:
            if (const auto v = load<std::uint64_t>(p); v <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return static_cast<std::int64_t>(v);
            fail("clé {} : valeur trop grande", key);
        default: fail("clé {} : un entier était attendu", key);
    }
}

std::string utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

Tensor read_tensor(Cursor& in) {
    Tensor t;
    t.name = in.string();
    const auto dimensions = in.read<std::uint32_t>();
    if (dimensions < 1 || dimensions > t.ne.size()) fail("tenseur {} : {} dimensions, 1 à 4 attendues", t.name, dimensions);
    t.ne.fill(1);
    for (std::uint32_t i = 0; i < dimensions; ++i) {
        t.ne[i] = in.read<std::int64_t>();
        if (t.ne[i] < 1) fail("tenseur {} : dimension {}", t.name, t.ne[i]);
    }
    const auto id = in.read<std::uint32_t>();
    const TypeInfo* type = find_type(id);
    if (!type) fail("tenseur {} : type de poids n° {} non géré par ce moteur", t.name, id);
    if (t.ne[0] % type->block != 0) fail("tenseur {} : lignes de {} valeurs, multiple de {} attendu en {}", t.name, t.ne[0], type->block, type->name);
    t.type = static_cast<Type>(id);
    t.bytes = multiply(static_cast<std::uint64_t>(t.ne[0] / type->block), static_cast<std::uint64_t>(type->bytes), t.name);
    for (std::size_t i = 1; i < t.ne.size(); ++i) t.bytes = multiply(t.bytes, static_cast<std::uint64_t>(t.ne[i]), t.name);
    t.offset = in.read<std::uint64_t>();  // depuis le début des poids, pour l'instant
    return t;
}

}  // namespace

const TypeInfo* find_type(std::uint32_t id) {
    static constexpr TypeInfo f32{"F32", 1, 4}, bf16{"BF16", 1, 2}, q8_0{"Q8_0", 32, 34}, q4_0{"Q4_0", 32, 18}, q4_k{"Q4_K", 256, 144}, iq4_nl{"IQ4_NL", 32, 18};
    switch (static_cast<Type>(id)) {
        case Type::F32: return &f32;
        case Type::BF16: return &bf16;
        case Type::Q8_0: return &q8_0;
        case Type::Q4_0: return &q4_0;
        case Type::Q4_K: return &q4_k;
        case Type::IQ4_NL: return &iq4_nl;
    }
    return nullptr;
}

const TypeInfo& info(Type type) { return *find_type(static_cast<std::uint32_t>(type)); }

std::string to_string(const Shape& shape) {
    std::size_t n = shape.size();
    while (n > 1 && shape[n - 1] == 1) --n;
    std::string out = std::to_string(shape[0]);
    for (std::size_t i = 1; i < n; ++i) out += " × " + std::to_string(shape[i]);
    return out;
}

Gguf::Gguf(const std::filesystem::path& path, Read read) {
    const auto open = [&](const std::filesystem::path& part) {
        try {
            return read_file(part, read);
        } catch (const Error& e) {
            fail("{} : {}", utf8(part.filename()), e.what());
        }
    };
    values_ = open(path);

    if (const auto count = has("split.count") ? integer("split.count") : 1; count > 1) {
        const auto suffix = [&](std::int64_t i) { return std::format("-{:05}-of-{:05}.gguf", i + 1, count); };
        std::string name = utf8(path.filename());
        if (integer("split.no") != 0 || !name.ends_with(suffix(0))) fail("modèle en {} morceaux : ouvre le premier, « …{} »", count, suffix(0));
        name.resize(name.size() - suffix(0).size());
        for (std::int64_t i = 1; i < count; ++i) {
            const std::string part = name + suffix(i);
            const Values values = open(path.parent_path() / std::u8string(part.begin(), part.end()));
            if (integer(values, "split.no") != i || integer(values, "split.count") != count) fail("{} : ce n'est pas le morceau {} sur {}", part, i + 1, count);
        }
        if (const auto total = integer("split.tensors.count"); total != static_cast<std::int64_t>(tensors_.size())) fail("{} tenseurs dans les {} morceaux, {} annoncés", tensors_.size(), count, total);
    }

    std::set<std::string_view> names;
    for (const Tensor& t : tensors_)
        if (!names.insert(t.name).second) fail("tenseur {} présent deux fois", t.name);
}

Gguf::Values Gguf::read_file(const std::filesystem::path& path, Read read) {
    const std::size_t file = files_.size();
    const auto bytes = files_.emplace_back(path).bytes();
    Cursor in(bytes);
    if (const auto magic = in.take(4); std::memcmp(magic.data(), "GGUF", 4) != 0) fail("ce n'est pas un fichier GGUF");
    if (const auto version = in.read<std::uint32_t>(); version != kVersion) fail("GGUF version {}, version {} attendue", version, kVersion);
    const auto tensor_count = in.read<std::uint64_t>();
    const auto key_count = in.read<std::uint64_t>();

    Values values;
    for (std::uint64_t i = 0; i < key_count; ++i) {
        const auto key = in.string();
        Value v{in.read<std::uint32_t>(), false, 1, {}};
        if (v.type == kArray) {
            const auto element = in.read<std::uint32_t>();
            v = {element, true, in.read<std::uint64_t>(), {}};
        }
        if (const auto size = fixed_size(v.type)) {
            if (v.count > bytes.size() / size) fail("clé {} : tableau de {} éléments, plus grand que le fichier", key, v.count);
            v.raw = in.take(v.count * size);
        } else if (v.type == kString) {
            const auto start = in.position();
            for (std::uint64_t k = 0; k < v.count; ++k) in.string();
            v.raw = bytes.subspan(start, in.position() - start);
        } else {
            fail("clé {} : type n° {} inconnu", key, v.type);
        }
        if (!values.emplace(key, v).second) fail("clé {} présente deux fois", key);
    }

    std::uint64_t alignment = kDefaultAlignment;
    if (values.contains("general.alignment")) alignment = static_cast<std::uint64_t>(integer(values, "general.alignment"));
    if (!std::has_single_bit(alignment) || alignment > (1u << 20)) fail("alignement de {} octets : puissance de 2 attendue", alignment);
    const auto align = [&](std::uint64_t n) { return (n + alignment - 1) & ~(alignment - 1); };

    const std::size_t first = tensors_.size();
    std::uint64_t expected = 0;  // les poids se suivent, dans l'ordre de l'en-tête
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        Tensor& t = tensors_.emplace_back(read_tensor(in));
        t.file = file;
        if (t.offset != expected) fail("tenseur {} : position {}, attendue {}", t.name, t.offset, expected);
        if (t.offset > kMaxBytes || t.bytes > kMaxBytes - t.offset) fail("tenseur {} : dimensions absurdes", t.name);
        expected = align(t.offset + t.bytes);
    }

    const auto start = align(in.position());
    for (std::size_t i = first; i < tensors_.size(); ++i) {
        Tensor& t = tensors_[i];
        t.offset += start;
        if (read == Read::header_only) continue;
        if (t.offset > bytes.size() || t.bytes > bytes.size() - t.offset) fail("fichier incomplet : le tenseur {} dépasse la fin (téléchargement interrompu ?)", t.name);
        t.data = bytes.data() + t.offset;
    }
    return values;
}

std::vector<std::string_view> Gguf::keys() const {
    std::vector<std::string_view> out;
    for (const auto& [key, value] : values_) out.push_back(key);
    return out;
}

const Gguf::Value& Gguf::at(const Values& values, std::string_view key) {
    const auto it = values.find(key);
    if (it == values.end()) fail("clé {} absente", key);
    return it->second;
}

std::string_view Gguf::text(std::string_view key) const {
    const Value& v = at(values_, key);
    if (v.type != kString || v.array) fail("clé {} : un texte était attendu", key);
    return Cursor(v.raw).string();
}

double Gguf::real(std::string_view key) const {
    const Value& v = at(values_, key);
    if (v.array || (v.type != kF32 && v.type != kF64)) fail("clé {} : un nombre à virgule était attendu", key);
    return v.type == kF32 ? load<float>(v.raw.data()) : load<double>(v.raw.data());
}

std::int64_t Gguf::integer(std::string_view key) const { return integer(values_, key); }

std::int64_t Gguf::integer(const Values& values, std::string_view key) {
    const Value& v = at(values, key);
    if (v.array || v.type == kBool) fail("clé {} : un entier était attendu", key);
    return to_integer(v.type, v.raw.data(), key);
}

std::vector<std::int64_t> Gguf::integers(std::string_view key) const {
    const Value& v = at(values_, key);
    if (!v.array) fail("clé {} : un tableau était attendu", key);
    const auto size = fixed_size(v.type);
    std::vector<std::int64_t> out(v.count);
    for (std::uint64_t i = 0; i < v.count; ++i) out[i] = to_integer(v.type, v.raw.data() + i * size, key);
    return out;
}

}  // namespace a3b
