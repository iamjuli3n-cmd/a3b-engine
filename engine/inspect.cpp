// Ouvre un GGUF, le vérifie comme le fera le moteur, et résume son contenu.

#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <string_view>

#include "error.h"
#include "gguf.h"
#include "model.h"

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

constexpr const char* kUsage =
    "Usage : a3b-inspect FICHIER.gguf [--header-only] [--tensors] [--checksum]\n"
    "  Modèle en plusieurs morceaux : donner le premier (…-00001-of-0000N.gguf)\n"
    "  --header-only  accepte un fichier coupé après l'en-tête\n"
    "  --tensors      une ligne par tenseur : nom, type, 4 dimensions, morceau, position, octets\n"
    "  --checksum     ajoute à chaque ligne le CRC-32 des octets (lit tout le fichier)\n";

std::uint32_t crc32(const std::byte* data, std::uint64_t size) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            t[i] = i;
            for (int k = 0; k < 8; ++k) t[i] = (t[i] >> 1) ^ (t[i] & 1 ? 0xEDB88320u : 0);
        }
        return t;
    }();
    std::uint32_t c = ~0u;
    for (std::uint64_t i = 0; i < size; ++i) c = table[(c ^ std::to_integer<std::uint32_t>(data[i])) & 0xFF] ^ (c >> 8);
    return ~c;
}

void print(const std::string& line) { std::fputs((line + "\n").c_str(), stdout); }

int run(int argc, char** argv) {
    std::string path;
    bool header_only = false, tensors = false, checksum = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--header-only") header_only = true;
        else if (arg == "--tensors") tensors = true;
        else if (arg == "--checksum") tensors = checksum = true;
        else if (path.empty() && !arg.starts_with("--")) path = arg;
        else a3b::fail("argument inattendu : {}\n{}", arg, kUsage);
    }
    if (path.empty()) a3b::fail("fichier manquant\n{}", kUsage);
    if (header_only && checksum) a3b::fail("--checksum a besoin des poids : retire --header-only");

    const a3b::Gguf file(path, header_only ? a3b::Read::header_only : a3b::Read::everything);
    const bool mtp = a3b::is_mtp(file);
    const a3b::Dims dims = mtp ? a3b::load_mtp(file).dims : a3b::load_model(file).dims;

    if (tensors) {
        for (const auto& t : file.tensors()) {
            auto line = std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", t.name, a3b::info(t.type).name, t.ne[0], t.ne[1], t.ne[2], t.ne[3], t.file, t.offset, t.bytes);
            if (checksum) line += std::format("\t{:08x}", crc32(t.data, t.bytes));
            print(line);
        }
        return 0;
    }
    std::map<std::string_view, std::pair<int, std::uint64_t>> by_type;
    std::uint64_t total = 0;
    for (const auto& t : file.tensors()) {
        auto& [count, bytes] = by_type[a3b::info(t.type).name];
        ++count;
        bytes += t.bytes;
        total += t.bytes;
    }
    print(std::format("Fichier compatible : {}{}, {} tenseurs, {:.3f} Go de poids", dims.name, mtp ? " (MTP)" : "", file.tensors().size(), static_cast<double>(total) / 1e9));
    for (const auto& [type, sum] : by_type) print(std::format("  {:7} {:4} tenseurs  {:8.3f} Go", type, sum.first, static_cast<double>(sum.second) / 1e9));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ÉCHEC : %s\n", e.what());
        return 1;
    }
}
