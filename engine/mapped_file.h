#pragma once

#include <cstddef>
#include <filesystem>
#include <span>

namespace a3b {

// Fichier projeté en mémoire, en lecture seule. L'ouverture ne lit rien : le système charge une page depuis
// le disque la première fois qu'on y touche.
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path);
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&&) = delete;
    ~MappedFile();

    std::span<const std::byte> bytes() const { return {data_, size_}; }

private:
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace a3b
