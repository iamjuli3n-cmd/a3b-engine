#include "mapped_file.h"

#include <cerrno>
#include <cstdint>
#include <utility>

#include "error.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace a3b {

// Dans les deux cas, la projection reste valable une fois le fichier refermé.
#ifdef _WIN32

MappedFile::MappedFile(const std::filesystem::path& path) {
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) fail("ouverture impossible (erreur Windows {})", GetLastError());
    LARGE_INTEGER size{};
    const bool sized = GetFileSizeEx(file, &size) != 0;
    // Un fichier vide ne peut pas être projeté : CreateFileMapping échoue.
    const HANDLE mapping = sized ? CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    const void* view = mapping ? MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) : nullptr;
    const DWORD error = GetLastError();
    if (mapping) CloseHandle(mapping);
    CloseHandle(file);
    if (!view) fail("projection en mémoire impossible (erreur Windows {})", error);
    data_ = static_cast<const std::byte*>(view);
    size_ = static_cast<std::size_t>(size.QuadPart);
}

MappedFile::~MappedFile() {
    if (data_) UnmapViewOfFile(data_);
}

#else

MappedFile::MappedFile(const std::filesystem::path& path) {
    const int file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) fail("ouverture impossible (errno {})", errno);
    struct stat info{};
    const bool regular = fstat(file, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0;
    void* view = regular ? mmap(nullptr, static_cast<std::size_t>(info.st_size), PROT_READ, MAP_PRIVATE, file, 0) : MAP_FAILED;
    const int error = errno;
    close(file);
    if (!regular) fail("ce n'est pas un fichier, ou il est vide");
    if (view == MAP_FAILED) fail("projection en mémoire impossible (errno {})", error);
    data_ = static_cast<const std::byte*>(view);
    size_ = static_cast<std::size_t>(info.st_size);
}

MappedFile::~MappedFile() {
    if (data_) munmap(const_cast<std::byte*>(data_), size_);
}

#endif

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

}  // namespace a3b
