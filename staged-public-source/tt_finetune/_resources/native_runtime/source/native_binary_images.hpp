#pragma once

#include "tt/runtime/types.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace native_binary_images {

// Stage snapshots in one sealed backing file. Each Binary has a separate
// read-only virtual view, Binary ID and ProgramDescCache as in loadFromPath.
class Snapshots {
    struct Image {
        off_t offset;
        size_t size;
    };

    std::map<std::string, Image> images;
    int file = -1;
    off_t end_offset = 0;
    size_t stored_bytes = 0;
    bool sealed = false;

    [[noreturn]] static void fail(const char *operation) {
        const int error = errno;
        throw std::system_error(error, std::generic_category(),
                                std::string("Native HOST binary snapshot ") + operation);
    }

public:
    Snapshots() = default;
    Snapshots(const Snapshots &) = delete;
    Snapshots &operator=(const Snapshots &) = delete;
    ~Snapshots() {
        if (file >= 0) ::close(file);
    }

    void stage(const std::string &path) {
        if (sealed) throw std::logic_error("Native HOST binary snapshot was already sealed");
        if (images.count(path)) return;
        std::ifstream stream(path, std::ios::binary | std::ios::ate);
        const auto end = stream.tellg();
        if (end < 8 || end > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("Invalid Native HOST binary snapshot image size: " + path);

        if (file < 0) {
            file = ::memfd_create("tt-finetune-ttnn-images", MFD_CLOEXEC | MFD_ALLOW_SEALING);
            if (file < 0) fail("memfd_create");
        }
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0) throw std::runtime_error("Invalid Native HOST binary snapshot system page size");
        const off_t padding = (page - end_offset % page) % page;
        const auto size = static_cast<size_t>(end);
        if (end_offset > std::numeric_limits<off_t>::max() - padding - static_cast<off_t>(size))
            throw std::runtime_error("Native HOST binary snapshot exceeds the backing offset limit");
        const off_t offset = end_offset + padding;
        const off_t next_end = offset + static_cast<off_t>(size);
        if (::ftruncate(file, next_end) != 0) fail("ftruncate");

        void *buffer = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, file, offset);
        if (buffer == MAP_FAILED) fail("mmap writable");
        stream.seekg(0);
        const bool copied = bool(stream.read(static_cast<char *>(buffer), size));
        uint32_t length = 0;
        std::memcpy(&length, buffer, sizeof(length));
        if (::munmap(buffer, size) != 0) fail("munmap writable");
        if (!copied || static_cast<uint64_t>(length) + sizeof(length) != size ||
            stream.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Native HOST binary snapshot image changed length: " + path);
        images.emplace(path, Image{offset, size});
        end_offset = next_end;
        stored_bytes += size;
    }

    void seal() {
        constexpr int seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
        if (file >= 0 && ::fcntl(file, F_ADD_SEALS, seals) != 0) fail("fcntl F_ADD_SEALS");
        sealed = true;
    }

    tt::runtime::Binary load(const std::string &path) const {
        if (!sealed) throw std::logic_error("Native HOST binary snapshot must be sealed before loading");
        const auto &image = images.at(path);
        void *buffer = ::mmap(nullptr, image.size, PROT_READ, MAP_PRIVATE, file, image.offset);
        if (buffer == MAP_FAILED) fail("mmap read-only");
        auto view = std::shared_ptr<void>(buffer, [size = image.size](void *data) {
            ::munmap(data, size);
        });
        return tt::runtime::Binary(std::move(view));
    }

    size_t size() const { return images.size(); }
    size_t bytes() const { return stored_bytes; }
};
}  // namespace native_binary_images
