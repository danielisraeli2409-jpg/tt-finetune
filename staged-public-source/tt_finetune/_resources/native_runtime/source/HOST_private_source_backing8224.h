#pragma once
#include "HOST_private_zero_backing_2792.h"
#include <fcntl.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>

// Retain the proven anonymous-zero backing for all generated values. Literal
// original HOST segments may instead use distinct writable MAP_PRIVATE views.
// No Tensor alias/readonly credit: each creator keeps an independent COW owner.
namespace native_HOST_private_source8224 {
class Source {
    int fd_ = -1;
    uint64_t bytes_ = 0;
public:
    explicit Source(const char* path) {
        fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("HOST source open failed");
        struct stat value{};
        if (::fstat(fd_, &value) || !S_ISREG(value.st_mode) || value.st_size < 0) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("HOST source must be a regular completed file");
        }
        bytes_ = static_cast<uint64_t>(value.st_size);
    }
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;
    ~Source() { if (fd_ >= 0) ::close(fd_); }
    int fd() const { return fd_; }
    uint64_t size() const { return bytes_; }
};

class Bytes : public modular_HOST_private_2792::Bytes {
    std::shared_ptr<Source> source_;
    void* source_mapping_ = nullptr;
    size_t mapping_bytes_ = 0, delta_ = 0;
public:
    explicit Bytes(size_t count) : modular_HOST_private_2792::Bytes(count) {}
    Bytes(const Bytes&) = delete;
    Bytes& operator=(const Bytes&) = delete;
    ~Bytes() { if (source_mapping_) ::munmap(source_mapping_, mapping_bytes_); }
    bool bind_original_source(const std::shared_ptr<Source>& source, uint64_t offset) {
        if (source_mapping_) throw std::runtime_error("HOST source rebound");
        if (!source || offset > source->size() || size() > source->size()-offset)
            throw std::runtime_error("HOST source segment outside original file");
        // Small/unaligned segments keep the identical previous copy path.
        if (size() < (1ULL<<20) || offset % 64) return false;
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0) throw std::runtime_error("HOST source page size unavailable");
        const auto base = offset / uint64_t(page) * uint64_t(page);
        delta_ = static_cast<size_t>(offset-base);
        if (size() > SIZE_MAX-delta_) throw std::runtime_error("HOST mapping overflow");
        mapping_bytes_ = size()+delta_;
        void* mapped = ::mmap(nullptr, mapping_bytes_, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE, source->fd(), static_cast<off_t>(base));
        if (mapped == MAP_FAILED) {
            mapping_bytes_ = delta_ = 0;
            throw std::runtime_error("HOST RESOURCE LIMIT: private source mapping failed");
        }
        source_ = source;
        source_mapping_ = mapped;
        return true;
    }
    std::byte* data() {
        return source_mapping_ ? static_cast<std::byte*>(source_mapping_)+delta_
                               : modular_HOST_private_2792::Bytes::data();
    }
    const std::byte* data() const {
        return source_mapping_ ? static_cast<const std::byte*>(source_mapping_)+delta_
                               : modular_HOST_private_2792::Bytes::data();
    }
    bool private_source_mapping() const { return source_mapping_ != nullptr; }
    bool private_zero_mapping() const {
        return !source_mapping_ && modular_HOST_private_2792::Bytes::private_zero_mapping();
    }
};
}
