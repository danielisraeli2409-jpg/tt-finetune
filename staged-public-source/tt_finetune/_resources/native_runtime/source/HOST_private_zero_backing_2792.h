#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <sys/mman.h>
#include <vector>

// Byte storage only. Large buffers start as private anonymous zero pages;
// writes instantiate private pages. Each backing has its own address/lifetime.
// No Tensor sharing, rounding, arithmetic, device resource or queue change.
namespace modular_HOST_private_2792 {
class Bytes {
    static constexpr size_t threshold = 1ULL << 20;
    size_t size_;
    std::vector<std::byte> small_;
    void* mapped_ = nullptr;
public:
    explicit Bytes(size_t size): size_(size) {
        if (!size || size > (16ULL << 30))
            throw std::runtime_error("HOST byte-backing bound");
        if (size < threshold) {
            small_.resize(size);
        } else {
            mapped_ = ::mmap(nullptr, size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapped_ == MAP_FAILED) {
                mapped_ = nullptr;
                throw std::runtime_error("HOST RESOURCE LIMIT: private zero backing mmap failed");
            }
        }
    }
    Bytes(const Bytes&) = delete;
    Bytes& operator=(const Bytes&) = delete;
    ~Bytes() { if (mapped_) ::munmap(mapped_, size_); }
    std::byte* data() { return mapped_ ? static_cast<std::byte*>(mapped_) : small_.data(); }
    const std::byte* data() const { return mapped_ ? static_cast<const std::byte*>(mapped_) : small_.data(); }
    size_t size() const { return size_; }
    size_t capacity() const { return mapped_ ? size_ : small_.capacity(); }
    bool private_zero_mapping() const { return mapped_ != nullptr; }
};
}
