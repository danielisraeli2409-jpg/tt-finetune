#pragma once
#include <cstdint>
#include <cstring>

// Public runtime enum values and literal IEEE representation, without narrowing
// or re-evaluating the numerical loss. All bytes remain in the saved record.
inline bool modular_loss_scalar_finite_001(const void *data, uint64_t bytes,
                                          uint64_t itemsize, uint64_t dtype) {
  if (!data) return false;
  if (dtype == 2 && bytes == 2 && itemsize == 2) {
    uint16_t word;
    std::memcpy(&word, data, sizeof(word));
    return (word & 0x7f80u) != 0x7f80u;
  }
  if (dtype == 0 && bytes == 4 && itemsize == 4) {
    uint32_t word;
    std::memcpy(&word, data, sizeof(word));
    return (word & 0x7f800000u) != 0x7f800000u;
  }
  return false;
}
