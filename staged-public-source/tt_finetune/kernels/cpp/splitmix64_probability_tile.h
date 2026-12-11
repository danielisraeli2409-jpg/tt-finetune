#pragma once
#include <cstdint>

// Exact unsigned modulo-2^64 arithmetic from dense_dropout.py. Coordinates
// refer to the COMPLETE physical consumer, not tile-local RNG streams.
static inline uint64_t canonical_splitmix64(uint64_t base, uint64_t flat) {
    uint64_t value = flat + base + 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}
