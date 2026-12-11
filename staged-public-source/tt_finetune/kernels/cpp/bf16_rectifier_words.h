// IEEE BF16 rectifier words and round-to-nearest-even square. No SFPU flush
// or floating packer can erase a sign/subnormal boundary in these primitives.
#pragma once
#include <cstdint>

namespace tt_finetune_bf16 {
inline uint32_t round_right_even(uint32_t value, uint32_t shift) {
    if (shift == 0) return value;
    if (shift > 16) return 0;  // finite BF16 significand product is < 2^16
    const uint32_t truncated = value >> shift;
    const uint32_t remainder = value & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    return truncated + (remainder > half || (remainder == half && (truncated & 1u)));
}

inline uint16_t relu_word(uint16_t value) {
    const uint32_t magnitude = value & 0x7fffu;
    // Actual CPU BF16 elementwise conversion canonicalizes any NaN to0xffff.
    if (magnitude > 0x7f80u) return 0xffffu;
    // Signed zero passes through unchanged.
    return (value & 0x8000u) && magnitude != 0 && magnitude <= 0x7f80u ? 0 : value;
}

inline uint16_t threshold_zero_backward_word(uint16_t value, uint16_t gradient) {
    const uint32_t magnitude = value & 0x7fffu;
    // Actual threshold backward selects +0 when value <= 0, otherwise
    // preserves the upstream gradient word, including a negative zero.
    if (magnitude <= 0x7f80u && ((value & 0x8000u) || magnitude == 0)) return 0;
    return (gradient & 0x7fffu) > 0x7f80u ? 0xffffu : gradient;
}

inline uint16_t square_word(uint16_t value) {
    const uint32_t exponent = (value >> 7) & 0xffu;
    const uint32_t fraction = value & 0x7fu;
    if (exponent == 255) return fraction ? 0xffffu : 0x7f80u;
    if (exponent == 0) return 0;  // even the largest BF16 subnormal squares to +0
    const uint32_t significand = 128u + fraction;
    const uint32_t product = significand * significand;
    // value = significand * 2^(exponent-134). The integer product has
    // exactly 15 or16 significant bits; no approximate exp/log/pow is used.
    const uint32_t leading = product >= 32768u ? 15u : 14u;
    int32_t unbiased = static_cast<int32_t>(leading + 2u * exponent) - 268;
    if (unbiased < -126) {
        const int32_t shift = 135 - 2 * static_cast<int32_t>(exponent);
        return static_cast<uint16_t>(round_right_even(product,static_cast<uint32_t>(shift)));
    }
    uint32_t mantissa = round_right_even(product,leading - 7);
    if (mantissa == 256) { mantissa = 128; ++unbiased; }
    if (unbiased > 127) return 0x7f80u;
    return static_cast<uint16_t>(((unbiased + 127) << 7) | (mantissa - 128));
}
}  // namespace tt_finetune_bf16
