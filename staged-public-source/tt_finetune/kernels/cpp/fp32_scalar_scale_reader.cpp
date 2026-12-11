// Bit-exact finite FP32 multiply by one positive normal compile-time scalar.

#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
FORCE_INLINE uint64_t round_shift_right(uint64_t value, uint32_t shift) {
    if (shift == 0) return value;
    if (shift >= 64) return 0;
    const uint64_t truncated = value >> shift;
    const uint64_t mask = (uint64_t{1} << shift) - 1;
    const uint64_t remainder = value & mask;
    const uint64_t halfway = uint64_t{1} << (shift - 1);
    return truncated +
        (remainder > halfway ||
         (remainder == halfway && (truncated & uint64_t{1})));
}

FORCE_INLINE void normalized_significand(
    uint32_t bits, uint32_t& significand, int32_t& exponent) {
    const uint32_t encoded_exponent = (bits >> 23) & 0xffu;
    significand = bits & 0x007fffffu;
    if (encoded_exponent != 0) {
        significand |= 0x00800000u;
        exponent = static_cast<int32_t>(encoded_exponent) - 127;
        return;
    }
    exponent = -126;
    while ((significand & 0x00800000u) == 0) {
        significand <<= 1;
        --exponent;
    }
}

FORCE_INLINE uint32_t multiply_rne(uint32_t left, uint32_t right) {
    const uint32_t sign = (left ^ right) & 0x80000000u;
    const uint32_t left_exp = (left >> 23) & 0xffu;
    const uint32_t right_exp = (right >> 23) & 0xffu;
    const uint32_t left_fraction = left & 0x007fffffu;
    const uint32_t right_fraction = right & 0x007fffffu;

    if (left_exp == 0xffu || right_exp == 0xffu) {
        if ((left_exp == 0xffu && left_fraction != 0) ||
            (right_exp == 0xffu && right_fraction != 0))
            return 0x7fc00000u;
        if ((left_exp == 0 && left_fraction == 0) ||
            (right_exp == 0 && right_fraction == 0))
            return 0x7fc00000u;
        return sign | 0x7f800000u;
    }
    if ((left_exp == 0 && left_fraction == 0) ||
        (right_exp == 0 && right_fraction == 0))
        return sign;

    uint32_t left_sig, right_sig;
    int32_t left_unbiased, right_unbiased;
    normalized_significand(left, left_sig, left_unbiased);
    normalized_significand(right, right_sig, right_unbiased);
    const uint64_t product =
        static_cast<uint64_t>(left_sig) * static_cast<uint64_t>(right_sig);
    const bool high = (product & (uint64_t{1} << 47)) != 0;
    int32_t result_unbiased = left_unbiased + right_unbiased + (high ? 1 : 0);
    int32_t encoded = result_unbiased + 127;
    if (encoded >= 0xff) return sign | 0x7f800000u;

    if (encoded <= 0) {
        const int32_t subnormal_shift =
            -(left_unbiased + right_unbiased + 103);
        if (subnormal_shift >= 64) return sign;
        uint64_t fraction = round_shift_right(
            product, static_cast<uint32_t>(subnormal_shift));
        if (fraction >= 0x00800000u)
            return sign | 0x00800000u;
        return sign | static_cast<uint32_t>(fraction);
    }

    const uint32_t shift = high ? 24 : 23;
    uint64_t significand = round_shift_right(product, shift);
    if (significand == 0x01000000u) {
        significand >>= 1;
        ++encoded;
        if (encoded >= 0xff) return sign | 0x7f800000u;
    }
    return sign | (static_cast<uint32_t>(encoded) << 23) |
        (static_cast<uint32_t>(significand) & 0x007fffffu);
}

FORCE_INLINE uint32_t canonical_ttnn_multiply(uint32_t bits) {
    constexpr uint32_t scalar_bits = @SCALAR_BITS@;
    uint32_t result = multiply_rne(bits, scalar_bits);
    const uint32_t magnitude = result & 0x7fffffffu;
    const uint32_t exponent = result & 0x7f800000u;
    // Match the accepted private-L1 TTNN multiply packing boundary: every
    // finite non-zero result is one representable FP32 value toward zero.
    if (magnitude != 0 && exponent != 0x7f800000u) --result;
    return result;
}
}  // namespace

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t cb_output = get_compile_time_arg_val(1);
    constexpr uint32_t jobs = @JOBS@;
    constexpr uint32_t jobs_per_core = @JOBS_PER_CORE@;
    constexpr uint32_t cores = 110;
    constexpr uint32_t tile_bytes = 4096;
    constexpr uint32_t words_per_tile = tile_bytes / sizeof(uint32_t);
    const uint32_t node =
        get_absolute_logical_y() * 11 + get_absolute_logical_x();
    const auto source = TensorAccessor(
        TensorAccessorArgs<
            tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0, 2>(), 0>(),
        get_common_arg_val<uint32_t>(0), tile_bytes);
    CircularBuffer output(cb_output);
    for (uint32_t local = 0; local < jobs_per_core; ++local) {
        const uint32_t job = node + local * cores;
        if (job >= jobs) continue;
        output.reserve_back(1);
        const uint32_t address = output.get_write_ptr();
        noc0.async_read(
            source, CoreLocalMem<uint32_t>(address), tile_bytes,
            {.page_id = job}, {});
        noc0.async_read_barrier();
        volatile tt_l1_ptr uint32_t* words =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        for (uint32_t word = 0; word < words_per_tile; ++word)
            words[word] = canonical_ttnn_multiply(words[word]);
        output.push_back(1);
    }
}
