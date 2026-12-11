// Exact StableHLO BF16 multiply -> HW reduce -> sqrt for one logical tensor.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

#if @SCALAR_POWER_CONTRACT@
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int Iterations>
inline void calculate_reference_bf16_square() {
    for (int i = 0; i < Iterations; ++i) {
        sfpi::vFloat value = sfpi::dst_reg[0];
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(value * value);
        // Match the BF16 unary destination/pack boundary before FP32 sum.
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits & 0xffff0000u);
        sfpi::dst_reg++;
    }
}
}
#endif
ALWI void reference_bf16_square_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_reference_bf16_square,
        (8), idst, VectorMode::RC));
}
// Keep the FP32 reduction/register layout, but select the same SFPU power
// polynomial as TTNN's BF16 unary operation (not its FP32 polynomial).
ALWI void reference_bf16_power_tile(uint32_t idst, uint32_t exponent) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_power,
        (APPROX, false, 8), idst, VectorMode::RC, exponent));
}
#endif

#if @BF16_ROUNDING_CONTRACT@
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int Iterations>
inline void calculate_reference_square_rne() {
    for (int i = 0; i < Iterations; ++i) {
        sfpi::vFloat value = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = float32_to_bf16_rne(value * value);
        sfpi::dst_reg++;
    }
}
}
#endif
ALWI void reference_square_rne_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_reference_square_rne,
        (8), idst, VectorMode::RC));
}
ALWI void reference_sqrt_rne_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt,
        (APPROX, 8, false, false), idst, VectorMode::RC));
}
#endif

void kernel_main() {
    constexpr uint32_t cb_gradient_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_square_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sum_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_norm_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_exponent_id = get_compile_time_arg_val(6);
    constexpr uint32_t height_tiles = @HEIGHT_TILES@;
    constexpr uint32_t width_tiles = @WIDTH_TILES@;
    constexpr uint32_t pages = height_tiles * width_tiles;

    CircularBuffer gradient(cb_gradient_id), square(cb_square_id);
    CircularBuffer sum(cb_sum_id), norm(cb_norm_id), exponent(cb_exponent_id);
    compute_kernel_hw_startup(
        cb_gradient_id, cb_gradient_id, cb_square_id);

    for (uint32_t page = 0; page < pages; ++page) {
        gradient.wait_front(1);
        square.reserve_back(1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(
            cb_gradient_id, cb_gradient_id);
        copy_tile(cb_gradient_id, 0, 0);
#if @MULTIPLY_SQRT_CONTRACT@
#if @BF16_ROUNDING_CONTRACT@
        reference_square_rne_tile(0);
#else
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
#endif
#else
        abs_tile_init();
        abs_tile(0);
        power_tile_init();
#if @SCALAR_POWER_CONTRACT@
        reference_bf16_square_tile(0);
#else
        power_tile(0, 0x40000000u);  // BF16 StableHLO power exponent 2.0
#endif
#endif
        tile_regs_commit();
        gradient.pop_front(1);
        tile_regs_wait();
        pack_tile<true>(0, cb_square_id, 0);
        tile_regs_release();
        square.push_back(1);
    }

    compute_kernel_lib::reduce<
        PoolType::SUM,
        ReduceDim::@REDUCE_DIM@,
        cb_square_id,
        cb_scaler_id,
        cb_sum_id,
        compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT,
        ReduceFp32Mode::Fast>(
            compute_kernel_lib::ReduceInputBlockShape::of(
                height_tiles, width_tiles, 1),
            compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
            compute_kernel_lib::NoAccumulation{},
            compute_kernel_lib::NoOp{});

    sum.wait_front(1);
    exponent.wait_front(1);
    norm.reserve_back(1);
    pack_reconfig_data_format(cb_norm_id);
    tile_regs_acquire();
    copy_tile_to_dst_init_short_with_dt(cb_sum_id, cb_exponent_id);
    copy_tile(cb_sum_id, 0, 0);
    copy_tile(cb_exponent_id, 0, 1);
#if @APPLY_SQRT@
#if @MULTIPLY_SQRT_CONTRACT@
    sqrt_tile_init();
#if @BF16_ROUNDING_CONTRACT@
    reference_sqrt_rne_tile(0);
#else
    sqrt_tile(0);
#endif
#elif @SCALAR_POWER_CONTRACT@
    power_tile_init();
    reference_bf16_power_tile(0, 0x3f000000u);
#else
    power_binary_tile_init();
    power_binary_tile(0, 1, 0);
#endif
#endif
    tile_regs_commit();
    sum.pop_front(1);
    exponent.pop_front(1);
    tile_regs_wait();
    pack_tile<true>(0, cb_norm_id, 0);
    tile_regs_release();
    norm.push_back(1);

    // The reduce helper deliberately retains its reusable scaler tile.
    CircularBuffer scaler(cb_scaler_id);
    scaler.pop_front(1);
}
