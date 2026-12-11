// Exact per-region BF16 square -> FP32-destination reduce -> sqrt.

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
    constexpr uint32_t jobs = @JOBS@;
    constexpr uint32_t jobs_per_layer = @JOBS_PER_LAYER@;
    constexpr uint32_t heights[jobs_per_layer] = {@HEIGHT_TILE_PATTERN@};
    constexpr uint32_t widths[jobs_per_layer] = {@WIDTH_TILE_PATTERN@};
    const uint32_t node =
        get_absolute_logical_y() * @GRID_WIDTH@ + get_absolute_logical_x();
    constexpr uint32_t cb_gradient_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_square_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sum_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_norm_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_exponent_id = get_compile_time_arg_val(5);
#if @STAGED_REDUCTION@
    constexpr uint32_t cb_row_sum_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_h_scaler_id = get_compile_time_arg_val(7);
#endif
    CircularBuffer gradient(cb_gradient_id), square(cb_square_id);
    CircularBuffer sum(cb_sum_id), norm(cb_norm_id), exponent(cb_exponent_id);
    compute_kernel_hw_startup(
        cb_gradient_id, cb_gradient_id, cb_square_id);

    for (uint32_t job = node; job < jobs; job += @CORE_COUNT@) {
        const uint32_t local_job = job % jobs_per_layer;
        const uint32_t height_tiles = heights[local_job];
        const uint32_t width_tiles = widths[local_job];
        const uint32_t pages = height_tiles * width_tiles;
        auto produce_squares = [&](uint32_t count) {
#if @STAGED_REDUCTION@
        // The preceding H pass unpacked FP32. Do not claim that BF16 was
        // already configured via a same-format short reconfiguration.
        unary_op_init_common(cb_gradient_id, cb_square_id);
#endif
        pack_reconfig_data_format(cb_square_id);
        for (uint32_t page = 0; page < count; ++page) {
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
            // TTNN pow_scalar dispatches integer exponents 0..3 to its
            // iterative kernel, not the floating-exponent polynomial.
            reference_bf16_square_tile(0);
#else
            power_tile(0, 0x40000000u);
#endif
#endif
            tile_regs_commit();
            gradient.pop_front(1);
            tile_regs_wait();
            pack_tile<true>(0, cb_square_id, 0);
            tile_regs_release();
            square.push_back(1);
        }
        };

#if @STAGED_REDUCTION@
        if (pages > 1) {
            // TTNN's multi-tile HW sum is W -> FP32 row sums -> H -> BF16.
            // Produce/reduce a tile-row at a time, never buffer all squares.
            for (uint32_t row = 0; row < height_tiles; ++row) {
                produce_squares(width_tiles);
                compute_kernel_lib::reduce<
                    PoolType::SUM, ReduceDim::REDUCE_ROW,
                    cb_square_id, cb_scaler_id, cb_row_sum_id,
                    compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
                    compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Fast>(
                        compute_kernel_lib::ReduceInputBlockShape::of(1, width_tiles, 1),
                        compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
                        compute_kernel_lib::NoAccumulation{}, compute_kernel_lib::NoOp{});
            }
            // TTNN's H stage uses an FP32 scaler alongside its FP32 input.
            // Convert the retained unit scaler locally instead of changing
            // the public scalar tensor or assuming mixed-format GMPOOL math.
            CircularBuffer h_scaler(cb_h_scaler_id);
            h_scaler.reserve_back(1);
            unary_op_init_common(cb_scaler_id, cb_h_scaler_id);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_scaler_id);
            copy_tile(cb_scaler_id, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_h_scaler_id, 0);
            tile_regs_release();
            h_scaler.push_back(1);
            compute_kernel_lib::reduce<
                PoolType::SUM, ReduceDim::REDUCE_COL,
                cb_row_sum_id, cb_h_scaler_id, cb_sum_id,
                compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
                compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ReduceFp32Mode::Fast>(
                    compute_kernel_lib::ReduceInputBlockShape::of(height_tiles, 1, 1),
                    compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
                    compute_kernel_lib::NoAccumulation{}, compute_kernel_lib::NoOp{});
            h_scaler.pop_front(1);
        } else {
#endif
        produce_squares(pages);

        compute_kernel_lib::reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_SCALAR,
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
#if @STAGED_REDUCTION@
        }
#endif

        sum.wait_front(1);
        exponent.wait_front(1);
        norm.reserve_back(1);
#if @STAGED_REDUCTION@
        unary_op_init_common(cb_sum_id, cb_norm_id);
#endif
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

        CircularBuffer scaler(cb_scaler_id);
        scaler.pop_front(1);
    }
}
