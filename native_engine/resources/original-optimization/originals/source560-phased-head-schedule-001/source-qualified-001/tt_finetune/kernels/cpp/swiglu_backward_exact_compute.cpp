// Exact compiled-graph SwiGLU backward for product = silu(gate) * up.
//
// The whole-model TT-XLA graph keeps the SiLU decomposition in FP32:
//
//   gate_f32 = convert(gate_bf16)
//   sigmoid_f32 = logistic(gate_f32)
//   silu_bf16 = convert(gate_f32 * sigmoid_f32)
//   dUp_bf16 = dProduct_bf16 * silu_bf16
//
// and lowers silu_backward as:
//
//   pre_bf16 = dProduct_bf16 * up_bf16
//   pre_f32 = convert(pre_bf16)
//   dGate_bf16 = convert(
//       pre_f32 * sigmoid_f32
//       + ((pre_f32 * gate_f32) * (1 - sigmoid_f32)) * sigmoid_f32)
//
// Every FP32 value below is stored in a private Float32 circular buffer. The
// buffers reproduce the graph's observable arithmetic/rounding boundaries
// without publishing any intermediate PJRT tensor.

#define FP32_DEST_ACC_EN 1

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "tools/profiler/kernel_profiler.hpp"

namespace {

constexpr uint32_t cb_dproduct = 0;       // BF16
constexpr uint32_t cb_gate = 1;           // BF16
constexpr uint32_t cb_up = 2;             // BF16
constexpr uint32_t cb_pre_bf16 = 3;       // BF16
constexpr uint32_t cb_gate_f32 = 4;        // FP32
constexpr uint32_t cb_sigmoid_f32 = 5;     // FP32
constexpr uint32_t cb_silu_f32 = 6;        // FP32
constexpr uint32_t cb_silu_bf16 = 7;       // BF16
constexpr uint32_t cb_pre_f32 = 8;         // FP32
constexpr uint32_t cb_one_f32 = 9;         // FP32
constexpr uint32_t cb_one_minus_f32 = 10;  // FP32
constexpr uint32_t cb_term1_f32 = 11;      // FP32
constexpr uint32_t cb_term2a_f32 = 12;     // FP32
constexpr uint32_t cb_term2b_f32 = 13;     // FP32
constexpr uint32_t cb_term2c_f32 = 14;     // FP32
constexpr uint32_t cb_sum_f32 = 15;        // FP32
constexpr uint32_t cb_dgate = 16;          // BF16
constexpr uint32_t cb_dup = 17;            // BF16

ALWI void multiply_one(
    uint32_t lhs_id,
    uint32_t rhs_id,
    uint32_t output_id,
    bool lhs_ready,
    bool rhs_ready
) {
    CircularBuffer lhs(lhs_id), rhs(rhs_id), output(output_id);
    if (!lhs_ready) lhs.wait_front(1);
    if (!rhs_ready) rhs.wait_front(1);
    output.reserve_back(1);
    unary_op_init_common(lhs_id, output_id);
    mul_binary_tile_init();
    tile_regs_acquire();
    copy_tile_to_dst_init_short_with_dt(rhs_id, lhs_id);
    copy_tile(lhs_id, 0, 0);
    copy_tile_to_dst_init_short_with_dt(lhs_id, rhs_id);
    copy_tile(rhs_id, 0, 1);
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile<true>(0, output_id, 0);
    tile_regs_release();
    output.push_back(1);
}

ALWI void add_one(
    uint32_t lhs_id,
    uint32_t rhs_id,
    uint32_t output_id,
    bool lhs_ready,
    bool rhs_ready
) {
    CircularBuffer lhs(lhs_id), rhs(rhs_id), output(output_id);
    if (!lhs_ready) lhs.wait_front(1);
    if (!rhs_ready) rhs.wait_front(1);
    output.reserve_back(1);
    binary_op_init_common(lhs_id, rhs_id, output_id);
    add_tiles_init(lhs_id, rhs_id);
    tile_regs_acquire();
    add_tiles(lhs_id, rhs_id, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile<true>(0, output_id, 0);
    tile_regs_release();
    output.push_back(1);
}

ALWI void subtract_one(
    uint32_t lhs_id,
    uint32_t rhs_id,
    uint32_t output_id,
    bool lhs_ready,
    bool rhs_ready
) {
    CircularBuffer lhs(lhs_id), rhs(rhs_id), output(output_id);
    if (!lhs_ready) lhs.wait_front(1);
    if (!rhs_ready) rhs.wait_front(1);
    output.reserve_back(1);
    binary_op_init_common(lhs_id, rhs_id, output_id);
    sub_tiles_init(lhs_id, rhs_id);
    tile_regs_acquire();
    sub_tiles(lhs_id, rhs_id, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile<true>(0, output_id, 0);
    tile_regs_release();
    output.push_back(1);
}

ALWI void bf16_to_fp32_one(
    uint32_t input_id, uint32_t output_id, bool input_ready
) {
    CircularBuffer input(input_id), output(output_id);
    if (!input_ready) input.wait_front(1);
    output.reserve_back(1);
    init_sfpu(input_id, output_id);
    tile_regs_acquire();
    copy_tile_init(input_id);
    copy_tile(input_id, 0, 0);
    typecast_tile_init<
        (uint32_t)DataFormat::Float16_b,
        (uint32_t)DataFormat::Float32>();
    typecast_tile<
        (uint32_t)DataFormat::Float16_b,
        (uint32_t)DataFormat::Float32>(0);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile<true>(0, output_id, 0);
    tile_regs_release();
    output.push_back(1);
}

ALWI void fp32_to_bf16_one(
    uint32_t input_id, uint32_t output_id, bool input_ready
) {
    CircularBuffer input(input_id), output(output_id);
    if (!input_ready) input.wait_front(1);
    output.reserve_back(1);
    init_sfpu(input_id, output_id);
    tile_regs_acquire();
    copy_tile_init(input_id);
    copy_tile(input_id, 0, 0);
    typecast_tile_init<
        (uint32_t)DataFormat::Float32,
        (uint32_t)DataFormat::Float16_b>();
    typecast_tile<
        (uint32_t)DataFormat::Float32,
        (uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile<true>(0, output_id, 0);
    tile_regs_release();
    output.push_back(1);
}

ALWI void sigmoid_fp32_one(
    uint32_t input_id, uint32_t output_id, bool input_ready
) {
    CircularBuffer input(input_id), output(output_id);
    if (!input_ready) input.wait_front(1);
    output.reserve_back(1);
    init_sfpu(input_id, output_id);
    tile_regs_acquire();
    copy_tile_init(input_id);
    copy_tile(input_id, 0, 0);
    sigmoid_tile_init();
    sigmoid_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile<true>(0, output_id, 0);
    tile_regs_release();
    output.push_back(1);
}

ALWI void fill_one_fp32(uint32_t output_id) {
    CircularBuffer output(output_id);
    output.reserve_back(1);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(0, 1.0f);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile<true>(0, output_id, 0);
    tile_regs_release();
    output.push_back(1);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t total_jobs = @TOTAL_JOBS@;
    constexpr uint32_t jobs_per_node = @JOBS_PER_NODE@;
    constexpr uint32_t grid_cols = @GRID_COLS@;
    const uint32_t node =
        get_absolute_logical_y() * grid_cols + get_absolute_logical_x();
    const uint32_t first_job = node * jobs_per_node;
    const uint32_t remaining =
        first_job >= total_jobs ? 0 : total_jobs - first_job;
    const uint32_t local_jobs =
        remaining < jobs_per_node ? remaining : jobs_per_node;

    CircularBuffer dproduct(cb_dproduct), gate(cb_gate), up(cb_up);
    CircularBuffer pre_bf16(cb_pre_bf16), gate_f32(cb_gate_f32);
    CircularBuffer sigmoid_f32(cb_sigmoid_f32), silu_f32(cb_silu_f32);
    CircularBuffer silu_bf16(cb_silu_bf16), pre_f32(cb_pre_f32);
    CircularBuffer one_f32(cb_one_f32), one_minus(cb_one_minus_f32);
    CircularBuffer term1(cb_term1_f32), term2a(cb_term2a_f32);
    CircularBuffer term2b(cb_term2b_f32), term2c(cb_term2c_f32);
    CircularBuffer sum(cb_sum_f32);

    for (uint32_t job = 0; job < local_jobs; ++job) {
        dproduct.wait_front(1);
        gate.wait_front(1);
        up.wait_front(1);

        DeviceZoneScopedN("swiglu_backward_compiled_graph_exact");

        bf16_to_fp32_one(cb_gate, cb_gate_f32, true);
        sigmoid_fp32_one(cb_gate_f32, cb_sigmoid_f32, false);
        multiply_one(cb_gate_f32, cb_sigmoid_f32, cb_silu_f32, true, false);
        fp32_to_bf16_one(cb_silu_f32, cb_silu_bf16, false);

        multiply_one(cb_dproduct, cb_silu_bf16, cb_dup, true, false);
        silu_bf16.pop_front(1);
        silu_f32.pop_front(1);

        multiply_one(cb_dproduct, cb_up, cb_pre_bf16, true, true);
        bf16_to_fp32_one(cb_pre_bf16, cb_pre_f32, false);
        multiply_one(cb_pre_f32, cb_sigmoid_f32, cb_term1_f32, false, true);
        multiply_one(cb_pre_f32, cb_gate_f32, cb_term2a_f32, true, true);
        fill_one_fp32(cb_one_f32);
        subtract_one(cb_one_f32, cb_sigmoid_f32, cb_one_minus_f32, false, true);
        multiply_one(cb_term2a_f32, cb_one_minus_f32, cb_term2b_f32, false, false);
        multiply_one(cb_term2b_f32, cb_sigmoid_f32, cb_term2c_f32, false, true);
        add_one(cb_term1_f32, cb_term2c_f32, cb_sum_f32, false, false);
        fp32_to_bf16_one(cb_sum_f32, cb_dgate, false);

        sum.pop_front(1);
        term2c.pop_front(1);
        term2b.pop_front(1);
        term2a.pop_front(1);
        term1.pop_front(1);
        one_minus.pop_front(1);
        one_f32.pop_front(1);
        pre_f32.pop_front(1);
        pre_bf16.pop_front(1);
        sigmoid_f32.pop_front(1);
        gate_f32.pop_front(1);
        up.pop_front(1);
        gate.pop_front(1);
        dproduct.pop_front(1);
    }
}
