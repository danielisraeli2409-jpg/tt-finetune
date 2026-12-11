// Reuse the pinned SDK's 2-D matmul selector with the factory's actual CB
// ownership rule. Only the final Resident workspace construction is eligible.
#pragma once

#include "ttnn/operations/matmul/device/config/matmul_program_config.hpp"
#include "ttnn/operations/matmul/device/utilities/matmul_utilities.hpp"

#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>

namespace native_dram_matmul_cb_selection {
using tt::tt_metal::Tensor;
using ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig;
using Config = MatmulMultiCoreReuseMultiCastProgramConfig;
constexpr uint32_t fp32_tile_bytes = 32 * 32 * sizeof(float);

struct Inputs {
    const Tensor& lhs;
    const Tensor& rhs;
};
thread_local const Inputs* pending = nullptr;

class EstimateScope {
public:
    explicit EstimateScope(const Inputs& operands) : prior(pending) { pending = &operands; }
    ~EstimateScope() { pending = prior; }
    EstimateScope(const EstimateScope&) = delete;
    EstimateScope& operator=(const EstimateScope&) = delete;
private:
    const Inputs* prior;
};

template<class Function>
Function lookup(const char* symbol) {
    auto function = reinterpret_cast<Function>(dlsym(RTLD_NEXT, symbol));
    if (!function) {
        throw std::runtime_error("Pinned SDK matmul selector or CB estimator absent");
    }
    return function;
}

bool interleaved_dram(const tt::tt_metal::MemoryConfig& memory) {
    using namespace tt::tt_metal;
    return memory.buffer_type() == BufferType::DRAM &&
           memory.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool full_tiles(const Tensor& tensor) {
    const auto tile = ttnn::operations::matmul::utilities::get_matmul_tile(tensor, false);
    return tile.get_height() == 32 && tile.get_width() == 32;
}

uint32_t remove_shared_output_duplicate(uint32_t original, uint32_t m, uint32_t n) {
    // The pinned 2-D factory shares c_4 and c_5 for same-format interleaved
    // tiled output. The stock estimate charges both rectangles separately.
    const uint64_t tiles = uint64_t(m) * n;
    if (!tiles || tiles > std::numeric_limits<uint32_t>::max() / fp32_tile_bytes) {
        return original;
    }
    const uint32_t shared_bytes = tiles * fp32_tile_bytes;
    return original > shared_bytes ? original - shared_bytes : original;
}

bool eligible(const Config& stock, const Config& selected) {
    return stock.compute_with_storage_grid_size == selected.compute_with_storage_grid_size &&
           stock.per_core_M == selected.per_core_M && stock.per_core_N == selected.per_core_N &&
           stock.in0_block_w == selected.in0_block_w &&
           selected.out_block_h == selected.per_core_M && selected.out_block_w == selected.per_core_N &&
           !stock.transpose_mcast && !selected.transpose_mcast &&
           !stock.fuse_batch && !selected.fuse_batch &&
           !stock.fused_activation && !selected.fused_activation &&
           !stock.allowed_worker_cores && !selected.allowed_worker_cores;
}

void report(const Tensor& lhs, const Tensor& rhs, const Config& stock, const Config& selected,
            uint32_t budget, uint32_t stock_full_cb_bytes, uint32_t physical_cb_bytes) {
    static std::set<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, size_t, size_t>> seen;
    static std::mutex mutex;
    const auto m = lhs.padded_shape()[0];
    const auto k = lhs.padded_shape()[1];
    const auto n = rhs.padded_shape()[1];
    const std::lock_guard guard(mutex);
    if (seen.emplace(m, k, n, budget, physical_cb_bytes, stock.out_block_h, stock.out_block_w).second) {
        std::fprintf(stderr,
            "OWNED_MATMUL_CB_ALIAS_SELECTION M=%u K=%u N=%u SDK_available=%u SDK_counted=%u "
            "CB_physical=%u grid=%zux%zu before=%zux%zu selected=%zux%zu subblock=%zux%zu Kblock=%zu\n",
            m, k, n, budget, stock_full_cb_bytes, physical_cb_bytes,
            size_t(selected.compute_with_storage_grid_size.x), size_t(selected.compute_with_storage_grid_size.y),
            stock.out_block_h, stock.out_block_w, selected.out_block_h, selected.out_block_w,
            selected.out_subblock_h, selected.out_subblock_w, selected.in0_block_w);
    }
}
}  // namespace native_dram_matmul_cb_selection

namespace ttnn::operations::matmul {
MatmulProgramConfig get_program_config(const Tensor& lhs, const Tensor& rhs, bool ta, bool tb,
                                      uint32_t bias_bytes, const ttnn::prim::MatmulParams& args) {
    using namespace native_dram_matmul_cb_selection;
    using namespace tt::tt_metal;
    static auto original = lookup<decltype(&get_program_config)>(
        "_ZN4ttnn10operations6matmul18get_program_configERKN2tt8tt_metal6TensorES6_bbjRKNS_4prim12MatmulParamsE");
    // The SDK derives automatic block sizes from live L1 headroom. The
    // original aliased-CB specialization also needs the final routed arena.
    if (prepare_only && !routing && !args.program_config) {
        automatic_matmul_config_prepared_before_workspace = true;
    }
    auto chosen = original(lhs, rhs, ta, tb, bias_bytes, args);
    if (!routing || !L1_arena || executing.load() || ta || tb || bias_bytes || args.program_config ||
        args.untilize_out || args.user_fused_activation || args.user_run_batched || args.global_cb ||
        args.sub_device_id || lhs.dtype() != DataType::FLOAT32 || rhs.dtype() != DataType::BFLOAT16 ||
        args.output_dtype.value_or(lhs.dtype()) != DataType::FLOAT32 ||
        !ttnn::get_fp32_dest_acc_en(args.compute_kernel_config) ||
        lhs.padded_shape().rank() != 2 || rhs.padded_shape().rank() != 2 ||
        lhs.layout() != Layout::TILE || rhs.layout() != Layout::TILE ||
        !full_tiles(lhs) || !full_tiles(rhs) ||
        (args.output_tile && (args.output_tile->get_height() != 32 || args.output_tile->get_width() != 32)) ||
        !interleaved_dram(lhs.memory_config()) || !interleaved_dram(rhs.memory_config()) ||
        !interleaved_dram(args.output_mem_config)) {
        return chosen;
    }
    const auto* stock = std::get_if<native_dram_matmul_cb_selection::Config>(&chosen);
    if (!stock || (stock->out_block_h == stock->per_core_M && stock->out_block_w == stock->per_core_N)) {
        return chosen;
    }
    const Inputs operands{lhs, rhs};
    auto proposed = [&] {
        EstimateScope scope(operands);
        return original(lhs, rhs, ta, tb, bias_bytes, args);
    }();
    const auto* selected = std::get_if<native_dram_matmul_cb_selection::Config>(&proposed);
    if (!selected || !eligible(*stock, *selected)) {
        return chosen;
    }
    const uint32_t budget = utilities::get_max_l1_space(lhs);
    const uint32_t before_bytes = utilities::get_estimated_size_of_cbs(
        selected->out_block_h, selected->out_block_w, selected->in0_block_w,
        lhs, rhs, false, false, fp32_tile_bytes, 0);
    const uint32_t actual_bytes = remove_shared_output_duplicate(
        before_bytes, selected->out_block_h, selected->out_block_w);
    if (actual_bytes >= budget || before_bytes < budget) {
        return chosen;
    }
    // The original SDK still creates and validates the actual CBs. No
    // allocator budget, lifetime, reservation, or execution guard is changed.
    report(lhs, rhs, *stock, *selected, budget, before_bytes, actual_bytes);
    return proposed;
}

namespace utilities {
uint32_t get_estimated_size_of_cbs(uint32_t m, uint32_t n, uint32_t k, const Tensor& lhs,
                                  const Tensor& rhs, bool ta, bool tb, uint32_t intermediate_bytes,
                                  uint32_t bias_bytes) {
    using namespace native_dram_matmul_cb_selection;
    static auto original = lookup<decltype(&get_estimated_size_of_cbs)>(
        "_ZN4ttnn10operations6matmul9utilities25get_estimated_size_of_cbsEjjjRKN2tt8tt_metal6TensorES7_bbjj");
    const uint32_t before = original(m, n, k, lhs, rhs, ta, tb, intermediate_bytes, bias_bytes);
    if (pending && &pending->lhs == &lhs && &pending->rhs == &rhs &&
        !ta && !tb && intermediate_bytes == fp32_tile_bytes && !bias_bytes) {
        return remove_shared_output_duplicate(before, m, n);
    }
    return before;
}
}  // namespace utilities
}  // namespace ttnn::operations::matmul
