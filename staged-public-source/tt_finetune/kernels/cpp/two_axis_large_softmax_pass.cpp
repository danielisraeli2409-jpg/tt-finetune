// Bounded replay of the qualified SDK's large-softmax pass boundary.
// Only two compact FP32 statistic pages, not an 80-tile score/exp FIFO.
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"

template <PoolType kind,uint32_t partial,uint32_t previous,uint32_t output,bool first>
void softmax_pass_combine() {
    cb_wait_front(partial,1);
    compute_kernel_hw_startup(partial,output);
    copy_tile_to_dst_init_short(partial);
    tile_regs_acquire();copy_tile(partial,0,0);
    if constexpr (!first) {
        cb_wait_front(previous,1);
        reconfig_data_format_srca(previous);copy_tile_init(previous);copy_tile(previous,0,1);
        // Operand order and the Default-unpack previous pass match the SDK
        // post-reduce callback. Current partial keeps its complete FP32 pack.
        if constexpr (kind==PoolType::MAX) {
            binary_max_tile_init();binary_max_tile(0,1,0);
        } else {
            add_binary_tile_init();add_binary_tile(0,1,0);
        }
    }
    tile_regs_commit();cb_reserve_back(output,1);tile_regs_wait();
    pack_reconfig_data_format(output);pack_tile(0,output);
    tile_regs_release();cb_push_back(output,1);cb_pop_front(partial,1);
    if constexpr (!first) cb_pop_front(previous,1);
}

template <uint32_t source,uint32_t output>
void softmax_pass_publish() {
    cb_wait_front(source,1);
    compute_kernel_hw_startup(source,output);copy_tile_to_dst_init_short(source);
    // The SDK copies the final packed sum before reciprocal. Keep that
    // Default-unpack boundary instead of using the small-kernel direct DST.
    tile_regs_acquire();copy_tile(source,0,0);
    tile_regs_commit();cb_reserve_back(output,1);tile_regs_wait();
    pack_reconfig_data_format(output);pack_tile(0,output);
    tile_regs_release();cb_push_back(output,1);cb_pop_front(source,1);
}
