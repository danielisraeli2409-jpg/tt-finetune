// Reuse exact sealed forward helpers, without its entry point or source edits.
@FORWARD_HELPERS@
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/transpose.h"

namespace {
void backward_probability() {
    cb_wait_front(10,1);cb_wait_front(11,1);
    binary_op_init_common(10,11,12);mul_bcast_cols_init_short(10,11);
    tile_regs_acquire();mul_tiles_bcast<BroadcastType::COL>(10,11,0,0,0);
    tile_regs_commit();cb_reserve_back(12,1);tile_regs_wait();
    pack_reconfig_data_format(12);pack_tile(0,12);
    tile_regs_release();cb_push_back(12,1);cb_pop_front(10,1);
#if @PHASE@ == 2
    // P_FP32 remains live for dS. Its BF16 copy has one distinct consumer.
    cb_wait_front(12,1);compute_kernel_hw_startup(12,13);
    copy_tile_to_dst_init_short(12);tile_regs_acquire();copy_tile(12,0,0);
    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();cb_reserve_back(13,1);tile_regs_wait();
    pack_reconfig_data_format(13);pack_tile(0,13);
    tile_regs_release();cb_push_back(13,1);
#endif
}

void probability_gradient() {
    cb_wait_front(2,capacity);cb_wait_front(14,capacity);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2,14,24);
    for (uint32_t phase=0;phase<dt/@DP_PHASE@u;++phase) {
        matmul_block_init(2,14,1,1,1,@DP_PHASE@);tile_regs_acquire();
        if (phase) {
            copy_tile_to_dst_init_short_with_dt(14,15);cb_wait_front(15,1);
            copy_block_matmul_partials(15,0,0,1);cb_pop_front(15,1);
            reconfig_data_format_srca(15,14);
        }
        matmul_block_init(2,14,1,1,1,@DP_PHASE@);
        for (uint32_t j=0;j<@DP_PHASE@u;++j) {
            const uint32_t d=phase*@DP_PHASE@u+j;
            matmul_block(2,14,d,d,0,1,1,1,@DP_PHASE@);
        }
        const uint32_t target=(phase+1==dt/@DP_PHASE@u)?24:15;
        tile_regs_commit();cb_reserve_back(target,1);tile_regs_wait();
        pack_reconfig_data_format(target);pack_tile(0,target);
        tile_regs_release();cb_push_back(target,1);
    }
    // dP is terminal BF16 MMA output then exactly promoted to FP32 by copy.
    // A separate FP32->BF16 SFPU conversion here would change the contract.
    cb_pop_front(14,capacity);
}

void row_product() {
    cb_wait_front(24,1);cb_wait_front(12,1);
    unary_op_init_common(24,26);tile_regs_acquire();
    copy_tile_to_dst_init_short(24);copy_tile(24,0,0);
    copy_tile_to_dst_init_short_with_dt(24,12);copy_tile(12,0,1);
    mul_binary_tile_init();mul_binary_tile(0,1,0);
    tile_regs_commit();cb_reserve_back(26,1);tile_regs_wait();
    pack_reconfig_data_format(26);pack_tile(0,26);
    tile_regs_release();cb_push_back(26,1);cb_pop_front(24,1);cb_pop_front(12,1);
}

void score_gradient() {
    cb_wait_front(24,1);cb_wait_front(12,1);cb_wait_front(25,1);cb_wait_front(23,1);
    unary_op_init_common(24,27);unary_bcast_init<BroadcastType::COL>(25,27);
    tile_regs_acquire();unary_bcast<BroadcastType::COL>(25,0,1);
    copy_tile_to_dst_init_short_with_dt(25,24);copy_tile(24,0,0);
    sub_binary_tile_init();sub_binary_tile(0,1,0);
    copy_tile_to_dst_init_short_with_dt(24,12);copy_tile(12,0,1);
    mul_binary_tile_init();mul_binary_tile(0,1,0);
    copy_tile_to_dst_init_short_with_dt(12,23);copy_tile(23,0,1);
    fill_tile_init();fill_tile(2,0.f);where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);
    cb_pop_front(24,1);cb_pop_front(12,1);cb_pop_front(23,1);
}

template <uint32_t source,uint32_t output>
void transpose_one(uint32_t source_tile=0) {
    compute_kernel_hw_startup(source,output);transpose_init(source);
    tile_regs_acquire();transpose_tile(source,source_tile,0);
    tile_regs_commit();cb_reserve_back(output,1);tile_regs_wait();
    pack_reconfig_data_format(output);pack_tile(0,output);
    tile_regs_release();cb_push_back(output,1);
}

// FIFO channel carries. One old tile is retired before publishing its next
// generation. No different channel or separately rounded BF16 partial is added.
template <uint32_t lhs,uint32_t rhs,uint32_t boundary_cb,uint32_t full_cb,
          uint32_t terminal,uint32_t phase_tiles,bool cast_terminal>
void gradient_mma(uint32_t left_tile,uint32_t right_tile,uint32_t reduction_index) {
    compute_kernel_hw_startup<SrcOrder::Reverse>(lhs,rhs,terminal);
    matmul_block_init(lhs,rhs,0,1,1,phase_tiles);tile_regs_acquire();
    if (reduction_index) {
        const uint32_t previous=(reduction_index%phase_tiles)?full_cb:boundary_cb;
        cb_wait_front(boundary_cb,1);cb_wait_front(full_cb,1);
        copy_tile_to_dst_init_short_with_dt(rhs,previous);
        copy_block_matmul_partials(previous,0,0,1);
        cb_pop_front(boundary_cb,1);cb_pop_front(full_cb,1);
        reconfig_data_format_srca(previous,rhs);
    }
    matmul_block_init(lhs,rhs,0,1,1,phase_tiles);
    matmul_block(lhs,rhs,left_tile,right_tile,0,0,1,1,phase_tiles);
    const uint32_t terminal_pack=cast_terminal?20:terminal;
    tile_regs_commit();
    if (reduction_index+1==st) cb_reserve_back(terminal_pack,1);
    else {cb_reserve_back(boundary_cb,1);cb_reserve_back(full_cb,1);}
    tile_regs_wait();
    if (reduction_index+1==st) {pack_reconfig_data_format(terminal_pack);pack_tile(0,terminal_pack);}
    else {
        pack_reconfig_data_format(boundary_cb);pack_tile(0,boundary_cb);
        pack_reconfig_data_format(full_cb);pack_tile(0,full_cb);
    }
    tile_regs_release();
    if (reduction_index+1==st) cb_push_back(terminal_pack,1);
    else {cb_push_back(boundary_cb,1);cb_push_back(full_cb,1);}
    if (reduction_index+1==st && cast_terminal) {
        // Original F32 dQ/dK matmul PACK, then a separate FP32-preserving
        // copy and actual SFPU cast. Do not fuse away the F32 handoff.
        // dV instead retains a BF16 matmul's direct terminal pack.
        cb_wait_front(20,1);compute_kernel_hw_startup(20,terminal);
        copy_tile_to_dst_init_short(20);tile_regs_acquire();copy_tile(20,0,0);
        typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
        tile_regs_commit();cb_reserve_back(terminal,1);tile_regs_wait();
        pack_reconfig_data_format(terminal);pack_tile(0,terminal);
        tile_regs_release();cb_push_back(terminal,1);cb_pop_front(20,1);
    }
}

void publish_correction() {
    cb_wait_front(sum_cb,1);compute_kernel_hw_startup(sum_cb,20);
    copy_tile_to_dst_init_short(sum_cb);tile_regs_acquire();copy_tile(sum_cb,0,0);
    tile_regs_commit();cb_reserve_back(20,1);tile_regs_wait();
    pack_reconfig_data_format(20);pack_tile(0,20);
    tile_regs_release();cb_push_back(20,1);cb_pop_front(sum_cb,1);
}
} // namespace

void kernel_main() {
    cb_wait_front(18,1);
    for (uint32_t group=0;group<@BH@u;++group) {
        for (uint32_t outer=0;outer<st;++outer) {
            for (uint32_t inner=0;inner<st;++inner) {
                score_tile();exponential_tile();backward_probability();probability_gradient();
#if @PHASE@ == 0
                row_product();
                if (inner==0) reduce_tile<PoolType::SUM,26,18,8,9,true>();
                else if (inner%2) reduce_tile<PoolType::SUM,26,18,9,8,false>();
                else reduce_tile<PoolType::SUM,26,18,8,9,false>();
                if (inner+1==st) publish_correction();
#elif @PHASE@ == 1
                score_gradient();cb_wait_front(22,capacity);
                for (uint32_t d=0;d<dt;++d)
                    gradient_mma<27,22,16,17,19,@DQ_PHASE@,true>(0,d,inner);
                cb_pop_front(22,capacity);cb_pop_front(27,1);cb_pop_front(25,1);
#else
                score_gradient();cb_wait_front(13,1);transpose_one<13,31>();cb_pop_front(13,1);
                cb_wait_front(31,1);cb_wait_front(27,1);
                for (uint32_t d=0;d<dt;++d) {
                    // Literal Q.T@dS; BF16 cast precedes terminal transpose.
                    transpose_one<0,30>(d);cb_wait_front(30,1);
                    gradient_mma<30,27,16,17,21,@DK_PHASE@,true>(0,0,inner);
                    cb_pop_front(30,1);
                    if (inner+1==st) {cb_wait_front(21,1);transpose_one<21,19>();cb_pop_front(21,1);}
                    gradient_mma<31,2,28,29,26,@DV_PHASE@,false>(0,d,inner);
                }
                cb_pop_front(31,1);cb_pop_front(27,1);cb_pop_front(25,1);
#endif
                cb_pop_front(maximum_cb,1);cb_pop_front(11,1);cb_pop_front(2,capacity);
                // Q is the reader's pair-epoch gate, retired last.
                cb_pop_front(0,capacity);
            }
        }
    }
    cb_pop_front(18,1);
}
