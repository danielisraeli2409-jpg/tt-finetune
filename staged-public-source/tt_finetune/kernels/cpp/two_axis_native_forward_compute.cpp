// Isolated native-loop candidate: QK, 3-pass softmax, BF16-P and PV.
// No S-wide attention FIFO or separately rounded BF16 gradient partials.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/where.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

namespace {
constexpr uint32_t st=@ST@,dt=@DT@,capacity=@CAP@;
constexpr uint32_t maximum_cb=(st%2)?6:7;
constexpr uint32_t sum_cb=(st%2)?8:9;

void score_tile() {
    cb_wait_front(0,capacity);cb_wait_front(1,capacity);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,3);
    for (uint32_t phase=0;phase<dt/@QK_PHASE@u;++phase) {
        matmul_block_init(0,1,1,1,1,@QK_PHASE@);
        tile_regs_acquire();
        if (phase) {
            copy_tile_to_dst_init_short_with_dt(1,15);cb_wait_front(15,1);
            copy_block_matmul_partials(15,0,0,1);cb_pop_front(15,1);
            reconfig_data_format_srca(15,1);
        }
        matmul_block_init(0,1,1,1,1,@QK_PHASE@);
        for (uint32_t j=0;j<@QK_PHASE@u;++j) {
            const uint32_t d=phase*@QK_PHASE@u+j;
            matmul_block(0,1,d,d,0,1,1,1,@QK_PHASE@);
        }
        const uint32_t target=(phase+1==dt/@QK_PHASE@u)?3:15;
        tile_regs_commit();cb_reserve_back(target,1);tile_regs_wait();
        pack_reconfig_data_format(target);pack_tile(0,target);
        tile_regs_release();cb_push_back(target,1);
    }
    cb_pop_front(1,capacity);

    // SFPU bit selection preserves the already packed FP32 score words,
    // including signed zero, without adding a float arithmetic mask.
    cb_wait_front(3,1);cb_wait_front(5,1);
    compute_kernel_hw_startup(3,4);copy_tile_to_dst_init_short(3);
    tile_regs_acquire();copy_tile(3,0,0);
    copy_tile_to_dst_init_short_with_dt(3,5);copy_tile(5,0,1);
    fill_tile_init();fill_tile_bitcast(2,@FILL_BITS@u);
    where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);cb_pop_front(3,1);cb_pop_front(5,1);
}

template <PoolType kind,uint32_t input,uint32_t scaler,uint32_t output,uint32_t previous,bool first>
void reduce_tile() {
    binary_op_init_common(input,scaler,output);
    if constexpr (first) {
        compute_kernel_lib::reduce<kind,ReduceDim::REDUCE_ROW,input,scaler,output,
            compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile>(
                compute_kernel_lib::ReduceInputBlockShape::row(1));
    } else {
        compute_kernel_lib::reduce<kind,ReduceDim::REDUCE_ROW,input,scaler,output,
            compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile>(
                compute_kernel_lib::ReduceInputBlockShape::row(1),
                compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
                compute_kernel_lib::Accumulate::at(previous,1));
    }
}

void exponential_tile() {
    cb_wait_front(4,1);cb_wait_front(maximum_cb,1);
    binary_op_init_common(4,maximum_cb,10);
    exp_tile_init<1>();sub_bcast_cols_init_short(4,maximum_cb);
    tile_regs_acquire();sub_tiles_bcast_cols(4,maximum_cb,0,0,0);exp_tile<1>(0);
    tile_regs_commit();cb_reserve_back(10,1);tile_regs_wait();
    pack_reconfig_data_format(10);pack_tile(0,10);
    tile_regs_release();cb_push_back(10,1);cb_pop_front(4,1);
}

void reciprocal_tile() {
    cb_wait_front(sum_cb,1);cb_wait_front(18,1);
    binary_op_init_common(sum_cb,18,11);
    reconfig_data_format(sum_cb,18);
    reduce_init<PoolType::SUM,ReduceDim::REDUCE_ROW>(sum_cb,18,11);
    copy_tile_to_dst_init_short(sum_cb);
    tile_regs_acquire();copy_tile(sum_cb,0,0);
    recip_tile_init();recip_tile(0);
    tile_regs_commit();cb_reserve_back(11,1);tile_regs_wait();
    pack_reconfig_data_format(11);pack_tile(0,11);
    tile_regs_release();cb_push_back(11,1);cb_pop_front(sum_cb,1);reduce_uninit(sum_cb);
}

void probability_tile() {
    cb_wait_front(10,1);cb_wait_front(11,1);
    binary_op_init_common(10,11,12);mul_bcast_cols_init_short(10,11);
    tile_regs_acquire();mul_tiles_bcast<BroadcastType::COL>(10,11,0,0,0);
    tile_regs_commit();cb_reserve_back(12,1);tile_regs_wait();
    pack_reconfig_data_format(12);pack_tile(0,12);
    tile_regs_release();cb_push_back(12,1);cb_pop_front(10,1);
    // Explicit FP32 pack then BF16 cast; do not fuse this contract boundary.
    cb_wait_front(12,1);compute_kernel_hw_startup(12,13);
    copy_tile_to_dst_init_short(12);tile_regs_acquire();copy_tile(12,0,0);
    // TTNN Float32->BF16 is an explicit SFPU RNE conversion, NOT merely
    // packing an FP32 DST tile into a BF16 FIFO. Reuse that exact boundary.
    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();cb_reserve_back(13,1);tile_regs_wait();
    pack_reconfig_data_format(13);pack_tile(0,13);
    tile_regs_release();cb_push_back(13,1);cb_pop_front(12,1);
}

void value_tile(uint32_t key_tile) {
    cb_wait_front(13,1);cb_wait_front(14,capacity);
    for (uint32_t d=0;d<dt;++d) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(13,14,19);
        matmul_block_init(13,14,0,1,1,@PV_PHASE@);
        tile_regs_acquire();
        if (key_tile) {
            // Two byte-identical bounded copies provide the two required
            // unpack modes. Each is a channel FIFO, not an attention bank.
            // Read/pop one old channel before publishing its new generation.
            const uint32_t previous=(key_tile%@PV_PHASE@u)?17:16;
            cb_wait_front(16,1);cb_wait_front(17,1);
            copy_tile_to_dst_init_short_with_dt(14,previous);
            copy_block_matmul_partials(previous,0,0,1);
            cb_pop_front(16,1);cb_pop_front(17,1);
            reconfig_data_format_srca(previous,14);
        }
        matmul_block_init(13,14,0,1,1,@PV_PHASE@);
        matmul_block(13,14,0,d,0,0,1,1,@PV_PHASE@);
        tile_regs_commit();
        if (key_tile+1==st) cb_reserve_back(19,1);
        else {cb_reserve_back(16,1);cb_reserve_back(17,1);}
        tile_regs_wait();
        if (key_tile+1==st) {
            pack_reconfig_data_format(19);pack_tile(0,19);
        } else {
            pack_reconfig_data_format(16);pack_tile(0,16);
            pack_reconfig_data_format(17);pack_tile(0,17);
        }
        tile_regs_release();
        if (key_tile+1==st) cb_push_back(19,1);
        else {cb_push_back(16,1);cb_push_back(17,1);}
    }
    cb_pop_front(13,1);cb_pop_front(14,capacity);
}
} // namespace

void kernel_main() {
    cb_wait_front(2,1);cb_wait_front(18,1);
    for (uint32_t job=0;job<@BH@u*st;++job) {
        for (uint32_t k=0;k<st;++k) {
            score_tile();
            if (k==0) reduce_tile<PoolType::MAX,4,2,6,7,true>();
            else if (k%2) reduce_tile<PoolType::MAX,4,2,7,6,false>();
            else reduce_tile<PoolType::MAX,4,2,6,7,false>();
        }
        for (uint32_t k=0;k<st;++k) {
            score_tile();exponential_tile();
            if (k==0) reduce_tile<PoolType::SUM,10,18,8,9,true>();
            else if (k%2) reduce_tile<PoolType::SUM,10,18,9,8,false>();
            else reduce_tile<PoolType::SUM,10,18,8,9,false>();
        }
        reciprocal_tile();
        // Only this explicit epoch permits the reader to publish compact
        // metadata. No independent consumer pops MAX/inverse early.
        compute_kernel_hw_startup(11,20);fill_tile_init();tile_regs_acquire();fill_tile(0,0.f);
        tile_regs_commit();cb_reserve_back(20,1);tile_regs_wait();
        pack_reconfig_data_format(20);pack_tile(0,20);
        tile_regs_release();cb_push_back(20,1);
        for (uint32_t k=0;k<st;++k) {
            score_tile();exponential_tile();probability_tile();value_tile(k);
        }
        cb_pop_front(0,capacity);cb_pop_front(maximum_cb,1);cb_pop_front(11,1);
    }
    cb_pop_front(2,1);cb_pop_front(18,1);
}
