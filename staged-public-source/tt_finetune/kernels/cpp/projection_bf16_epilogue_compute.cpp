#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main(){
 CircularBuffer base(0),delta(1),scaled(2),output(3),scalar(4),broadcast(5);
 const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
 // Literal SDK scalar-broadcast BF16 pack before binary SFPU multiplication.
 unary_op_init_common(1,2);scalar.wait_front(1);broadcast.reserve_back(1);
 pack_reconfig_data_format(2,5);unary_bcast_init<BroadcastType::SCALAR>(4,5);
 tile_regs_acquire();unary_bcast<BroadcastType::SCALAR>(4,0,0);tile_regs_commit();
 tile_regs_wait();pack_tile(0,5);broadcast.push_back(1);tile_regs_release();
 pack_reconfig_data_format(5,2);PACK((llk_pack_hw_configure<DST_ACCUM_MODE>(2)));
 broadcast.wait_front(1);mul_binary_tile_init();
 for(uint32_t local=0;local<@LOCAL_JOBS@u;++local){
  const uint32_t job=node*@LOCAL_JOBS@u+local;if(job>=@TOTAL_JOBS@u)continue;
  delta.wait_front(1);scaled.reserve_back(1);tile_regs_acquire();
  copy_tile_to_dst_init_short_with_dt(5,1);copy_tile(1,0,0);
  copy_tile_to_dst_init_short_with_dt(1,5);copy_tile(5,0,1);
  mul_binary_tile(0,1,0);tile_regs_commit();tile_regs_wait();
  pack_tile(0,2);tile_regs_release();scaled.push_back(1);delta.pop_front(1);
 }
 broadcast.pop_front(1);scalar.pop_front(1);
 // The actual generic add uses the same non-FP32 DEST mode. No mode switch.
 binary_op_init_common(0,2,3);binary_tiles_init<true,EltwiseBinaryType::ELWADD>(0,2);
 for(uint32_t local=0;local<@LOCAL_JOBS@u;++local){
  const uint32_t job=node*@LOCAL_JOBS@u+local;if(job>=@TOTAL_JOBS@u)continue;
  base.wait_front(1);scaled.wait_front(1);output.reserve_back(1);tile_regs_acquire();
  add_tiles(0,2,0,0,0);tile_regs_commit();tile_regs_wait();pack_tile(0,3);tile_regs_release();
  output.push_back(1);scaled.pop_front(1);base.pop_front(1);
 }
}
