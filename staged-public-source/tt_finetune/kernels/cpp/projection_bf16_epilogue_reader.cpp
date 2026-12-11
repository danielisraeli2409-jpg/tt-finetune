#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {
 Noc noc(0);
 const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
 const auto base=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,6>(),0>(),get_common_arg_val<uint32_t>(0),2048);
 const auto delta=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,6>(),1>(),get_common_arg_val<uint32_t>(1),2048);
 CircularBuffer cb_base(0),cb_delta(1),scalar(4);
 scalar.reserve_back(1);
 auto* constant=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scalar.get_write_ptr());
 for(uint32_t i=0;i<1024;++i)constant[i]=@SCALE_HALF@u;
 scalar.push_back(1);
 // Read all local deltas first. Reading base concurrently would deadlock:
 // its bounded queue cannot drain until the one destination-mode switch.
 for(uint32_t local=0;local<@LOCAL_JOBS@u;++local){
  const uint32_t job=node*@LOCAL_JOBS@u+local;if(job>=@TOTAL_JOBS@u)continue;
  cb_delta.reserve_back(1);
  noc.async_read(delta,CoreLocalMem<uint32_t>(cb_delta.get_write_ptr()),2048,{.page_id=job},{});
  noc.async_read_barrier();cb_delta.push_back(1);
 }
 for(uint32_t local=0;local<@LOCAL_JOBS@u;++local){
  const uint32_t job=node*@LOCAL_JOBS@u+local;if(job>=@TOTAL_JOBS@u)continue;
  cb_base.reserve_back(1);
  noc.async_read(base,CoreLocalMem<uint32_t>(cb_base.get_write_ptr()),2048,{.page_id=job},{});
  noc.async_read_barrier();cb_base.push_back(1);
 }
}
