#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main(){
 Noc noc(1);const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
 const auto result=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,6>(),0>(),get_common_arg_val<uint32_t>(0),2048);
 CircularBuffer output(3);
 for(uint32_t local=0;local<@LOCAL_JOBS@u;++local){
  const uint32_t job=node*@LOCAL_JOBS@u+local;if(job>=@TOTAL_JOBS@u)continue;
  output.wait_front(1);
  noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),result,2048,{},{.page_id=job});
  noc.async_write_barrier();output.pop_front(1);
 }
}
