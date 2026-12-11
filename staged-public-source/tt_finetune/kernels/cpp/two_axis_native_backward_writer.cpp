#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {
    Noc noc(1);
#if @PHASE@ == 0
    CircularBuffer correction(20);
    const auto target=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<6,@CTA_OFFSET@>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    for (uint32_t tile=0;tile<@BH@u*@ST@u;++tile) {
        correction.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(correction.get_read_ptr()),target,4096,{},{.page_id=tile});
        noc.async_write_barrier();correction.pop_front(1);
    }
#else
    CircularBuffer first(19);
    const auto target=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<7,@CTA_OFFSET@>(),0>(),get_common_arg_val<uint32_t>(0),2048);
#if @PHASE@ == 2
    CircularBuffer second(26);
    const auto dv=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<8,@CTA_OFFSET@>(),1>(),get_common_arg_val<uint32_t>(1),2048);
#endif
    for (uint32_t tile=0;tile<@BH@u*@ST@u*@DT@u;++tile) {
        first.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(first.get_read_ptr()),target,2048,{},{.page_id=tile});
        noc.async_write_barrier();first.pop_front(1);
#if @PHASE@ == 2
        second.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(second.get_read_ptr()),dv,2048,{},{.page_id=tile});
        noc.async_write_barrier();second.pop_front(1);
#endif
    }
#endif
}
