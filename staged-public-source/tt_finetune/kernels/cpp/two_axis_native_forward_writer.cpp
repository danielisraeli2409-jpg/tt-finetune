#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {
    Noc noc(1);CircularBuffer output(19);
    const auto target=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<3,@CTA_OFFSET@>(),0>(),get_common_arg_val<uint32_t>(0),2048);
    for (uint32_t tile=0;tile<@BH@u*@ST@u*@DT@u;++tile) {
        output.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,2048,{},{.page_id=tile});
        noc.async_write_barrier();output.pop_front(1);
    }
}
