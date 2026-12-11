#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc1(1);
    const uint32_t node = get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto output = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),0>(),
        get_common_arg_val<uint32_t>(0),4096);
    // Transport reader CB0's complete FP32 words, never unpack to DEST.
    CircularBuffer outgoing(get_compile_time_arg_val(0));
    for (uint32_t local=0; local<@JOBS_PER_NODE@; ++local) {
        const uint32_t job = node*@JOBS_PER_NODE@+local;
        if (job>=@JOBS@) continue;
        outgoing.wait_front(1);
        noc1.async_write(CoreLocalMem<uint32_t>(outgoing.get_read_ptr()),output,4096,
            {},{.page_id=job});
        noc1.async_write_barrier();
        outgoing.pop_front(1);
    }
}
