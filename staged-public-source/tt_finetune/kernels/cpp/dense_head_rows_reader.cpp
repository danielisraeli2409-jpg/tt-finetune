// Full aligned heads: raw tile permutation between two physical 2D matrices.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t tokens = @TOKEN_TILES@, heads = @HEADS@;
    constexpr uint32_t width = @DIMENSION_TILES@;
    const uint32_t node = get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto source = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),
        get_common_arg_val<uint32_t>(0),2048);
    CircularBuffer incoming(get_compile_time_arg_val(0));
    for (uint32_t local=0; local<@JOBS_PER_NODE@; ++local) {
        const uint32_t job = node*@JOBS_PER_NODE@+local;
        if (job>=@JOBS@) continue;
#if @TO_HEADS@
        const uint32_t head=job/(tokens*width), within=job%(tokens*width);
        const uint32_t row=within/width, column=within%width;
        const uint32_t page=row*heads*width+head*width+column;
#else
        const uint32_t row=job/(heads*width), within=job%(heads*width);
        const uint32_t head=within/width, column=within%width;
        const uint32_t page=head*tokens*width+row*width+column;
#endif
        incoming.reserve_back(1);
        noc0.async_read(source,CoreLocalMem<uint32_t>(incoming.get_write_ptr()),2048,
            {.page_id=page},{});
        noc0.async_read_barrier();
        incoming.push_back(1);
    }
}
