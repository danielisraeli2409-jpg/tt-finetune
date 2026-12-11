// Concatenate two tiled BF16 matrices by copying tile words, not via DEST.
// Aligned equal widths mean one source read per output tile, no scratch/rebase.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t half_width = @HALF_TILES@;
    constexpr uint32_t output_width = 2*half_width;
    const uint32_t node = get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto first = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),
        get_common_arg_val<uint32_t>(0),2048);
    const auto second = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),0>(),
        get_common_arg_val<uint32_t>(1),2048);
    CircularBuffer incoming(get_compile_time_arg_val(0));
    for (uint32_t local=0; local<@JOBS_PER_NODE@; ++local) {
        const uint32_t job = node*@JOBS_PER_NODE@+local;
        if (job>=@JOBS@) continue;
        const uint32_t row = job/output_width, column = job%output_width;
        incoming.reserve_back(1);
        if (column<half_width)
            noc0.async_read(first,CoreLocalMem<uint32_t>(incoming.get_write_ptr()),2048,
                {.page_id=row*half_width+column},{});
        else
            noc0.async_read(second,CoreLocalMem<uint32_t>(incoming.get_write_ptr()),2048,
                {.page_id=row*half_width+column-half_width},{});
        noc0.async_read_barrier();
        incoming.push_back(1);
    }
}
