// W publishes every FP32 tile unchanged; H publishes original scalar pages.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "tools/profiler/kernel_profiler.hpp"
void kernel_main() {
    constexpr uint32_t roles=@ROLES@,jobs=@JOBS@;
    constexpr uint32_t heights[roles]={@HEIGHTS@},row_offsets[roles]={@ROW_OFFSETS@};
    constexpr uint32_t output_indices[roles]={@OUTPUT_INDICES@};
    const uint32_t node=get_absolute_logical_y()*8+get_absolute_logical_x();
    CircularBuffer output(get_compile_time_arg_val(3));
    Noc noc1(1);
    auto output_args=TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,@CB_COUNT@>(),0>();
    TensorAccessor output_accessor(output_args,get_common_arg_val<uint32_t>(0),@W_STAGE@ ? 4096 : 2048);
    for(uint32_t job=node;job<jobs;job+=64) {
        const uint32_t count=@W_STAGE@ ? heights[job%roles] : 1;
        const uint32_t offset=@W_STAGE@ ? row_offsets[job%roles]+(job/roles)*@ROW_STRIDE@ : (job/roles)*@OUTPUT_ROLES@+output_indices[job%roles];
        for(uint32_t page=0;page<count;++page) {
            output.wait_front(1);
            noc1.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),output_accessor,
                output_accessor.get_aligned_page_size(),{},{.page_id=offset+page});
            noc1.async_write_barrier();output.pop_front(1);
        }
    }
}
