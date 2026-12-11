#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc1(1);
    constexpr uint32_t cb_output=get_compile_time_arg_val(1);
    constexpr uint32_t jobs=@JOBS@, jobs_per_core=@JOBS_PER_CORE@;
    const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto output=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,2>(),0>(),
        get_common_arg_val<uint32_t>(0),2048);
    CircularBuffer scaled(cb_output);
    for (uint32_t local=0;local<jobs_per_core;++local) {
        const uint32_t job=node+local*110;
        if (job>=jobs) continue;
        scaled.wait_front(1);
        noc1.async_write(CoreLocalMem<uint32_t>(scaled.get_read_ptr()),output,2048,{}, {.page_id=job});
        noc1.async_write_barrier();
        scaled.pop_front(1);
    }
}
