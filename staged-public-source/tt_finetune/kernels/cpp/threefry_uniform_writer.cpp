#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t jobs=@JOBS@, jobs_per_core=@JOBS_PER_CORE@;
    const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
    if (node >= jobs) return;
    Noc noc1(1);
    const auto target=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),@UNIFORM_OUTPUT_SLOT@>(),
        get_common_arg_val<uint32_t>(@UNIFORM_OUTPUT_SLOT@),4096);
    const auto state=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,3>(),@STATE_OUTPUT_SLOT@>(),
        get_common_arg_val<uint32_t>(@STATE_OUTPUT_SLOT@),4096);
    CircularBuffer words(get_compile_time_arg_val(1));
    CircularBuffer next(get_compile_time_arg_val(2));
    for (uint32_t local=0; local<jobs_per_core; ++local) {
        const uint32_t job=node+local*110;
        if (job >= jobs) continue;
        words.wait_front(1);
        noc1.async_write(CoreLocalMem<uint32_t>(words.get_read_ptr()),target,4096,{}, {.page_id=job});
        noc1.async_write_barrier(); words.pop_front(1);
    }
    if (node == 0) {
        next.wait_front(1);
        noc1.async_write(CoreLocalMem<uint32_t>(next.get_read_ptr()),state,4096,{}, {.page_id=0});
        noc1.async_write_barrier(); next.pop_front(1);
    }
}
