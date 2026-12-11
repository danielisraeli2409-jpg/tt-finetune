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
        get_common_arg_val<uint32_t>(0),@PUBLISH_BITS@ ? 4096 : 2048);
    // Consume the assembled BF16 tile directly from reader CB0, without a
    // floating-point compute copy through DEST.
    CircularBuffer outgoing(get_compile_time_arg_val(0));
#if @PUBLISH_BITS@
    CircularBuffer bit_scratch(get_compile_time_arg_val(1));
#endif
    for (uint32_t local=0; local<@JOBS_PER_NODE@; ++local) {
        const uint32_t job = node*@JOBS_PER_NODE@+local;
        if (job>=@JOBS@) continue;
        outgoing.wait_front(1);
#if @PUBLISH_BITS@
        // Diagnostic numeric words survive normal FP32 host unpack without
        // confusing signed zero with equal-valued zero. No BF16 arithmetic.
        bit_scratch.reserve_back(1);
        const auto* words = reinterpret_cast<const volatile uint16_t*>(outgoing.get_read_ptr());
        auto* numeric = reinterpret_cast<volatile float*>(bit_scratch.get_write_ptr());
        for (uint32_t i=0; i<1024; ++i) numeric[i] = static_cast<float>(words[i]);
        noc1.async_write(CoreLocalMem<uint32_t>(bit_scratch.get_write_ptr()),output,4096,
            {},{.page_id=job});
#else
        noc1.async_write(CoreLocalMem<uint32_t>(outgoing.get_read_ptr()),output,2048,
            {},{.page_id=job});
#endif
        noc1.async_write_barrier();
        outgoing.pop_front(1);
    }
}
