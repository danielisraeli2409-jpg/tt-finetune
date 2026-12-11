// Widen exact live BF16 words; never mutate source storage or compute in SFPU.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

static inline uint32_t bf16_word_to_fp32(uint32_t word) {
    return (word&0xffffu)<<16;
}

void kernel_main() {
    Noc noc0(0);
    const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto source=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,2>(),0>(),
        get_common_arg_val<uint32_t>(0),2048);
    // CB0 is private reader scratch; only FP32 CB1 is a publication queue.
    CircularBuffer scratch(get_compile_time_arg_val(0)), output(get_compile_time_arg_val(1));
    const uint32_t scratch_address=scratch.get_write_ptr();
    volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_address);
    for (uint32_t local=0;local<@JOBS_PER_CORE@;++local) {
        const uint32_t job=node+local*110;
        if (job>=@JOBS@) continue;
        noc0.async_read(source,CoreLocalMem<uint32_t>(scratch_address),2048,{.page_id=job},{});
        noc0.async_read_barrier();
        output.reserve_back(1);
        volatile tt_l1_ptr uint32_t* result=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output.get_write_ptr());
        for (uint32_t i=0;i<512;++i) {
            const uint32_t packed=words[i];
            result[2*i]=bf16_word_to_fp32(packed);
            result[2*i+1]=bf16_word_to_fp32(packed>>16);
        }
        output.push_back(1);
    }
}
