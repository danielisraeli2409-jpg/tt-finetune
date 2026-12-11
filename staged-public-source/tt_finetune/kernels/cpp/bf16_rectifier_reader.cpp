#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
@WORD_HELPERS@

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t cb_scratch=get_compile_time_arg_val(0);
    constexpr uint32_t cb_output=get_compile_time_arg_val(2);
    constexpr uint32_t jobs=@JOBS@, jobs_per_core=@JOBS_PER_CORE@, mode=@MODE@;
    const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto lhs=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),@LHS_ARG@>(),
        get_common_arg_val<uint32_t>(@LHS_ARG@),2048);
    const auto rhs=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),@RHS_ARG@>(),
        get_common_arg_val<uint32_t>(@RHS_ARG@),2048);
    // CB0 is private scratch; ONLY CB2 is a reader/writer publication queue.
    CircularBuffer scratch(cb_scratch), output(cb_output);
    const uint32_t scratch_address=scratch.get_write_ptr();
    volatile tt_l1_ptr uint32_t* incoming=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_address);
    for (uint32_t local=0;local<jobs_per_core;++local) {
        const uint32_t job=node+local*110;
        if (job>=jobs) continue;
        output.reserve_back(1);
        const uint32_t address=output.get_write_ptr();
        volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        noc0.async_read(lhs,CoreLocalMem<uint32_t>(address),2048,{.page_id=job},{});
        noc0.async_read_barrier();
        if constexpr (mode == 1) {
            noc0.async_read(rhs,CoreLocalMem<uint32_t>(scratch_address),2048,{.page_id=job},{});
            noc0.async_read_barrier();
        }
        for (uint32_t i=0;i<512;++i) {
            const uint32_t packed=words[i];
            uint32_t low=packed&0xffffu, high=packed>>16;
            if constexpr (mode == 0) {
                low=tt_finetune_bf16::relu_word(low);
                high=tt_finetune_bf16::relu_word(high);
            } else if constexpr (mode == 1) {
                low=tt_finetune_bf16::threshold_zero_backward_word(low,incoming[i]&0xffffu);
                high=tt_finetune_bf16::threshold_zero_backward_word(high,incoming[i]>>16);
            } else {
                low=tt_finetune_bf16::square_word(low);
                high=tt_finetune_bf16::square_word(high);
            }
            words[i]=low|(high<<16);
        }
        output.push_back(1);
    }
}
