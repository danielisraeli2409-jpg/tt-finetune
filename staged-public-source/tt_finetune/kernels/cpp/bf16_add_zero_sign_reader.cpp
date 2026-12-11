// Copy already-computed BF16 sum; own ONLY its IEEE/RNE zero sign.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t cb_scratch=get_compile_time_arg_val(0);
    constexpr uint32_t cb_output=get_compile_time_arg_val(3);
    constexpr uint32_t jobs=@JOBS@, jobs_per_core=@JOBS_PER_CORE@;
    const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto lhs=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,4>(),@LHS_ARG@>(),
        get_common_arg_val<uint32_t>(@LHS_ARG@),2048);
    const auto rhs=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,4>(),@RHS_ARG@>(),
        get_common_arg_val<uint32_t>(@RHS_ARG@),2048);
    const auto product=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,4>(),@PRODUCT_ARG@>(),
        get_common_arg_val<uint32_t>(@PRODUCT_ARG@),2048);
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
        noc0.async_read(rhs,CoreLocalMem<uint32_t>(scratch_address),2048,{.page_id=job},{});
        noc0.async_read_barrier();
        // A RNE BF16 zero sum is negative ONLY for -0 + -0. Exact
        // cancellation and mixed zero signs are +0. Never infer from the
        // first operand alone, or normalize all zero words unconditionally.
        for (uint32_t i=0;i<512;++i) {
            const uint32_t left=words[i], right=incoming[i];
            const uint32_t low=(left&0xffffu)==0x8000u && (right&0xffffu)==0x8000u ? 0x8000u : 0u;
            const uint32_t high=(left>>16)==0x8000u && (right>>16)==0x8000u ? 0x80000000u : 0u;
            words[i]=low|high;
        }
        noc0.async_read(product,CoreLocalMem<uint32_t>(scratch_address),2048,{.page_id=job},{});
        noc0.async_read_barrier();
        for (uint32_t i=0;i<512;++i) {
            const uint32_t packed=incoming[i], signs=words[i];
            uint32_t low=packed&0xffffu, high=packed>>16;
            if ((low&0x7fffu)==0) low=signs&0x8000u;
            if ((high&0x7fffu)==0) high=(signs>>16)&0x8000u;
            words[i]=low|(high<<16);
        }
        output.push_back(1);
    }
}
