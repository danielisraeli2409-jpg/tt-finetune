// Experimental fixed-mask BF16 product. Not RNG/model-dropout admission.
// A kept scale is already BF16-rounded; do not substitute 1/(1-p).
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
@IEEE_MULTIPLY_HELPERS@

FORCE_INLINE uint32_t apply_mask(uint32_t value,uint32_t mask) {
    // Invalid binary mask must surface nonfinite rather than become a keep.
    if (mask!=0u && mask!=0x3f80u) return 0x7fc0u;
    const uint32_t scale=mask==0u ? 0u : @KEEP_SCALE_BITS@;
    const uint32_t result=multiply_rne(value<<16,scale);
    if ((result&0x7fffffffu)>0x7f800000u) return 0x7fc0u;
    return (result+0x7fffu+((result>>16)&1u))>>16;
}
}

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t jobs=@JOBS@,jobs_per_core=@JOBS_PER_CORE@;
    const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto source=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),@SOURCE_RUNTIME_SLOT@>(),
        get_common_arg_val<uint32_t>(@SOURCE_RUNTIME_SLOT@),2048);
    const auto mask=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),@MASK_RUNTIME_SLOT@>(),
        get_common_arg_val<uint32_t>(@MASK_RUNTIME_SLOT@),2048);
    CircularBuffer scratch(get_compile_time_arg_val(1));
    CircularBuffer output(get_compile_time_arg_val(2));
    for (uint32_t local=0;local<jobs_per_core;++local) {
        const uint32_t job=node+local*110;
        if (job>=jobs) continue;
        scratch.reserve_back(1);
        output.reserve_back(1);
        const uint32_t mask_address=scratch.get_write_ptr();
        const uint32_t address=output.get_write_ptr();
        noc0.async_read(source,CoreLocalMem<uint32_t>(address),2048,{.page_id=job},{});
        noc0.async_read(mask,CoreLocalMem<uint32_t>(mask_address),2048,{.page_id=job},{});
        noc0.async_read_barrier();
        scratch.push_back(1);
        scratch.wait_front(1);
        volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        volatile tt_l1_ptr uint32_t* masks=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch.get_read_ptr());
        for (uint32_t i=0;i<512;++i) {
            const uint32_t pair=words[i],bits=masks[i];
            words[i]=apply_mask(pair&0xffffu,bits&0xffffu)|(apply_mask(pair>>16,bits>>16)<<16);
        }
        scratch.pop_front(1);
        output.push_back(1);
    }
}
