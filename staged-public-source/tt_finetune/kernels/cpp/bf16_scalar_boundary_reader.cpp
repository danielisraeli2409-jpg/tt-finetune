// Owned BF16 -> IEEE FP32 scalar arithmetic -> RNE BF16 boundary.
// Preserve EACH phase in local words, including signed zero and subnormals.
// No canonical TTNN FP32 multiply's intentional one-ULP packing adjustment.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
@IEEE_MULTIPLY_HELPERS@

FORCE_INLINE uint64_t round_divide(uint64_t numerator,uint64_t denominator) {
    const uint64_t quotient=numerator/denominator;
    const uint64_t remainder=numerator%denominator;
    return quotient+(remainder*2>denominator ||
        (remainder*2==denominator && (quotient&1)));
}

FORCE_INLINE uint32_t divide_rne(uint32_t left,uint32_t right) {
    // The descriptor requires a positive normal finite right operand.
    const uint32_t sign=left&0x80000000u;
    const uint32_t magnitude=left&0x7fffffffu;
    if (magnitude>=0x7f800000u)
        return magnitude==0x7f800000u ? left : 0x7fc00000u;
    if (magnitude==0) return sign;
    uint32_t a,b;int32_t ae,be;
    normalized_significand(left,a,ae);
    normalized_significand(right,b,be);
    const int32_t delta=ae-be;
    int32_t encoded=delta-(a<b ? 1 : 0)+127;
    if (encoded>=255) return sign|0x7f800000u;
    if (encoded<=0) {
        const int32_t shift=delta+149;
        if (shift < -1) return sign;
        const uint64_t fraction=shift>=0 ? round_divide(uint64_t{a}<<shift,b) :
            round_divide(a,uint64_t{b}<<1);
        return sign|static_cast<uint32_t>(fraction);
    }
    uint64_t result=round_divide(uint64_t{a}<<(a<b ? 24 : 23),b);
    if (result==0x01000000u) {
        result>>=1;++encoded;
        if (encoded>=255) return sign|0x7f800000u;
    }
    return sign|(static_cast<uint32_t>(encoded)<<23)|
        (static_cast<uint32_t>(result)&0x007fffffu);
}

FORCE_INLINE uint32_t narrow_bf16(uint32_t bits) {
    if ((bits&0x7fffffffu)>0x7f800000u) return 0x7fc0u;
    return (bits+0x7fffu+((bits>>16)&1u))>>16;
}

FORCE_INLINE uint32_t scale_word(uint32_t value) {
    @SCALAR_PHASES@
    return value;
}
}

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t cb_output=get_compile_time_arg_val(1);
    constexpr uint32_t jobs=@JOBS@, jobs_per_core=@JOBS_PER_CORE@;
    const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto source=TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,2>(),0>(),
        get_common_arg_val<uint32_t>(0),2048);
    CircularBuffer output(cb_output);
    for (uint32_t local=0;local<jobs_per_core;++local) {
        const uint32_t job=node+local*110;
        if (job>=jobs) continue;
        output.reserve_back(1);
        const uint32_t address=output.get_write_ptr();
        noc0.async_read(source,CoreLocalMem<uint32_t>(address),2048,{.page_id=job},{});
        noc0.async_read_barrier();
        volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        for (uint32_t i=0;i<512;++i) {
            const uint32_t pair=words[i];
            words[i]=scale_word(pair&0xffffu)|(scale_word(pair>>16)<<16);
        }
        output.push_back(1);
    }
}
