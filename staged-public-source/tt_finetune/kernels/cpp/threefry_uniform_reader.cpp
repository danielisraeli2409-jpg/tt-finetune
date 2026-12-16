// Explicit ThreeFry2x32-20, full-width runtime key/counter, exact high-23 uniform.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

static inline uint32_t rotate_left(uint32_t x, uint32_t n) {
    return (x << n) | (x >> (32u - n));
}
FORCE_INLINE void threefry(uint32_t key0, uint32_t key1, uint32_t count0,
                           uint32_t count1, uint32_t& a, uint32_t& b) {
    const uint32_t key2=key0^key1^0x1bd11bdau;
    a=count0+key0; b=count1+key1;
    a+=b; b=rotate_left(b,13u)^a;
    a+=b; b=rotate_left(b,15u)^a;
    a+=b; b=rotate_left(b,26u)^a;
    a+=b; b=rotate_left(b,6u)^a;
    a+=key1; b+=key2+1u;
    a+=b; b=rotate_left(b,17u)^a;
    a+=b; b=rotate_left(b,29u)^a;
    a+=b; b=rotate_left(b,16u)^a;
    a+=b; b=rotate_left(b,24u)^a;
    a+=key2; b+=key0+2u;
    a+=b; b=rotate_left(b,13u)^a;
    a+=b; b=rotate_left(b,15u)^a;
    a+=b; b=rotate_left(b,26u)^a;
    a+=b; b=rotate_left(b,6u)^a;
    a+=key0; b+=key1+3u;
    a+=b; b=rotate_left(b,17u)^a;
    a+=b; b=rotate_left(b,29u)^a;
    a+=b; b=rotate_left(b,16u)^a;
    a+=b; b=rotate_left(b,24u)^a;
    a+=key1; b+=key2+4u;
    a+=b; b=rotate_left(b,13u)^a;
    a+=b; b=rotate_left(b,15u)^a;
    a+=b; b=rotate_left(b,26u)^a;
    a+=b; b=rotate_left(b,6u)^a;
    a+=key2; b+=key0+5u;
}
static inline uint32_t uniform_f32_bits(uint32_t word) {
    const uint32_t mantissa = word >> 9;
    if (mantissa == 0) return 0;
    const uint32_t top = 31u - static_cast<uint32_t>(__builtin_clz(mantissa));
    return ((top + 104u) << 23) | ((mantissa << (23u - top)) & 0x7fffffu);
}

void kernel_main() {
    constexpr uint32_t rows = @ROWS@, columns = @COLUMNS@, jobs = @JOBS@;
    constexpr uint32_t jobs_per_core = @JOBS_PER_CORE@;
    const uint32_t node = get_absolute_logical_y()*11 + get_absolute_logical_x();
    if (node >= jobs) return;
    Noc noc0(0);
    const auto state = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),@STATE_INPUT_SLOT@>(),
        get_common_arg_val<uint32_t>(@STATE_INPUT_SLOT@),4096);
    CircularBuffer scratch(get_compile_time_arg_val(0));
    CircularBuffer words(get_compile_time_arg_val(1));
    CircularBuffer next(get_compile_time_arg_val(2));
    scratch.reserve_back(1);
    noc0.async_read(state,CoreLocalMem<uint32_t>(scratch.get_write_ptr()),4096,{.page_id=0},{});
    noc0.async_read_barrier(); scratch.push_back(1); scratch.wait_front(1);
    const volatile tt_l1_ptr uint32_t* input =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch.get_read_ptr());
    const uint32_t key0=input[0], key1=input[1], count0=input[2], count1=input[3];
    scratch.pop_front(1);
    if (node == 0) {
        next.reserve_back(1);
        volatile tt_l1_ptr uint32_t* output =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(next.get_write_ptr());
        for (uint32_t i=0; i<1024; ++i) output[i]=0;
        const uint32_t low = count0 + (rows/2)*columns;
        output[0]=key0; output[1]=key1; output[2]=low;
        output[3]=count1 + static_cast<uint32_t>(low < count0);
        next.push_back(1);
    }
    for (uint32_t local=0; local<jobs_per_core; ++local) {
        const uint32_t job = node + local*110;
        if (job >= jobs) continue;
        words.reserve_back(1);
        volatile tt_l1_ptr uint32_t* output =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words.get_write_ptr());
        const uint32_t tile_row=job/(columns/32), tile_col=job%(columns/32);
        for (uint32_t r=0; r<32; r+=2) {
            const uint32_t row = tile_row*32 + r;
            for (uint32_t c=0; c<32; ++c) {
                const uint32_t column = tile_col*32 + c;
                const uint32_t low = count0 + (row/2)*columns + column;
                const uint32_t high = count1 + static_cast<uint32_t>(low < count0);
                uint32_t a,b; threefry(key0,key1,low,high,a,b);
                const uint32_t physical=(r/16)*512+(c/16)*256+(r%16)*16+c%16;
                output[physical] = uniform_f32_bits(a);
                output[physical+16] = uniform_f32_bits(b);
            }
        }
        words.push_back(1);
    }
}
