// Bitwise BF16 channel gather, in the physical four-face 32x32 tile layout.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t tile_offset(uint32_t row,uint32_t column) {
    return ((row/16)*2+column/16)*256+(row%16)*16+column%16;
}

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t width = @COLUMN_TILES@;
    constexpr uint32_t order[@COLUMNS@] = {@ORDER@};
    const uint32_t node = get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto source = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),
        get_common_arg_val<uint32_t>(0),2048);
    CircularBuffer incoming(get_compile_time_arg_val(0));
    CircularBuffer scratch(get_compile_time_arg_val(2));
    for (uint32_t local=0; local<@JOBS_PER_NODE@; ++local) {
        const uint32_t job = node*@JOBS_PER_NODE@+local;
        if (job>=@JOBS@) continue;
        const uint32_t row = job/width, column = job%width;
        incoming.reserve_back(1);
        scratch.reserve_back(width);
        const uint32_t base = scratch.get_write_ptr();
        for (uint32_t tile=0; tile<width; ++tile)
            noc0.async_read(source,CoreLocalMem<uint32_t>(base+tile*2048),2048,
                {.page_id=row*width+tile},{});
        noc0.async_read_barrier();
        auto* result = reinterpret_cast<volatile uint16_t*>(incoming.get_write_ptr());
        const auto* values = reinterpret_cast<const volatile uint16_t*>(base);
        for (uint32_t r=0; r<32; ++r)
            for (uint32_t c=0; c<32; ++c) {
                const uint32_t source_column = order[column*32+c];
                result[tile_offset(r,c)] = values[(source_column/32)*1024+tile_offset(r,source_column%32)];
            }
        // Scratch is private reader memory; no push/pop generation is
        // published to compute. Its reserved base is reused after the barrier.
        incoming.push_back(1);
    }
}
