// Gather/zero BF16 words between distinct tiled projection widths.
// Each output tile fetches only its needed source tiles, never a whole head row.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t tile_offset(uint32_t row, uint32_t column) {
    return ((row/16)*2+column/16)*256+(row%16)*16+column%16;
}

void kernel_main() {
    Noc noc0(0);
    constexpr uint32_t source_width = @SOURCE_TILES@;
    constexpr uint32_t output_width = @OUTPUT_TILES@;
    constexpr uint32_t period = @PERIOD@;
    constexpr int32_t stride = @STRIDE@;
    constexpr int32_t order[@PERIOD@] = {@ORDER@};
    const uint32_t node = get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto source = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),
        get_common_arg_val<uint32_t>(0),2048);
    CircularBuffer incoming(get_compile_time_arg_val(0));
    CircularBuffer scratch(get_compile_time_arg_val(2));
    // Private reader scratch is reserved once and never published to compute.
    scratch.reserve_back(@SCRATCH_TILES@);
    const uint32_t base = scratch.get_write_ptr();
    for (uint32_t local=0; local<@JOBS_PER_NODE@; ++local) {
        const uint32_t job = node*@JOBS_PER_NODE@+local;
        if (job>=@JOBS@) continue;
        const uint32_t row = job/output_width, column = job%output_width;
        // The head-relative mapping fits local memory regardless of the
        // number of heads. Derive this tile's small read set at runtime.
        uint32_t tiles[@MAX_READS@];
        uint32_t count=0;
        for (uint32_t c=0; c<32; ++c) {
            const uint32_t output_column = column*32+c;
            const int32_t mapped = order[output_column%period];
            if (mapped < 0) continue;
            const uint32_t source_tile = (mapped+static_cast<int32_t>(output_column/period)*stride)/32;
            uint32_t slot=0;
            while (slot<count && tiles[slot]!=source_tile) ++slot;
            if (slot==count) tiles[count++] = source_tile;
        }
        incoming.reserve_back(1);
        for (uint32_t slot=0; slot<count; ++slot)
            noc0.async_read(source,CoreLocalMem<uint32_t>(base+slot*2048),2048,
                {.page_id=@SOURCE_ROW@*source_width+tiles[slot]},{});
        noc0.async_read_barrier();
        auto* result = reinterpret_cast<volatile uint16_t*>(incoming.get_write_ptr());
        const auto* values = reinterpret_cast<const volatile uint16_t*>(base);
        for (uint32_t c=0; c<32; ++c) {
            const uint32_t output_column = column*32+c;
            const int32_t mapped = order[output_column%period];
            const int32_t source_column = mapped < 0 ? -1 : mapped+static_cast<int32_t>(output_column/period)*stride;
            if (source_column < 0) {
                for (uint32_t r=0; r<32; ++r) result[tile_offset(r,c)] = 0;
            } else {
                uint32_t slot=0;
                while (tiles[slot] != static_cast<uint32_t>(source_column)/32) ++slot;
                for (uint32_t r=0; r<32; ++r)
                    result[tile_offset(r,c)] = values[slot*1024+tile_offset(r,source_column%32)];
            }
        }
        incoming.push_back(1);
    }
}
