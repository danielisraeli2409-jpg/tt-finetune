// Same tile order; native FP32 DRAM is storage between complete W/H reductions.
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "tools/profiler/kernel_profiler.hpp"
void kernel_main() {
    constexpr uint32_t roles=@ROLES@,jobs=@JOBS@;
    constexpr uint32_t heights[roles]={@HEIGHTS@},widths[roles]={@WIDTHS@};
    constexpr uint32_t gradient_offsets[roles]={@GRADIENT_OFFSETS@};
    constexpr uint32_t row_offsets[roles]={@ROW_OFFSETS@};
    const uint32_t node=get_absolute_logical_y()*8+get_absolute_logical_x();
    CircularBuffer input(get_compile_time_arg_val(0)),scaler(get_compile_time_arg_val(1));
#if !@W_STAGE@
    CircularBuffer exponent(get_compile_time_arg_val(4));
#endif
    Noc noc0(0);
    auto input_args=TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,@CB_COUNT@>(),0>();
    TensorAccessor input_accessor(input_args,get_common_arg_val<uint32_t>(0),@W_STAGE@ ? 2048 : 4096);
    auto scaler_args=TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,@CB_COUNT@>(),1>();
    TensorAccessor scaler_accessor(scaler_args,get_common_arg_val<uint32_t>(1),2048);
    for(uint32_t job=node;job<jobs;job+=64) {
        const uint32_t layer=job/roles,role=job%roles;
        scaler.reserve_back(1);
        noc0.async_read(scaler_accessor,CoreLocalMem<uint32_t>(scaler.get_write_ptr()),2048,{.page_id=0},{});
        noc0.async_read_barrier();scaler.push_back(1);
#if !@W_STAGE@
        exponent.reserve_back(1);
        noc0.async_read(scaler_accessor,CoreLocalMem<uint32_t>(exponent.get_write_ptr()),2048,{.page_id=1},{});
        noc0.async_read_barrier();exponent.push_back(1);
#endif
        const uint32_t count=@W_STAGE@ ? heights[role]*widths[role] : heights[role];
        const uint32_t offset=@W_STAGE@ ? gradient_offsets[role]+layer*@GRADIENT_STRIDE@ : row_offsets[role]+layer*@ROW_STRIDE@;
        for(uint32_t page=0;page<count;++page) {
            input.reserve_back(1);
            noc0.async_read(input_accessor,CoreLocalMem<uint32_t>(input.get_write_ptr()),input_accessor.get_aligned_page_size(),{.page_id=offset+page},{});
            noc0.async_read_barrier();input.push_back(1);
        }
    }
}
