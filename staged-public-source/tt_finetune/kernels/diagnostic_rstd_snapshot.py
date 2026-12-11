"""Raw NoC-only snapshots of one FP32 statistic tile per token block.

Diagnostic only: output is a BF16 *byte container*, not converted values.
Two consecutive output pages contain each source tile's unchanged 4096 bytes.
"""
from copy import deepcopy


def raw_rstd_snapshot(template: dict, *, token_tiles: int, hidden_tiles: int) -> dict:
    if token_tiles < 1 or hidden_tiles < 2:
        raise ValueError("raw rstd snapshot needs positive token tiles and two output pages per row")
    result = deepcopy(template)
    reader = next(k for k in result["kernels"] if k["tensor_indices"] == [0])
    reader = deepcopy(reader)
    reader["tensor_indices"] = [0, 1]
    reader["cpp_source"] = r'''
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {
    const uint32_t node = get_absolute_logical_y() * 11 + get_absolute_logical_x();
    const auto source = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0, 1>(), 0>(),
        get_common_arg_val<uint32_t>(0), 4096);
    const auto output = TensorAccessor(TensorAccessorArgs<
        tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1, 1>(), 1>(),
        get_common_arg_val<uint32_t>(1), 2048);
    CircularBuffer scratch(get_compile_time_arg_val(0));
    Noc noc(0);
    for (uint32_t row = node; row < @TOKENS@; row += 110) {
        scratch.reserve_back(1);
        const uint32_t address = scratch.get_write_ptr();
        noc.async_read(source, CoreLocalMem<uint32_t>(address), 4096,
                       {.page_id = row * @HIDDEN@}, {});
        noc.async_read_barrier();
        for (uint32_t part = 0; part < 2; ++part) {
            noc.async_write(CoreLocalMem<uint32_t>(address + part * 2048),
                output, 2048, {}, {.page_id = row * 2 + part});
        }
        noc.async_write_barrier();
        scratch.push_back(1);
        scratch.wait_front(1);
        scratch.pop_front(1);
    }
}
'''.replace("@TOKENS@", str(token_tiles)).replace("@HIDDEN@", str(hidden_tiles))
    result["kernels"] = [reader]
    result["cb_configs"] = [{
        "buffer_index": 0, "data_format": "Float32", "page_size": 4096,
        "total_size": 4096, "num_tiles": 1, "block_count": 1,
    }]
    result["num_tensors"] = 2
    return result
