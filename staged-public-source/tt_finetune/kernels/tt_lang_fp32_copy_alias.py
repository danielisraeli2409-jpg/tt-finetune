"""Experimental shared-storage FP32 copy primitive for SDPA statistics.

CB0 retains the default matmul-operand unpack contract; CB1 has independent
FIFO counters over the SAME storage and uses full-FP32 copy unpack. This
isolates the representation/lifetime contract before changing SDPA arithmetic.
Nothing routes model execution here. A successful copy is not SDPA acceptance.
The qualified artifact format 3 represents phase aliases, but its emitted
metadata dropped CB1 for this same-format independent-counter proposal. The
bounded source087 attempt timed out. The executable builder is now fail-closed;
descriptor generation is retained solely as the rejected experiment's record.
No runtime patch is used. Use separate scratch storage for the next candidate.
"""

def fp32_copy_alias_program(*, rows, columns):
    if any(type(v) is not int or v <= 0 or v % 32 for v in (rows, columns)):
        raise ValueError('FP32 alias copy requires positive tiled integer geometry')
    jobs = rows // 32 * (columns // 32)
    reader = f'''#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "api/compile_time_args.h"
void kernel_main() {{
    Noc noc(0);
    CircularBuffer original(0), copy_alias(1);
    const auto source = TensorAccessor(
        TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),
        get_common_arg_val<uint32_t>(0),4096);
    for (uint32_t tile=0; tile<{jobs}u; ++tile) {{
        original.reserve_back(1); copy_alias.reserve_back(1);
        noc.async_read(source,CoreLocalMem<uint32_t>(original.get_write_ptr()),4096,{{.page_id=tile}},{{}});
        noc.async_read_barrier();
        original.push_back(1); copy_alias.push_back(1);
    }}
}}
'''
    compute = f'''#define FP32_DEST_ACC_EN 1
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {{
    CircularBuffer original(0), copy_alias(1), output(2);
    unary_op_init_common(1,2);
    for (uint32_t tile=0; tile<{jobs}u; ++tile) {{
        original.wait_front(1); copy_alias.wait_front(1); output.reserve_back(1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(1,1);
        copy_tile(1,0,0);
        tile_regs_commit(); tile_regs_wait();
        pack_tile(0,2); tile_regs_release();
        output.push_back(1);
        copy_alias.pop_front(1); original.pop_front(1);
    }}
}}
'''
    writer = f'''#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "api/compile_time_args.h"
void kernel_main() {{
    Noc noc(1); CircularBuffer output(2);
    const auto destination = TensorAccessor(
        TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),0>(),
        get_common_arg_val<uint32_t>(0),4096);
    for (uint32_t tile=0; tile<{jobs}u; ++tile) {{
        output.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),destination,4096,{{}},{{.page_id=tile}});
        noc.async_write_barrier(); output.pop_front(1);
    }}
}}
'''
    config = dict(type='ComputeKernelConfig', math_fidelity='HiFi4',
                  fp32_dest_acc_en=True, dst_full_sync_en=False,
                  bfp8_pack_precise=False, math_approx_mode=False,
                  unpack_to_dest_modes=['Fp32' if n == 1 else 'Default' for n in range(32)])
    buffers = [dict(buffer_index=index, alias_slot=slot, data_format='Float32',
                    page_size=4096, total_size=4096, num_tiles=1, block_count=1)
               for index, slot in ((0,0),(1,0),(2,1))]
    return dict(format_version=3, core_range=dict(start=[0,0],end=[0,0]),
                cb_configs=buffers, num_tensors=2, num_pipe_sync_semaphores=0,
                kernels=[dict(thread_type='noc',cpp_source=reader,tensor_indices=[0],
                              kernel_config=dict(type='ReaderKernelConfig')),
                         dict(thread_type='compute',cpp_source=compute,tensor_indices=[],
                              kernel_config=config),
                         dict(thread_type='noc',cpp_source=writer,tensor_indices=[1],
                              kernel_config=dict(type='WriterKernelConfig'))])


def build_tt_lang_fp32_copy_alias(*, rows, columns):
    fp32_copy_alias_program(rows=rows, columns=columns)
    raise RuntimeError(
        'Independent-counter same-format aliases are NOT qualified: source087 '
        'emitted CB1 format=255 and timed out; use separate FP32 scratch storage')
