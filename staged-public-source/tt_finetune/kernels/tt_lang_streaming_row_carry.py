"""Fixed two-axis tile MAX/SUM carry candidate, NOT accepted attention math.

One query tile, at most four key tiles and one compact accumulator. No S-sized
attention dimension occurs in the ABI or CBs. Reuse the actual SDK reduction
order/helper, including MAX accumulator layout, instead of summing separately
rounded row sums. FP32 carry pack/reload must still be qualified on silicon.
This primitive alone is NOT a complete forward/backward attention engine.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path
from tt_finetune._runtime_bootstrap import bundled_site_packages

import torch

ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class StreamingRowCarryPlan:
    key_tiles:int
    operation:str
    first:bool

    def __post_init__(self):
        # Physical tile/DST ceiling, independent of sequence length or model.
        if (type(self.key_tiles) is not int or not 1<=self.key_tiles<=4
                or type(self.operation) is not str or self.operation not in ('max','sum') or type(self.first) is not bool):
            raise ValueError('streaming row carry needs 1..4 physical key tiles, MAX/SUM and an explicit first flag')

    @property
    def input_shape(self):return 32,32*self.key_tiles
    @property
    def state_shape(self):return 32,32

    def program(self):
        accessor=lambda slot,local:f'TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<{slot},4>(),{local}>()'
        kind='MAX' if self.operation=='max' else 'SUM'
        reader=f'''
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
void kernel_main() {{
    Noc noc(0); CircularBuffer input(0), carry(1);
    const auto source=TensorAccessor({accessor(0,0)},get_common_arg_val<uint32_t>(0),4096);
    const auto previous=TensorAccessor({accessor(1,1)},get_common_arg_val<uint32_t>(1),4096);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<2,ckernel::PoolType::{kind},ckernel::ReduceDim::REDUCE_ROW>();
    if constexpr ({str(not self.first).lower()}) {{
        carry.reserve_back(1);
        noc.async_read(previous,CoreLocalMem<uint32_t>(carry.get_write_ptr()),4096,{{.page_id=0}},{{}});
        noc.async_read_barrier(); carry.push_back(1);
    }}
    for (uint32_t tile=0;tile<{self.key_tiles}u;++tile) {{
        input.reserve_back(1);
        noc.async_read(source,CoreLocalMem<uint32_t>(input.get_write_ptr()),4096,{{.page_id=tile}},{{}});
        noc.async_read_barrier(); input.push_back(1);
    }}
}}
'''
        accumulation=('compute_kernel_lib::NoAccumulation{}' if self.first else
            'compute_kernel_lib::Accumulate::at(1,1)')
        compute=f'''
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
void kernel_main() {{
    binary_op_init_common(0,2,3);
    cb_wait_front(2,1);
    compute_kernel_lib::reduce<PoolType::{kind},ReduceDim::REDUCE_ROW,0,2,3,
        compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile>(
        compute_kernel_lib::ReduceInputBlockShape::row({self.key_tiles}u),
        compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),{accumulation});
    cb_pop_front(2,1);
}}
'''
        writer=f'''
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {{
    Noc noc(1); CircularBuffer output(3);
    const auto target=TensorAccessor({accessor(2,0)},get_common_arg_val<uint32_t>(0),4096);
    output.wait_front(1);
    noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,4096,{{}},{{.page_id=0}});
    noc.async_write_barrier(); output.pop_front(1);
}}
'''
        kernel=lambda source,role,indices:dict(thread_type='compute' if role=='compute' else 'noc',
            cpp_source=source,tensor_indices=indices,kernel_config=(dict(type='ComputeKernelConfig',
                math_fidelity='HiFi4',fp32_dest_acc_en=True,math_approx_mode=False,
                # GMPOOL MAX needs within-face transpose on accumulator
                # reload. UnpackToDestFp32 bypasses that SRCA transpose.
                # Fast MAX outputs already have the input FPU precision;
                # SUM instead must retain its full FP32 accumulated state.
                unpack_to_dest_modes=['Fp32' if i==1 and self.operation=='sum' else 'Default' for i in range(32)]) if role=='compute' else
                dict(type='ReaderKernelConfig' if role=='reader' else 'WriterKernelConfig')))
        cbs=[dict(buffer_index=i,data_format='Float32',page_size=4096,total_size=pages*4096,
            num_tiles=1,block_count=pages) for i,pages in enumerate((2,1,1,1))]
        return dict(format_version=1,num_tensors=3,num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[0,0]),cb_configs=cbs,
            kernels=[kernel(reader,'reader',[0,1]),kernel(compute,'compute',[]),kernel(writer,'writer',[2])])

    def identity(self):
        root=bundled_site_packages()/'pjrt_plugin_tt/tt-metal/ttnn/cpp/ttnn/kernel_lib'
        helpers={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in (
            'reduce_helpers_compute.hpp','reduce_helpers_compute.inl','reduce_helpers_common.hpp',
            'reduce_helpers_dataflow.hpp','reduce_helpers_dataflow.inl')}
        return hashlib.sha256(json.dumps(dict(plan=vars(self),program=self.program(),version=1,
            reduction_helper_sha256=helpers,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_streaming_row_carry(plan):
    if not isinstance(plan,StreamingRowCarryPlan):raise ValueError('streaming carry requires its typed fixed-tile plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(1,1))
    def probe(tile,previous,output):
        incoming=ttl.make_dataflow_buffer_like(tile,shape=(1,1))
        state=ttl.make_dataflow_buffer_like(previous,shape=(1,1))
        target=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:
                tx=ttl.copy(tile[0:1,0:1],value);tx.wait()
            with state.reserve() as value:
                tx=ttl.copy(previous[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with state.wait() as old:
                    with target.reserve() as result:result.store(value+old)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx=ttl.copy(value,output[0:1,0:1]);tx.wait()
    identity=plan.identity();program=plan.program()
    @tt_lang_operation(operation_id='tt_finetune.streaming_row_carry.'+identity,
        arg_roles=('in','in','out'),version_tag='streaming-row-carry-v1-'+identity)
    def operation(tile,previous,output):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(tile,previous,output)
        compiled=compiled_ttl_program(probe)
        compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation.programs=[program];operation.output_shape=plan.state_shape
    operation.artifact_format=4;operation.safe_default=False
    operation.public_custom_calls=operation.physical_programs=1
    operation.source_geometry_identity=identity;operation._ttl_program=probe
    @wraps(operation)
    def checked(tile,previous,output):
        if (tile.device.type!='xla' or any(v.dtype!=torch.float32 or v.device!=tile.device or tuple(v.shape)!=s
                for v,s in zip((tile,previous,output),(plan.input_shape,plan.state_shape,plan.state_shape),strict=True))):
            raise ValueError('streaming row carry changed its fixed-tile native ABI')
        return operation(tile,previous,output)
    return checked
