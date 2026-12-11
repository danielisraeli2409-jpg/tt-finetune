"""One physical MMA tile plus an explicit Original-TT reduction carry.

Preserve phase boundaries rather than summing rounded BF16 partial matmuls.
Between original phases use the original partial reload; inside a phase an
external tile handoff must retain full FP32 DST state. Scratch has no sequence
dimension. This candidate is not an attention/model numerical acceptance.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path

import torch

ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class TileMatmulCarryPlan:
    operand_dtype:torch.dtype
    output_dtype:torch.dtype
    first:bool
    transpose_a:bool=False
    transpose_b:bool=False
    reference_k_phase:int=1
    reference_phase_boundary:bool=True

    def __post_init__(self):
        if (self.operand_dtype not in (torch.bfloat16,torch.float32)
                or self.output_dtype not in (torch.bfloat16,torch.float32)
                or any(type(v) is not bool for v in (self.first,self.transpose_a,self.transpose_b,self.reference_phase_boundary))
                or type(self.reference_k_phase) is not int or self.reference_k_phase<=0
                or self.operand_dtype==torch.float32 and self.output_dtype!=torch.float32):
            raise ValueError('tile MMA carry needs typed precision, original phase and explicit transpose/lifetime flags')

    def program(self):
        a=lambda index,local:f'TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<{index},5>(),{local}>()'
        size=4 if self.operand_dtype==torch.float32 else 2
        output_size=4 if self.output_dtype==torch.float32 else 2
        reader=f'''
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {{
    Noc noc(0); CircularBuffer lhs(0),rhs(1),previous(2);
    const auto left=TensorAccessor({a(0,0)},get_common_arg_val<uint32_t>(0),{size*1024});
    const auto right=TensorAccessor({a(1,1)},get_common_arg_val<uint32_t>(1),{size*1024});
    const auto carry=TensorAccessor({a(2,2)},get_common_arg_val<uint32_t>(2),4096);
    lhs.reserve_back(1); rhs.reserve_back(1);
    noc.async_read(left,CoreLocalMem<uint32_t>(lhs.get_write_ptr()),{size*1024},{{.page_id=0}},{{}});
    noc.async_read(right,CoreLocalMem<uint32_t>(rhs.get_write_ptr()),{size*1024},{{.page_id=0}},{{}});
    if constexpr ({str(not self.first).lower()}) {{
        previous.reserve_back(1);
        noc.async_read(carry,CoreLocalMem<uint32_t>(previous.get_write_ptr()),4096,{{.page_id=0}},{{}});
    }}
    noc.async_read_barrier();lhs.push_back(1);rhs.push_back(1);
    if constexpr ({str(not self.first).lower()}) previous.push_back(1);
}}
'''
        transpose=''
        lhs=0
        if self.transpose_a:
            lhs=4
            transpose='''
    transpose_init(0);tile_regs_acquire();transpose_tile(0,0,0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);tile_regs_release();cb_push_back(4,1);
'''
        reload=''
        if not self.first:
            reload='''
    copy_tile_to_dst_init_short_with_dt(1,2);cb_wait_front(2,1);
    copy_block_matmul_partials(2,0,0,1);cb_pop_front(2,1);
    reconfig_data_format_srca(2,1);
'''
        compute=f'''
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
void kernel_main() {{
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,3);
    cb_wait_front(0,1);cb_wait_front(1,1);
{transpose}
    matmul_block_init({lhs},1,{int(self.transpose_b)},1,1,{self.reference_k_phase});
    tile_regs_acquire();
{reload}
    matmul_block_init({lhs},1,{int(self.transpose_b)},1,1,{self.reference_k_phase});
    matmul_block({lhs},1,0,0,0,{int(self.transpose_b)},1,1,{self.reference_k_phase});
    tile_regs_commit();cb_reserve_back(3,1);tile_regs_wait();
    pack_reconfig_data_format(3);pack_tile(0,3);tile_regs_release();cb_push_back(3,1);
    cb_pop_front(0,1);cb_pop_front(1,1);
    {('cb_pop_front(4,1);' if self.transpose_a else '')}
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
    Noc noc(1);CircularBuffer output(3);
    const auto target=TensorAccessor({a(3,0)},get_common_arg_val<uint32_t>(0),{output_size*1024});
    output.wait_front(1);
    noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,{output_size*1024},{{}},{{.page_id=0}});
    noc.async_write_barrier();output.pop_front(1);
}}
'''
        operand_format='Float32' if size==4 else 'BFloat16'
        descriptions=[(operand_format,size*1024),(operand_format,size*1024),('Float32',4096),
            ('Float32' if output_size==4 else 'BFloat16',output_size*1024),(operand_format,size*1024)]
        cbs=[dict(buffer_index=i,data_format=d,page_size=n,total_size=n,num_tiles=1,block_count=1)
            for i,(d,n) in enumerate(descriptions)]
        # Match the established TTNN partial reload at its original boundary;
        # never truncate a full-precision handoff inside that logical phase.
        config=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',fp32_dest_acc_en=True,
            math_approx_mode=False,packer_l1_acc=False,dst_full_sync_en=False,
            unpack_to_dest_modes=['Fp32' if i==2 and not self.reference_phase_boundary else 'Default' for i in range(32)])
        return dict(format_version=1,num_tensors=4,num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[0,0]),cb_configs=cbs,kernels=[
                dict(thread_type='noc',cpp_source=reader,tensor_indices=[0,1,2],kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute',cpp_source=compute,tensor_indices=[],kernel_config=config),
                dict(thread_type='noc',cpp_source=writer,tensor_indices=[3],kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        value=dict(plan={k:str(v) if isinstance(v,torch.dtype) else v for k,v in vars(self).items()},
            program=self.program(),version=1,implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=128)
def build_tile_matmul_carry(plan):
    if not isinstance(plan,TileMatmulCarryPlan):raise ValueError('tile MMA carry requires its typed reduction context')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    if plan.output_dtype==torch.float32:
        @ttl.operation(grid=(1,1))
        def probe(lhs,rhs,previous,output):
            source=ttl.make_dataflow_buffer_like(lhs,shape=(1,1))
            target=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            @ttl.datamovement()
            def read():
                with source.reserve() as value:
                    tx=ttl.copy(lhs[0:1,0:1],value);tx.wait()
            @ttl.compute()
            def compute():
                with source.wait() as value:
                    with target.reserve() as result:result.store(ttl.math.typecast(value,torch.float32))
            @ttl.datamovement()
            def write():
                with target.wait() as value:
                    tx=ttl.copy(value,output[0:1,0:1]);tx.wait()
    else:
        @ttl.operation(grid=(1,1))
        def probe(lhs,rhs,previous,output):
            source=ttl.make_dataflow_buffer_like(lhs,shape=(1,1))
            target=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            @ttl.datamovement()
            def read():
                with source.reserve() as value:
                    tx=ttl.copy(lhs[0:1,0:1],value);tx.wait()
            @ttl.compute()
            def compute():
                with source.wait() as value:
                    with target.reserve() as result:result.store(value)
            @ttl.datamovement()
            def write():
                with target.wait() as value:
                    tx=ttl.copy(value,output[0:1,0:1]);tx.wait()
    identity=plan.identity();program=plan.program()
    @tt_lang_operation(operation_id='tt_finetune.tile_matmul_carry.'+identity,
        arg_roles=('in','in','in','out'),version_tag='tile-matmul-carry-v1-'+identity)
    def operation(lhs,rhs,previous,output):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(lhs,rhs,previous,output)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=4;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation.programs=[program];operation.output_shape=(32,32)
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1
    operation.source_geometry_identity=identity;operation._ttl_program=probe
    @wraps(operation)
    def checked(lhs,rhs,previous,output):
        types=(plan.operand_dtype,plan.operand_dtype,torch.float32,plan.output_dtype)
        if (lhs.device.type!='xla' or any(tuple(v.shape)!=(32,32) or v.dtype!=t or v.device!=lhs.device
                for v,t in zip((lhs,rhs,previous,output),types,strict=True))):
            raise ValueError('tile MMA carry changed its fixed native operand/state ABI')
        return operation(lhs,rhs,previous,output)
    return checked
