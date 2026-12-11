"""Isolated native-loop forward prototype, NOT a routed/accepted owner.

Developed outside the hash-bound production tree while Source305 trains.
Three bounded key sweeps replace Python dispatch per attention tile. Both
attention axes remain32; only Q/K/V/output and two row statistics reach DRAM.
Backward remains the complete Source305 candidate, not this forward component.
No model/semantic/physical-memory acceptance follows from descriptor tests.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path
from tt_finetune._runtime_bootstrap import bundled_site_packages
import struct

import torch
from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan

ROOT = Path(__file__).resolve().parent
ttl = None
tt_lang_operation = None


@dataclass(frozen=True)
class NativeLoopForwardPlan:
    geometry: TwoAxisEagerPlan

    def __post_init__(self):
        if not isinstance(self.geometry, TwoAxisEagerPlan):
            raise ValueError('native row loop requires typed actual geometry')
        if self.row_capacity > 32 or self.cb_bytes > 1408 * 1024:
            raise ValueError('native row loop exceeds actual bounded L1/CB admission')
        g = self.geometry
        if g.batch_size*g.heads*(g.tokens//32)*(g.dimension//32) >= 2**32:
            raise ValueError('native row loop exceeds32-bit physical tile addressing')

    @property
    def row_capacity(self):
        return 1 << ((self.geometry.dimension//32)-1).bit_length()

    def cbs(self):
        # Full row inputs use power-of-two physical capacity. Unused channel
        # slots are transport padding only: arithmetic always uses real D/32.
        cap = self.row_capacity
        pages = {0:cap, 1:cap, 14:cap, 16:cap, 17:cap}
        bf16 = {13,14,19}
        return [dict(buffer_index=i,data_format='BFloat16' if i in bf16 else 'Float32',
            page_size=2048 if i in bf16 else 4096,
            total_size=pages.get(i,1)*(2048 if i in bf16 else 4096),
            num_tiles=1,block_count=pages.get(i,1)) for i in range(21)]

    @property
    def cb_bytes(self):
        return sum(cb['total_size'] for cb in self.cbs())

    @property
    def vector_shape(self):
        g=self.geometry
        return g.batch_size*g.heads*g.tokens,g.dimension

    @property
    def statistics_shape(self):
        return self.vector_shape[0],32

    def program(self):
        g=self.geometry
        replacements={
            '@CTA_OFFSET@':str(len(self.cbs())),
            '@ST@':str(g.tokens//32),'@DT@':str(g.dimension//32),
            '@CAP@':str(self.row_capacity),'@BH@':str(g.batch_size*g.heads),
            '@CAUSAL@':str(g.causal).lower(),'@WINDOW@':str(g.window or 0),
            '@FILL_BITS@':str(struct.unpack('<I',struct.pack('<f',g.mask_fill))[0]),
            '@QK_PHASE@':str(g.k_phase('qk')),'@PV_PHASE@':str(g.k_phase('pv')),
        }
        def source(role):
            body=(ROOT/'cpp'/('two_axis_native_forward_'+role+'.cpp')).read_text()
            for old,new in replacements.items():body=body.replace(old,new)
            if '@' in body:raise ValueError('unbound native row template')
            return body
        # F32 values consumed by SFPU/carry must not acquire an extra FPU
        # truncation. MAX retains the qualified ordinary SRCA transpose mode.
        fp32={3,5,8,9,12,17}
        config=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',
            fp32_dest_acc_en=True,math_approx_mode=True,packer_l1_acc=False,
            dst_full_sync_en=False,unpack_to_dest_modes=[
                'Fp32' if i in fp32 else 'Default' for i in range(32)])
        return dict(format_version=1,num_tensors=6,num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[0,0]),cb_configs=self.cbs(),kernels=[
                dict(thread_type='noc',cpp_source=source('reader'),tensor_indices=[0,1,2,4,5],
                    kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute',cpp_source=source('compute'),tensor_indices=[],kernel_config=config),
                dict(thread_type='noc',cpp_source=source('writer'),tensor_indices=[3],
                    kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        from tt_finetune.kernels import tt_lang_streaming_row_carry as carry
        sdk=bundled_site_packages()/'pjrt_plugin_tt/tt-metal'
        names=['tt_metal/hw/inc/api/compute/'+name+'.h' for name in (
            'matmul','bcast','pack','tile_move_copy','eltwise_unary/where',
            'eltwise_unary/fill','eltwise_unary/exp','eltwise_unary/recip','eltwise_unary/typecast')]
        names+=['tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_where.h']
        spec=dict(geometry=vars(self.geometry),program=self.program(),version=1,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            direct_sdk_sha256={n:hashlib.sha256((sdk/n).read_bytes()).hexdigest() for n in names},
            qualified_reduction_dependency=carry.StreamingRowCarryPlan(1,'sum',False).identity())
        return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=16)
def build_native_loop_forward(plan):
    if not isinstance(plan,NativeLoopForwardPlan):
        raise ValueError('native forward needs a typed row-loop plan')
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    core_grid=native_attention_core_grid(plan.program())
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=core_grid)
    def probe(query,key,value,output,maximum,inverse):
        incoming=ttl.make_dataflow_buffer_like(query,shape=(1,1))
        out=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        row_max=ttl.make_dataflow_buffer_like(maximum,shape=(1,1))
        row_inverse=ttl.make_dataflow_buffer_like(inverse,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as item:
                tx=ttl.copy(query[0:1,0:1],item);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as item:
                with out.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
                with row_max.reserve() as target:target.store(item)
                with row_inverse.reserve() as target:target.store(item)
        @ttl.datamovement()
        def write():
            with out.wait() as item:
                tx=ttl.copy(item,output[0:1,0:1]);tx.wait()
            with row_max.wait() as item:
                tx=ttl.copy(item,maximum[0:1,0:1]);tx.wait()
            with row_inverse.wait() as item:
                tx=ttl.copy(item,inverse[0:1,0:1]);tx.wait()
    identity=plan.identity();program=plan.program()
    @tt_lang_operation(operation_id='tt_finetune.experimental.native_loop_forward.'+identity,
        arg_roles=('in','in','in','out','out','out'),version_tag='native-loop-forward-v1-'+identity)
    def operation(query,key,value,output,maximum,inverse):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(query,key,value,output,maximum,inverse)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=6;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1;operation._ttl_program=probe
    @wraps(operation)
    def checked(query,key,value,output,maximum,inverse):
        tensors=(query,key,value,output,maximum,inverse)
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2
        types=(torch.float32,torch.float32,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32)
        if (query.device.type!='xla' or any(t.device!=query.device or tuple(t.shape)!=shape or t.dtype!=dtype
                for t,shape,dtype in zip(tensors,shapes,types,strict=True))):
            raise ValueError('native forward changed its physical precision/geometry ABI')
        return operation(*tensors)
    return checked
