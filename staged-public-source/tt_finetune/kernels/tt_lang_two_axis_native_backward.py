"""Isolated complete bounded native-loop backward candidate, not accepted.

Three constant-count programs: compact row correction; dQ; dK/dV. Reuse the
sealed forward score/exp helpers without changing their source. All attention
tiles are32x32; row/channel FIFOs depend on D, never S. Only a compact row
correction and terminal vector gradients reach DRAM. Tests are not math proof.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path
from tt_finetune._runtime_bootstrap import bundled_site_packages
import re

import torch
from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan

ROOT=Path(__file__).resolve().parent
ttl=None
tt_lang_operation=None
PHASES=('row_correction','dq','dkdv')


@dataclass(frozen=True)
class NativeLoopBackwardPlan:
    geometry:TwoAxisEagerPlan
    phase:str

    def __post_init__(self):
        if not isinstance(self.geometry,TwoAxisEagerPlan) or self.phase not in PHASES:
            raise ValueError('native backward requires actual geometry and an explicit phase')
        NativeLoopForwardPlan(self.geometry)
        if self.cb_bytes>1408*1024:raise ValueError('native backward exceeds bounded L1 admission')

    @property
    def row_capacity(self):return NativeLoopForwardPlan(self.geometry).row_capacity
    @property
    def vector_shape(self):return NativeLoopForwardPlan(self.geometry).vector_shape
    @property
    def statistics_shape(self):return NativeLoopForwardPlan(self.geometry).statistics_shape
    @property
    def phase_index(self):return PHASES.index(self.phase)

    def cbs(self):
        cap=self.row_capacity
        pages={0:cap,1:cap,2:cap,14:cap,16:cap,17:cap,22:cap,28:cap,29:cap}
        bf16={2,13,14,19,21,24,31}
        if self.phase=='dkdv':bf16.add(26) # distinct terminal dV writer FIFO
        return [dict(buffer_index=i,data_format='BFloat16' if i in bf16 else 'Float32',
            page_size=2048 if i in bf16 else 4096,
            total_size=pages.get(i,1)*(2048 if i in bf16 else 4096),
            num_tiles=1,block_count=pages.get(i,1)) for i in range(32)]

    @property
    def cb_bytes(self):return sum(c['total_size'] for c in self.cbs())
    @property
    def arg_roles(self):
        return (('in',)*6+('out',) if self.phase=='row_correction' else
            ('in',)*7+('out',)*(2 if self.phase=='dkdv' else 1))

    def program(self):
        g=self.geometry;forward=NativeLoopForwardPlan(g).program()
        helpers=forward['kernels'][1]['cpp_source'].split('\nvoid kernel_main() {',1)[0]
        assert 'void score_tile()' in helpers and 'void kernel_main()' not in helpers
        replacements={'@FORWARD_HELPERS@':helpers,'@PHASE@':str(self.phase_index),
            '@ST@':str(g.tokens//32),'@DT@':str(g.dimension//32),'@CAP@':str(self.row_capacity),
            '@BH@':str(g.batch_size*g.heads),'@CAUSAL@':str(g.causal).lower(),
            '@WINDOW@':str(g.window or 0),'@CTA_OFFSET@':str(len(self.cbs())),
            '@DQ_PHASE@':str(g.k_phase('dq')),'@DK_PHASE@':str(g.k_phase('dk')),
            '@DV_PHASE@':str(g.k_phase('dv')),'@DP_PHASE@':str(g.k_phase('dp'))}
        def source(role):
            value=(ROOT/'cpp'/('two_axis_native_backward_'+role+'.cpp')).read_text()
            for old,new in replacements.items():value=value.replace(old,new)
            if re.search(r'@[A-Z_]+@',value):raise ValueError('unbound native backward template')
            return value
        # Original boundary reload versus full-FP32 intra-phase reload; SFPU
        # probability/row/mask operands also need their actual FP32 words.
        fp32={3,5,8,9,12,17,20,23,25,29}
        compute=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',fp32_dest_acc_en=True,
            math_approx_mode=True,packer_l1_acc=False,dst_full_sync_en=False,
            unpack_to_dest_modes=['Fp32' if i in fp32 else 'Default' for i in range(32)])
        read_indices=list(range(6 if self.phase_index==0 else 7))
        write_indices=([6] if self.phase_index==0 else [7] if self.phase_index==1 else [7,8])
        return dict(format_version=1,num_tensors=len(self.arg_roles),num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[0,0]),cb_configs=self.cbs(),kernels=[
                dict(thread_type='noc',cpp_source=source('reader'),tensor_indices=read_indices,
                    kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute',cpp_source=source('compute'),tensor_indices=[],kernel_config=compute),
                dict(thread_type='noc',cpp_source=source('writer'),tensor_indices=write_indices,
                    kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        from tt_finetune.kernels import tt_lang_streaming_row_carry as carry
        sdk=bundled_site_packages()/'pjrt_plugin_tt/tt-metal'
        deps=['tt_metal/hw/inc/api/compute/'+n+'.h' for n in ('eltwise_binary_sfpu','transpose','bcast')]
        value=dict(geometry=vars(self.geometry),phase=self.phase,program=self.program(),version=1,
            forward_dependency=NativeLoopForwardPlan(self.geometry).identity(),
            sdk_sha256={n:hashlib.sha256((sdk/n).read_bytes()).hexdigest() for n in deps},
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_native_loop_backward(plan):
    if not isinstance(plan,NativeLoopBackwardPlan):raise ValueError('native backward needs its typed phase')
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    core_grid=native_attention_core_grid(plan.program())
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if plan.phase=='row_correction':
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            dst=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with dst.reserve() as out:out.store(item)
            @ttl.datamovement()
            def write():
                with dst.wait() as item:
                    tx=ttl.copy(item,correction[0:1,0:1]);tx.wait()
    elif plan.phase=='dq':
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction,dq):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            dst=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with dst.reserve() as out:out.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with dst.wait() as item:
                    tx=ttl.copy(item,dq[0:1,0:1]);tx.wait()
    else:
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction,dk,dv):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(dk,shape=(1,1))
            second=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with first.reserve() as out:out.store(ttl.math.typecast(item,torch.bfloat16))
                    with second.reserve() as out:out.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,dk[0:1,0:1]);tx.wait()
                with second.wait() as item:
                    tx=ttl.copy(item,dv[0:1,0:1]);tx.wait()
    identity=plan.identity();program=plan.program()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    # TT-Lang derives the public tensor arity from the literal Python
    # signature at registration. A *args adapter advertises zero tensors.
    if plan.phase_index==0:
        def entry(query,key,value,dy,maximum,inverse,correction):
            return invoke(query,key,value,dy,maximum,inverse,correction)
    elif plan.phase_index==1:
        def entry(query,key,value,dy,maximum,inverse,correction,dq):
            return invoke(query,key,value,dy,maximum,inverse,correction,dq)
    else:
        def entry(query,key,value,dy,maximum,inverse,correction,dk,dv):
            return invoke(query,key,value,dy,maximum,inverse,correction,dk,dv)
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.native_loop_backward.'+identity,
        arg_roles=plan.arg_roles,version_tag='native-loop-backward-v1-'+identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1;operation._ttl_program=probe
    @wraps(operation)
    def checked(*args):
        types=[torch.float32,torch.float32,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32,torch.float32]
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*3
        if plan.phase_index:types += [torch.bfloat16]*(len(plan.arg_roles)-7);shapes += [plan.vector_shape]*(len(plan.arg_roles)-7)
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or t.dtype!=dtype or tuple(t.shape)!=shape
                for t,dtype,shape in zip(args,types,shapes,strict=True))):
            raise ValueError('native backward changed its actual precision/geometry/phase ABI')
        return operation(*args)
    return checked
