"""Two-axis FP32 Q/K adjoints for the canonical eager numerical contract.

Keep the qualified score, softmax, row correction, full-geometry MMA phase and
BF16 dP/dV boundaries. Unlike the compiled projection bridge, canonical position
backward consumes FP32 dQ/dK BEFORE its individual BF16 product casts. Do not
silently substitute the compiled bridge's terminal BF16 gradients.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path

import torch

from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan

ttl=None
tt_lang_operation=None


def _once(body,old,new):
    if body.count(old)!=1:
        raise ValueError('canonical adjoint dependency boundary changed: '+old)
    return body.replace(old,new,1)


@dataclass(frozen=True)
class CanonicalFP32BackwardPlan(NativeLoopBackwardPlan):
    def __post_init__(self):
        if self.phase not in ('dq','dkdv'):
            raise ValueError('canonical FP32 variant owns only terminal Q/K phases')
        super().__post_init__()

    def cbs(self):
        result=super().cbs()
        for row in result:
            if row['buffer_index'] in (19,21):
                row.update(data_format='Float32',page_size=4096,total_size=row['block_count']*4096)
        return result

    def program(self):
        result=super().program()
        compute=result['kernels'][1]
        body=compute['cpp_source']
        for role,target in (('dq',19),('dk',21)):
            phase=self.geometry.k_phase(role)
            body=_once(body,f'{target},{phase},true>',f'{target},{phase},false>')
        compute['cpp_source']=body
        # FP32 terminal K transpose must not round through BF16 unpack.
        compute['kernel_config']['unpack_to_dest_modes'][21]='Fp32'
        writer=result['kernels'][2]
        body=writer['cpp_source']
        body=_once(body,'get_common_arg_val<uint32_t>(0),2048)',
            'get_common_arg_val<uint32_t>(0),4096)')
        body=_once(body,'target,2048,{},','target,4096,{},')
        writer['cpp_source']=body
        return result

    def identity(self):
        value=dict(contract='canonical_eager_FP32_QK_terminal_v1',geometry=vars(self.geometry),
            phase=self.phase,program=self.program(),
            unchanged_dependency_identity=NativeLoopBackwardPlan(self.geometry,self.phase).identity(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_canonical_backward(plan):
    if not isinstance(plan,CanonicalFP32BackwardPlan):
        raise ValueError('canonical backward requires its explicit FP32 terminal plan')
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    core_grid=native_attention_core_grid(plan.program())
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    if plan.phase=='dq':
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction,dq):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            dst=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    transaction=ttl.copy(query[0:1,0:1],item);transaction.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with dst.reserve() as out:out.store(item)
            @ttl.datamovement()
            def write():
                with dst.wait() as item:
                    transaction=ttl.copy(item,dq[0:1,0:1]);transaction.wait()
    else:
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction,dk,dv):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(dk,shape=(1,1))
            second=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    transaction=ttl.copy(query[0:1,0:1],item);transaction.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with first.reserve() as out:out.store(item)
                    with second.reserve() as out:out.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    transaction=ttl.copy(item,dk[0:1,0:1]);transaction.wait()
                with second.wait() as item:
                    transaction=ttl.copy(item,dv[0:1,0:1]);transaction.wait()
    identity=plan.identity();program=plan.program()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    if plan.phase=='dq':
        def entry(query,key,value,dy,maximum,inverse,correction,dq):
            return invoke(query,key,value,dy,maximum,inverse,correction,dq)
    else:
        def entry(query,key,value,dy,maximum,inverse,correction,dk,dv):
            return invoke(query,key,value,dy,maximum,inverse,correction,dk,dv)
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.canonical_two_axis_backward.'+identity,
        arg_roles=plan.arg_roles,version_tag='canonical-two-axis-backward-v1-'+identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1;operation._ttl_program=probe
    @wraps(operation)
    def checked(*args):
        types=[torch.float32,torch.float32,torch.bfloat16,torch.bfloat16,
            torch.float32,torch.float32,torch.float32,torch.float32]
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*3+[plan.vector_shape]
        if plan.phase=='dkdv':types.append(torch.bfloat16);shapes.append(plan.vector_shape)
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(
                tensor.device!=args[0].device or tensor.dtype!=dtype or tuple(tensor.shape)!=shape
                for tensor,dtype,shape in zip(args,types,shapes,strict=True))):
            raise ValueError('canonical adjoint changed FP32 Q/K, BF16 V, or actual phase geometry')
        return operation(*args)
    return checked
