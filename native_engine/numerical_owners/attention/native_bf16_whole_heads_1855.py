"""Reuse the existing whole-head schedule for the unchanged BF16-score owner.

Independent complete heads change physical ownership only. Q/K order, additive
mask, BF16 score/PV boundaries, FP32 softmax and all adjoint helpers stay literal.
Isolated candidate: no production/default election or acceptance claim.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import torch
from tt_finetune.kernels.tt_lang_two_axis_bf16_score import BF16ScoreForwardPlan,BF16ScoreBackwardPlan,CONTRACT
from tt_finetune.kernels.tt_lang_two_axis_head_parallel_canonical import _WholeHeads,native_attention_core_grid

ttl=None
tt_lang_operation=None

@dataclass(frozen=True)
class WholeHeadBF16ForwardPlan(_WholeHeads,BF16ScoreForwardPlan):
    pass

@dataclass(frozen=True)
class WholeHeadBF16BackwardPlan(_WholeHeads,BF16ScoreBackwardPlan):
    pass

@lru_cache(maxsize=32)
def _build(plan):
    if not isinstance(plan,(BF16ScoreForwardPlan,BF16ScoreBackwardPlan)):
        raise ValueError('BF16-score native operation needs its typed plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    core_grid=native_attention_core_grid(plan.program())
    if isinstance(plan,BF16ScoreForwardPlan):
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,output,maximum,inverse):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            mx=ttl.make_dataflow_buffer_like(maximum,shape=(1,1))
            iv=ttl.make_dataflow_buffer_like(inverse,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with out.reserve() as target:target.store(item)
                    with mx.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
                    with iv.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with out.wait() as item:
                    tx=ttl.copy(item,output[0:1,0:1]);tx.wait()
                with mx.wait() as item:
                    tx=ttl.copy(item,maximum[0:1,0:1]);tx.wait()
                with iv.wait() as item:
                    tx=ttl.copy(item,inverse[0:1,0:1]);tx.wait()
        roles=('in',)*3+('out',)*3;types=[torch.bfloat16]*4+[torch.float32]*2
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2
        def entry(query,key,value,output,maximum,inverse):
            return invoke(query,key,value,output,maximum,inverse)
    elif plan.phase=='row_correction':
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with out.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with out.wait() as item:
                    tx=ttl.copy(item,correction[0:1,0:1]);tx.wait()
    elif plan.phase=='dq':
        @ttl.operation(grid=core_grid)
        def probe(query,key,value,dy,maximum,inverse,correction,dq):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with out.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with out.wait() as item:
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
                    with first.reserve() as target:target.store(item)
                    with second.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,dk[0:1,0:1]);tx.wait()
                with second.wait() as item:
                    tx=ttl.copy(item,dv[0:1,0:1]);tx.wait()
    if isinstance(plan,BF16ScoreBackwardPlan):
        roles=plan.arg_roles
        types=[torch.bfloat16]*4+[torch.float32]*3+[torch.bfloat16]*(len(roles)-7)
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*3+[plan.vector_shape]*(len(roles)-7)
        if plan.phase=='row_correction':
            def entry(query,key,value,dy,maximum,inverse,correction):
                return invoke(query,key,value,dy,maximum,inverse,correction)
        elif plan.phase=='dq':
            def entry(query,key,value,dy,maximum,inverse,correction,dq):
                return invoke(query,key,value,dy,maximum,inverse,correction,dq)
        else:
            def entry(query,key,value,dy,maximum,inverse,correction,dk,dv):
                return invoke(query,key,value,dy,maximum,inverse,correction,dk,dv)
    identity=plan.identity();program=plan.program()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.'+CONTRACT+'.'+identity,
        arg_roles=roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.physical_programs=operation.public_custom_calls=1
    operation.artifact_format=4;operation.safe_default=False;operation._ttl_program=probe
    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(roles) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or tuple(t.shape)!=s or t.dtype!=d
                for t,s,d in zip(args,shapes,types,strict=True))):
            raise ValueError('BF16-score operation changed actual precision/geometry/phase ABI')
        return operation(*args)
    return checked


def install():
    import tt_finetune.runtime.dense_two_axis_bf16_attention as owner
    owner.BF16ScoreForwardPlan=WholeHeadBF16ForwardPlan
    owner.BF16ScoreBackwardPlan=WholeHeadBF16BackwardPlan
    owner.build_bf16_score_forward=_build
    owner.build_bf16_score_backward=_build
