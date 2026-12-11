"""Ordered FP32 scalar/additive-mask extension of the canonical BF16-P core.

Both score axes remain32. Preserve every scalar PACK and the actual mask
placement; additive backward is identity, NOT Boolean overwrite. Q/K adjoints
stay FP32 for the caller's positional derivative. Component qualification and
public/model qualification are separate. Existing kernels are not edited.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
import math
from pathlib import Path
import struct

import torch

from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from .tt_lang_two_axis_canonical_backward import CanonicalFP32BackwardPlan
from . import tt_lang_two_axis_typed_attention as typed

ROOT=Path(__file__).resolve().parent
ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class CanonicalScorePhases:
    operations:tuple
    mask_after_phase:int

    def __post_init__(self):
        from tt_finetune.runtime.dense_score_pipeline import DenseScoreScalarPhase
        if (not isinstance(self.operations,tuple) or type(self.mask_after_phase) is not int
                or not 0<=self.mask_after_phase<=len(self.operations)):
            raise ValueError('canonical score needs actual ordered phases and mask placement')
        for operation,scalar,dtype in self.operations:
            DenseScoreScalarPhase(operation,scalar,dtype)
            if dtype!=torch.float32:raise NotImplementedError('canonical score extension owns FP32 phases only')
            value=scalar if operation=='mul' else 1./scalar
            try:rounded=struct.unpack('<f',struct.pack('<f',value))[0]
            except OverflowError as error:raise ValueError('canonical scalar exceeds FP32') from error
            if not math.isfinite(rounded) or rounded<=0:raise ValueError('canonical scalar not finite positive FP32')


def _scalar_fifo(cb,phase):
    operation,scalar,_=phase
    if operation=='div':
        # Reciprocal-based unary DIV can cross a BF16 probability boundary.
        # Preserve the literal FP32 tensor DIV in forward and its adjoint.
        from .tt_lang_two_axis_flattened_mqa import _tensor_divide_fifo
        return _tensor_divide_fifo(cb,scalar)
    bits=struct.unpack('<I',struct.pack('<f',scalar))[0]
    return typed.scalar_fifo(cb,bits,bf16_phase=False)


def _once(body,old,new):
    if body.count(old)!=1:raise ValueError('canonical ordered-score dependency changed: '+old[:80])
    return body.replace(old,new,1)


def _post_mask_scalar_score(phases):
    # CB4 deliberately uses ordinary unpack for the qualified MAX/subtract
    # path. Reading it for an earlier FP32 scalar rounds that scalar's input.
    # Keep ADD and the subsequent scalar PACKs on FP32 CB3, then publish the
    # final score to unchanged CB4. No extra CB, DRAM tensor or geometry case.
    return '''    // FP32_POST_MASK_SCALAR_OPERAND
    cb_wait_front(3,1);cb_wait_front(5,1);
    unary_op_init_common(3,3);tile_regs_acquire();
    copy_tile_to_dst_init_short(3);copy_tile(3,0,0);
    copy_tile_to_dst_init_short_with_dt(3,5);copy_tile(5,0,1);
    add_binary_tile_init();add_binary_tile(0,1,0);
    tile_regs_commit();tile_regs_wait();
    cb_pop_front(3,1);cb_reserve_back(3,1);
    pack_reconfig_data_format(3);pack_tile(0,3);
    tile_regs_release();cb_push_back(3,1);cb_pop_front(5,1);
'''+''.join(_scalar_fifo(3,phase) for phase in phases)+'''
    cb_wait_front(3,1);compute_kernel_hw_startup(3,4);
    copy_tile_to_dst_init_short(3);tile_regs_acquire();copy_tile(3,0,0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);cb_pop_front(3,1);
}

'''


def _specialize(program,plan,*,backward):
    g=plan.geometry
    if not math.isfinite(g.mask_fill) or not g.mask_fill<0:
        raise ValueError('canonical additive extension needs observed finite negative mask words')
    bits=struct.unpack('<I',struct.pack('<f',g.mask_fill))[0]
    reader=program['kernels'][0]
    old='bits[i]=permitted?0x3f800000u:0u;' if not backward else '))?0x3f800000u:0u;'
    new=f'bits[i]=permitted?0u:{bits}u;' if not backward else f'))?0u:{bits}u;'
    reader['cpp_source']=_once(reader['cpp_source'],old,new)
    compute=program['kernels'][1];body=compute['cpp_source']
    start=body.index('    // SFPU bit selection preserves');end=body.index('template <PoolType kind',start)
    split=plan.score_phases.mask_after_phase
    before=''.join(_scalar_fifo(3,phase) for phase in plan.score_phases.operations[:split])
    after=plan.score_phases.operations[split:]
    add=(ROOT/'cpp/two_axis_fp32_additive_score.cpp').read_text().rstrip()
    assert add.endswith('}')
    epilogue=_post_mask_scalar_score(after) if after else add+'\n\n'
    body=body[:start]+before+epilogue+body[end:]
    if backward and plan.phase!='row_correction':
        start=body.index('void score_gradient() {');end=body.index('template <uint32_t source,uint32_t output>',start)
        # Reuse the qualified full-FP32 softmax VJP PACK, without its alpha
        # or Boolean-mask derivative. Apply every observed phase in reverse.
        prefix=(ROOT/'cpp/two_axis_frozen_score_gradient.cpp').read_text().split(
            '    // The observed compiled frontend eliminates',1)[0]
        phases=''.join(_scalar_fifo(20,phase) for phase in reversed(plan.score_phases.operations))
        transfer='''    cb_wait_front(20,1);compute_kernel_hw_startup(20,27);
    copy_tile_to_dst_init_short(20);tile_regs_acquire();copy_tile(20,0,0);
    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);cb_pop_front(20,1);
}
'''
        body=body[:start]+prefix+phases+transfer+body[end:]
        if plan.phase=='dq':
            marker='#elif 1 == 1\n                score_gradient();cb_wait_front(22,capacity);'
            body=_once(body,marker,marker.replace('score_gradient();','score_gradient();cb_wait_front(27,1);'))
    compute['cpp_source']='#include "api/compute/eltwise_binary_sfpu.h"\n#include "api/compute/eltwise_unary/binop_with_scalar.h"\n'+body
    return program


def _identity(plan,parent):
    value=dict(contract='canonical_FP32_ordered_scalar_additive_BF16_P_FP32_QK_adjoint_v1',
        score_phases=[(op,value,str(dtype)) for op,value,dtype in plan.score_phases.operations],
        mask_after_phase=plan.score_phases.mask_after_phase,program=plan.program(),parent=parent,
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scalar_FIFO_dependency_sha256=hashlib.sha256(Path(typed.__file__).read_bytes()).hexdigest())
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class CanonicalScoreForwardPlan(NativeLoopForwardPlan):
    score_phases:CanonicalScorePhases

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.score_phases,CanonicalScorePhases):raise ValueError('typed canonical score phases required')

    def program(self):return _specialize(super().program(),self,backward=False)
    def identity(self):return _identity(self,NativeLoopForwardPlan(self.geometry).identity())


@dataclass(frozen=True)
class CanonicalScoreCorrectionPlan(NativeLoopBackwardPlan):
    score_phases:CanonicalScorePhases

    def __post_init__(self):
        super().__post_init__()
        if self.phase!='row_correction' or not isinstance(self.score_phases,CanonicalScorePhases):
            raise ValueError('typed canonical row-correction phase required')

    def program(self):return _specialize(super().program(),self,backward=True)
    def identity(self):return _identity(self,NativeLoopBackwardPlan(self.geometry,self.phase).identity())


@dataclass(frozen=True)
class CanonicalScoreBackwardPlan(CanonicalFP32BackwardPlan):
    score_phases:CanonicalScorePhases

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.score_phases,CanonicalScorePhases):raise ValueError('typed canonical QK adjoint phase required')

    def program(self):return _specialize(super().program(),self,backward=True)
    def identity(self):return _identity(self,CanonicalFP32BackwardPlan(self.geometry,self.phase).identity())

@lru_cache(maxsize=32)
def build_canonical_score_backward(plan):
    if not isinstance(plan,CanonicalScoreBackwardPlan):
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
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.canonical_ordered_score_backward.'+identity,
        arg_roles=plan.arg_roles,version_tag='canonical-ordered-score-backward-v1-'+identity)(entry)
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
