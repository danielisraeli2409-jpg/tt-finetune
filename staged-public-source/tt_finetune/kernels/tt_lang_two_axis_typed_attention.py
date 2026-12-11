"""Unrouted typed two-axis score/adjoint prototype; NO numerical acceptance.

Keep BF16-first versus FP32-later QK, scalar, additive mask, probability and
adjoint boundaries. Separate SDK loss-forward remains a different owner.
Reuse existing bounded native descriptors without editing qualified kernels.
Physical vectors may include explicitly cleared non-model channels; that
transport and complete D80 component exactness must be independently proved.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

import torch
from tt_finetune.kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from tt_finetune.kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from tt_finetune.kernels import tt_lang_two_axis_bf16_score as bf16
from tt_finetune.kernels import tt_lang_two_axis_fp32_probability as fp32


CONTRACT='experimental_two_axis_typed_QK_scalar_finite_positive_zero_mask_v1'


def once(body,old,new):
    if body.count(old)!=1:raise ValueError('typed bounded dependency changed: '+old[:80])
    return body.replace(old,new,1)


def admit(plan):
    g=plan.geometry
    if (not g.causal or g.window is not None or g.mask_fill!=torch.finfo(torch.bfloat16).min
            or type(plan.alpha) is not float or not math.isfinite(plan.alpha) or plan.alpha<=0):
        raise ValueError('typed prototype needs observed finite BF16-min additive causal mask and positive scalar')
    try:value=struct.unpack('<f',struct.pack('<f',plan.alpha))[0]
    except OverflowError as error:raise ValueError('typed scalar exceeds FP32') from error
    if not math.isfinite(value) or value<=0:raise ValueError('typed scalar is not finite positive FP32')


def scalar_bits(plan,*,bf16_phase):
    # Immutable scalar metadata, NOT a CPU training or evolving-tensor oracle.
    value=float(torch.tensor(plan.alpha,dtype=torch.bfloat16)) if bf16_phase else plan.alpha
    return struct.unpack('<I',struct.pack('<f',value))[0]


def scalar_fifo(cb,bits,*,bf16_phase):
    cast=('    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();\n'
          '    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);\n') if bf16_phase else ''
    # Compute is this FIFO's ONE producer/consumer. Retire the old slot only
    # after unpack completes, before reserving/publishing its next generation.
    return f'''    cb_wait_front({cb},1);compute_kernel_hw_startup({cb},{cb});
    copy_tile_to_dst_init_short({cb});tile_regs_acquire();copy_tile({cb},0,0);
    binop_with_scalar_tile_init();{{volatile int32_t scalar={bits}u;mul_unary_tile(0,scalar);}}
'''+cast+f'''    tile_regs_commit();tile_regs_wait();cb_pop_front({cb},1);cb_reserve_back({cb},1);
    pack_reconfig_data_format({cb});pack_tile(0,{cb});
    tile_regs_release();cb_push_back({cb},1);
'''


def specialize(program,plan,*,bf16_phase,backward):
    reader=program['kernels'][0]
    if not bf16_phase:
        # Parent all-FP32 uses additive -infinity. This observed typed contract
        # instead adds the exact BF16-min word widened to FP32 and POSITIVE zero.
        reader['cpp_source']=once(reader['cpp_source'],'?0u:0xff800000u;','?0u:0xff7f0000u;')
    compute=program['kernels'][1];body=compute['cpp_source']
    bits=scalar_bits(plan,bf16_phase=bf16_phase)
    marker='    cb_wait_front(3,1);cb_wait_front(5,1);'
    body=once(body,marker,scalar_fifo(3,bits,bf16_phase=bf16_phase)+marker)
    if backward:
        if bf16_phase:
            # FP32 softmax VJP -> BF16 dS -> separate BF16 scalar multiply.
            start=body.index('void score_gradient() {')
            end=body.index('template <uint32_t source,uint32_t output>',start)
            fragment=body[start:end]
            marker='    cb_wait_front(20,1);'
            prefix,tail=fragment.split(marker,1)
            # One explicit BF16 publication for the following matmul. Never
            # rotate the dS matmul input FIFO in-place after its first pack.
            # CB21 is otherwise the later dK terminal and is empty here.
            tail=tail.replace('27','21')
            fragment=prefix+marker+tail
            transfer=f'''    cb_wait_front(21,1);compute_kernel_hw_startup(21,27);
    copy_tile_to_dst_init_short(21);tile_regs_acquire();copy_tile(21,0,0);
    binop_with_scalar_tile_init();{{volatile int32_t scalar={bits}u;mul_unary_tile(0,scalar);}}
    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);cb_pop_front(21,1);
'''
            last=fragment.rfind('}')
            fragment=fragment[:last]+transfer+fragment[last:]
            body=body[:start]+fragment+body[end:]
        else:
            start=body.index('void score_gradient() {')
            end=body.index('template <uint32_t source,uint32_t output>',start)
            # Reuse the existing explicit full-FP32 VJP PACK then scalar PACK
            # grammar. CB20 is retired before dQ/dK; no extra attention bank.
            from tt_finetune.kernels import tt_lang_two_axis_frozen_score as dependency
            fragment=(Path(dependency.__file__).parent/'cpp/two_axis_frozen_score_gradient.cpp').read_text()
            fragment=fragment.replace('@ALPHA_BITS@',str(bits))
            body=body[:start]+fragment+'\n'+body[end:]
    if backward:
        # UNPACK must not consume the first dQ source before PACK publishes
        # dScore. dKdV already waits for CB27 explicitly. The extra literal
        # scalar stage exposes the previously hidden first-channel race.
        marker=f'#elif {plan.phase_index} == 1\n                score_gradient();cb_wait_front(22,capacity);'
        body=once(body,marker,marker.replace('score_gradient();','score_gradient();cb_wait_front(27,1);'))
    compute['cpp_source']='#include "api/compute/eltwise_unary/binop_with_scalar.h"\n'+body
    return program


def identity(plan,parent):
    value=dict(contract=CONTRACT,alpha=plan.alpha,program=plan.program(),parent=parent,
        prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class TypedBF16Forward(bf16.BF16ScoreForwardPlan):
    alpha:float=1.

    def __post_init__(self):
        super().__post_init__();admit(self)

    def program(self):return specialize(super().program(),self,bf16_phase=True,backward=False)
    def identity(self):return identity(self,bf16._identity(self))


@dataclass(frozen=True)
class TypedBF16Backward(bf16.BF16ScoreBackwardPlan):
    alpha:float=1.

    def __post_init__(self):
        super().__post_init__();admit(self)

    def program(self):return specialize(super().program(),self,bf16_phase=True,backward=True)
    def identity(self):return identity(self,bf16._identity(self))


@dataclass(frozen=True)
class TypedFP32Forward(fp32.FP32ProbabilityForwardPlan):
    alpha:float=1.

    def __post_init__(self):
        NativeLoopForwardPlan.__post_init__(self);admit(self)
        if self.mask_operation!='additive':raise ValueError('typed FP32 requires the actual additive operation')

    def program(self):return specialize(super().program(),self,bf16_phase=False,backward=False)
    def identity(self):return identity(self,fp32._identity(self))


@dataclass(frozen=True)
class TypedFP32Backward(fp32.FP32ProbabilityBackwardPlan):
    alpha:float=1.

    def __post_init__(self):
        NativeLoopBackwardPlan.__post_init__(self);admit(self)
        if self.mask_operation!='additive':raise ValueError('typed FP32 requires the actual additive operation')

    def program(self):return specialize(super().program(),self,bf16_phase=False,backward=True)
    def identity(self):return identity(self,fp32._identity(self))


def build(plan):
    if isinstance(plan,(TypedBF16Forward,TypedBF16Backward)):return bf16._build(plan)
    if isinstance(plan,(TypedFP32Forward,TypedFP32Backward)):return fp32._build(plan)
    raise ValueError('typed candidate requires its explicit phase plan')
