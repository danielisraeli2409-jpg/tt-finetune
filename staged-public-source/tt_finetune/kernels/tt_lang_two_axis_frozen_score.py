"""Opt-in complete two-axis frozen-key-bias compiled-attention candidate.

The observed compiled contract is FP32 QK/alpha/bias -> BF16 score/mask ->
FP32 softmax -> BF16 P/PV. Backward retains BF16 dP and the full FP32 VJP
before FP32 alpha and FP32 dQ/dK. The apparent BF16-to-FP32 round trip in
the literal compiled frontend is eliminated by that compiler; do not insert
an extra rounding boundary. Component evidence is not model/physical proof.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
import math
from pathlib import Path
from tt_finetune._runtime_bootstrap import bundled_site_packages
import re
import struct

import torch
from tt_finetune.kernels import tt_lang_two_axis_native_forward as native_forward
from tt_finetune.kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from tt_finetune.kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan

ROOT=Path(__file__).resolve().parent
CONTRACT='two_axis_compiled_F32_QK_frozen_key_bias_BF16_score_F32_VJP_alpha_candidate_v1'
ttl=None
tt_lang_operation=None


def once(body,old,new):
    if body.count(old)!=1:raise ValueError('frozen-score sealed source boundary changed: '+old[:80])
    return body.replace(old,new,1)


def admit(plan):
    g=plan.geometry
    if not g.causal or g.window is not None or g.mask_fill!=torch.finfo(torch.bfloat16).min:
        raise ValueError('prototype requires observed finite-BF16 additive causal mask, not Boolean overwrite')
    if isinstance(plan.alpha,bool) or not isinstance(plan.alpha,(int,float)) or not math.isfinite(plan.alpha) or plan.alpha<=0:
        raise ValueError('prototype needs the actual finite positive score alpha')
    try:rounded=struct.unpack('<f',struct.pack('<f',plan.alpha))[0]
    except OverflowError as error:raise ValueError('score alpha exceeds FP32') from error
    if not math.isfinite(rounded) or rounded<=0:raise ValueError('score alpha is not finite positive FP32')


def bias_shape(plan):
    g=plan.geometry
    # One scalar per key, replicated across32 columns for physical transport.
    # Reader makes one bounded32-word copy before bitwise tile broadcast.
    return g.batch_size*g.heads*g.tokens,32


def pack_observed_bias(bias,plan):
    g=plan.geometry
    if (bias.dtype!=torch.float32 or tuple(bias.shape)!=(g.batch_size,g.heads,1,g.tokens)
            or bias.requires_grad):
        raise ValueError('frozen bias must be the actual observed FP32 B/H/1/S tensor, not guessed slopes')
    return bias.reshape(-1,1).expand(-1,32).contiguous()


def shift_reader(body,*,forward):
    # Shift actual artifact tensor IDs independently of reader argument slots.
    # The accessor CTA base remains the physical CB count, NEVER tensor arity.
    selected=3 if forward else 4
    arg_slot=3 if forward else 4
    def accessor(match):
        tensor,base,slot=map(int,match.groups())
        return f'get_tensor_accessor_args_cta_offset<{tensor+(tensor>=selected)},{base}>(),{slot+(slot>=arg_slot)}>()'
    body=re.sub(r'get_tensor_accessor_args_cta_offset<(\d+),(\d+)>\(\),(\d+)>\(\)',accessor,body)
    body=re.sub(r'get_common_arg_val<uint32_t>\((\d+)\)',
        lambda m:f'get_common_arg_val<uint32_t>({int(m[1])+(int(m[1])>=arg_slot)})',body)
    cb_count=21 if forward else 32
    declaration=(f'    const auto frozen_bias=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<{selected},{cb_count}>(),{arg_slot}>(),'
        f'get_common_arg_val<uint32_t>({arg_slot}),4096);\n')
    body=once(body,'    Noc noc(0);\n','    Noc noc(0);\n'+declaration)
    marker='                mask.reserve_back(1);'
    # CB5 keeps ONE producer (reader) and ONE consumer (compute). Publish
    # bias then mask sequentially; do not add a second CB producer or assume
    # independently rebased reader/compute FIFO pointers are interchangeable.
    publication=(
        '                mask.reserve_back(1);\n'
        '                noc.async_read(frozen_bias,CoreLocalMem<uint32_t>(mask.get_write_ptr()),4096,\n'
        '                    {.page_id=group*st+ki},{});\n'
        '                noc.async_read_barrier();\n'
        '                {\n'
        '                    volatile tt_l1_ptr uint32_t* data=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask.get_write_ptr());\n'
        '                    uint32_t keys[32];\n'
        '                    for(uint32_t j=0;j<32;++j)keys[j]=data[(j/16)*512+(j%16)*16];\n'
        '                    for(uint32_t i=0;i<1024;++i){\n'
        '                        const uint32_t col=((i/256)%2)*16+i%16;data[i]=keys[col];\n'
        '                    }\n'
        '                }\n'
        '                mask.push_back(1);\n'+marker)
    body=once(body,marker,publication)
    if forward:body=once(body,'bits[i]=permitted?0x3f800000u:0u;','bits[i]=permitted?0u:0xff7f0000u;')
    else:body=once(body,'))?0x3f800000u:0u;', '))?0u:0xff7f0000u;')
    return body


def shift_writer(body,*,forward):
    selected=3 if forward else 4
    # Output common-argument slots are unchanged (0/1). Only GLOBAL tensor
    # descriptor IDs shift when the new read-only bias operand is inserted.
    return re.sub(r'get_tensor_accessor_args_cta_offset<(\d+),(\d+)>',
        lambda m:f'get_tensor_accessor_args_cta_offset<{int(m[1])+(int(m[1])>=selected)},{m[2]}>',body)


def specialize_compute(body,alpha,*,backward):
    start=body.index('    // SFPU bit selection preserves')
    end=body.index('template <PoolType kind',start)
    alpha_bits=struct.unpack('<I',struct.pack('<f',alpha))[0]
    fragment=(ROOT/'cpp/two_axis_frozen_score_epilogue.cpp').read_text().replace('@ALPHA_BITS@',str(alpha_bits))
    body=body[:start]+fragment+'\n'+body[end:]
    # The forward also needs the scalar and binary SFPU API. Backward's
    # later duplicate include is harmless and leaves upstream source intact.
    body=once(body,'#include <cstdint>','#include <cstdint>\n#include "api/compute/eltwise_binary_sfpu.h"\n#include "api/compute/eltwise_unary/binop_with_scalar.h"')
    if backward:
        start=body.index('void score_gradient() {')
        end=body.index('template <uint32_t source,uint32_t output>',start)
        gradient=(ROOT/'cpp/two_axis_frozen_score_gradient.cpp').read_text().replace('@ALPHA_BITS@',str(alpha_bits))
        body=body[:start]+gradient+'\n'+body[end:]
    return body


def identity(plan):
    parent=(NativeLoopBackwardPlan(plan.geometry,plan.phase).identity()
        if isinstance(plan,FrozenScoreBackwardPlan) else NativeLoopForwardPlan(plan.geometry).identity())
    sdk=bundled_site_packages()/'pjrt_plugin_tt/tt-metal'
    headers=['tt_metal/hw/inc/api/compute/'+p+'.h' for p in (
        'eltwise_binary_sfpu','eltwise_unary/binop_with_scalar','eltwise_unary/typecast')]
    payload=dict(contract=CONTRACT,geometry=vars(plan.geometry),alpha=plan.alpha,
        phase=getattr(plan,'phase',None),program=plan.program(),parent=parent,
        SDK_header_hashes={n:hashlib.sha256((sdk/n).read_bytes()).hexdigest() for n in headers},
        prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class FrozenScoreForwardPlan(NativeLoopForwardPlan):
    alpha:float

    def __post_init__(self):
        super().__post_init__();admit(self)

    @property
    def arg_roles(self):return ('in',)*4+('out',)*3

    def program(self):
        p=NativeLoopForwardPlan.program(self)
        p['num_tensors']=7
        p['kernels'][0]['cpp_source']=shift_reader(p['kernels'][0]['cpp_source'],forward=True)
        p['kernels'][0]['tensor_indices']=[0,1,2,3,5,6]
        p['kernels'][1]['cpp_source']=specialize_compute(p['kernels'][1]['cpp_source'],self.alpha,backward=False)
        p['kernels'][2]['tensor_indices']=[4]
        p['kernels'][2]['cpp_source']=shift_writer(p['kernels'][2]['cpp_source'],forward=True)
        return p

    def identity(self):return identity(self)


@dataclass(frozen=True)
class FrozenScoreBackwardPlan(NativeLoopBackwardPlan):
    alpha:float

    def __post_init__(self):
        super().__post_init__();admit(self)

    @property
    def arg_roles(self):return ('in',)*7+('out',) if self.phase_index==0 else ('in',)*8+('out',)*(2 if self.phase_index==2 else 1)

    def program(self):
        p=NativeLoopBackwardPlan.program(self)
        p['num_tensors']=len(self.arg_roles)
        p['kernels'][0]['cpp_source']=shift_reader(p['kernels'][0]['cpp_source'],forward=False)
        p['kernels'][0]['tensor_indices']=list(range(7 if self.phase_index==0 else 8))
        p['kernels'][1]['cpp_source']=specialize_compute(p['kernels'][1]['cpp_source'],self.alpha,backward=True)
        p['kernels'][2]['tensor_indices']=[7] if self.phase_index==0 else [8] if self.phase_index==1 else [8,9]
        p['kernels'][2]['cpp_source']=shift_writer(p['kernels'][2]['cpp_source'],forward=False)
        return p

    def identity(self):return identity(self)


@lru_cache(maxsize=32)
def build_frozen_score(plan):
    if not isinstance(plan,(FrozenScoreForwardPlan,FrozenScoreBackwardPlan)):
        raise ValueError('frozen-score operation requires its actual typed physical plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if isinstance(plan,FrozenScoreForwardPlan):
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,bias,out,mx,iv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(out,shape=(1,1))
            ma=ttl.make_dataflow_buffer_like(mx,shape=(1,1));ins=ttl.make_dataflow_buffer_like(iv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(ttl.math.typecast(x,torch.bfloat16))
                    with ma.reserve() as y:y.store(x)
                    with ins.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,out[0:1,0:1]);tx.wait()
                with ma.wait() as x:tx=ttl.copy(x,mx[0:1,0:1]);tx.wait()
                with ins.wait() as x:tx=ttl.copy(x,iv[0:1,0:1]);tx.wait()
        def entry(q,k,v,bias,out,mx,iv):return invoke(q,k,v,bias,out,mx,iv)
        shapes=[plan.vector_shape]*3+[bias_shape(plan),plan.vector_shape]+[plan.statistics_shape]*2
        types=[torch.float32,torch.float32,torch.bfloat16,torch.float32,torch.bfloat16,torch.float32,torch.float32]
    elif plan.phase=='row_correction':
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,dy,bias,mx,iv,c):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(c,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,c[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,bias,mx,iv,c):return invoke(q,k,v,dy,bias,mx,iv,c)
    elif plan.phase=='dq':
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,dy,bias,mx,iv,c,dq):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(ttl.math.typecast(x,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,dq[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,bias,mx,iv,c,dq):return invoke(q,k,v,dy,bias,mx,iv,c,dq)
    else:
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,dy,bias,mx,iv,c,dk,dv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));a=ttl.make_dataflow_buffer_like(dk,shape=(1,1));b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with a.reserve() as y:y.store(ttl.math.typecast(x,torch.bfloat16))
                    with b.reserve() as y:y.store(ttl.math.typecast(x,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with a.wait() as x:tx=ttl.copy(x,dk[0:1,0:1]);tx.wait()
                with b.wait() as x:tx=ttl.copy(x,dv[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,bias,mx,iv,c,dk,dv):return invoke(q,k,v,dy,bias,mx,iv,c,dk,dv)
    if isinstance(plan,FrozenScoreBackwardPlan):
        shapes=[plan.vector_shape]*4+[bias_shape(plan)]+[plan.statistics_shape]*3
        types=[torch.float32,torch.float32,torch.bfloat16,torch.bfloat16]+[torch.float32]*4
        if plan.phase_index:
            count=2 if plan.phase_index==2 else 1
            shapes += [plan.vector_shape]*count;types += [torch.bfloat16]*count
    signature,program=plan.identity(),plan.program()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.'+CONTRACT+'.'+signature,
        arg_roles=plan.arg_roles,version_tag=signature)(entry)
    operation.programs=[program];operation.source_geometry_identity=signature
    operation.physical_programs=operation.public_custom_calls=1;operation.artifact_format=4;operation.safe_default=False
    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or t.dtype!=dtype or tuple(t.shape)!=shape
                for t,dtype,shape in zip(args,types,shapes,strict=True))):
            raise ValueError('frozen-score operation changed its actual mixed-precision vector/bias ABI')
        return operation(*args)
    return checked
