"""Typed two-axis BF16-score/additive-mask candidate, NOT accepted/routed.

Reuse the native-loop transport, ordered MMA carries and softmax machinery.
Only explicitly observed precision/epilogue boundaries differ. Checked source
specialization fails closed if its sealed dependency changes; the old kernels
and their default descriptors are never edited. No model-name dispatch.

This profile is BF16 QK -> BF16 finite-min additive mask -> FP32 softmax ->
BF16 P/PV; BF16 dP -> FP32 softmax VJP -> BF16 dS/dQ/dK/dV. It does not cover
dropout, ALiBi, softcap, partial logical heads, GQA, or another mask contract.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path
from tt_finetune._runtime_bootstrap import bundled_site_packages

import torch

from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan, PHASES

ROOT = Path(__file__).resolve().parent
BF16_MASK_FILL = torch.finfo(torch.bfloat16).min
CONTRACT = 'two_axis_bf16_score_additive_fp32_softmax_bf16_adjoint_candidate_v1'
ttl = None
tt_lang_operation = None


def _once(body, old, new):
    if body.count(old) != 1:
        raise ValueError('sealed two-axis BF16 specialization boundary changed: '+old[:80])
    return body.replace(old, new, 1)


def _geometry(g):
    # A new typed numerical path, NOT a silent substitute for Boolean masks.
    if not g.causal or g.window is not None or g.mask_fill != BF16_MASK_FILL:
        raise ValueError('BF16-score candidate needs its actual additive finite-min causal mask')


def _cbs(rows, bf16):
    result = []
    for old in rows:
        value = dict(old)
        size = 2048 if value['buffer_index'] in bf16 else 4096
        value.update(data_format='BFloat16' if size == 2048 else 'Float32',
            page_size=size, total_size=value['block_count']*size)
        result.append(value)
    return result


def _reader(body):
    """Change Q/K transport and bounded additive mask, never stat addresses."""
    lines = []
    for line in body.splitlines(keepends=True):
        if any(marker in line for marker in ('const auto query=', 'const auto key=',
                'q.get_write_ptr()', 'k.get_write_ptr()', 'retained_key.get_write_ptr()',
                'async_write_zeros(q,', 'async_write_zeros(k,', 'async_write_zeros(retained_key,',
                'noc.async_read(query,', 'noc.async_read(key,')):
            line = line.replace('4096', '2048')
        if 'volatile tt_l1_ptr uint32_t*' in line:
            line = line.replace('volatile tt_l1_ptr uint32_t*', 'volatile tt_l1_ptr uint16_t*')
        lines.append(line)
    value = ''.join(lines)
    if 'bits[i]=permitted?' in value:
        value = _once(value, 'bits[i]=permitted?0x3f800000u:0u;',
            'bits[i]=permitted?0u:0xff7fu;')
    else:
        value = _once(value, '))?0x3f800000u:0u;', '))?0u:0xff7fu;')
    return value


def _score_helpers(body):
    if body.count('    // SFPU bit selection preserves')!=1 or body.count('template <PoolType kind')!=1:
        raise ValueError('sealed score helper boundaries changed')
    start = body.index('    // SFPU bit selection preserves')
    end = body.index('template <PoolType kind', start)
    return body[:start]+(ROOT/'cpp/two_axis_bf16_score_epilogue.cpp').read_text()+'\n'+body[end:]


def _identity(plan):
    # Full rendered physical program plus both dependency identities (SDK
    # headers included). No operation_id-only custom-call identity assumption.
    sdk=bundled_site_packages()/'pjrt_plugin_tt/tt-metal'
    binary_header=sdk/'tt_metal/hw/inc/api/compute/eltwise_binary.h'
    value = dict(contract=CONTRACT, geometry=vars(plan.geometry), program=plan.program(),
        BF16_mask_add_header_sha256=hashlib.sha256(binary_header.read_bytes()).hexdigest(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inherited_forward_identity=NativeLoopForwardPlan(plan.geometry).identity(),
        inherited_backward_identity=(NativeLoopBackwardPlan(plan.geometry,plan.phase).identity()
            if isinstance(plan, BF16ScoreBackwardPlan) else None))
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class BF16ScoreForwardPlan(NativeLoopForwardPlan):
    def __post_init__(self):
        super().__post_init__(); _geometry(self.geometry)

    def cbs(self):
        rows = NativeLoopForwardPlan.cbs(self)
        rows.append(dict(buffer_index=21,block_count=1,num_tiles=1))
        return _cbs(rows,{0,1,3,5,13,14,19,21})

    def program(self):
        value = NativeLoopForwardPlan.program(self)
        value['kernels'][0]['cpp_source'] = _reader(value['kernels'][0]['cpp_source'])
        compute = value['kernels'][1]
        compute['cpp_source'] = _score_helpers(compute['cpp_source'])
        for i in (3,5):compute['kernel_config']['unpack_to_dest_modes'][i]='Default'
        return value

    def identity(self):return _identity(self)


@dataclass(frozen=True)
class BF16ScoreBackwardPlan(NativeLoopBackwardPlan):
    def __post_init__(self):
        super().__post_init__(); _geometry(self.geometry)

    def cbs(self):
        rows = NativeLoopBackwardPlan.cbs(self)
        bf16 = {0,1,2,3,5,13,14,19,21,22,23,24,27,30,31}
        if self.phase == 'dkdv':bf16.add(26)
        return _cbs(rows,bf16)

    def program(self):
        value = NativeLoopBackwardPlan.program(self)
        value['kernels'][0]['cpp_source'] = _reader(value['kernels'][0]['cpp_source'])
        compute = value['kernels'][1];body = _score_helpers(compute['cpp_source'])
        start = body.index('void score_gradient() {')
        end = body.index('template <uint32_t source,uint32_t output>', start)
        body = body[:start]+(ROOT/'cpp/two_axis_bf16_score_gradient.cpp').read_text()+'\n'+body[end:]
        body = _once(body,f'19,{self.geometry.k_phase("dq")},true>',f'19,{self.geometry.k_phase("dq")},false>')
        body = _once(body,f'21,{self.geometry.k_phase("dk")},true>',f'21,{self.geometry.k_phase("dk")},false>')
        compute['cpp_source'] = body
        for i in (3,5,23):compute['kernel_config']['unpack_to_dest_modes'][i]='Default'
        return value

    def identity(self):return _identity(self)


@lru_cache(maxsize=32)
def _build(plan):
    if not isinstance(plan,(BF16ScoreForwardPlan,BF16ScoreBackwardPlan)):
        raise ValueError('BF16-score native operation needs its typed plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    from .tt_lang_program_composition import compiled_ttl_program
    program = plan.program()
    core_grid = native_attention_core_grid(program)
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
    identity=plan.identity()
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


def build_bf16_score_forward(plan):
    if not isinstance(plan,BF16ScoreForwardPlan):raise ValueError('BF16-score forward needs its typed plan')
    return _build(plan)


def build_bf16_score_backward(plan):
    if not isinstance(plan,BF16ScoreBackwardPlan):raise ValueError('BF16-score backward needs its typed plan')
    return _build(plan)
