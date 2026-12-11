"""Typed all-FP32 two-axis probability/PV/adjoint candidate, not routed.

Q/K are already in their caller's actual scale/position contract. All P, dP,
dS, vector operands and raw outputs remain FP32 here. The caller still owns
any root-scale, BF16 terminal, GQA reduction or position derivative boundary.
Full-sequence and query-chunked gradient accumulation are NOT interchangeable.
Both attention tile dimensions are32, independent of S; only linear vectors
and compact statistics reach DRAM. Existing qualified kernels are unedited.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path
from tt_finetune._runtime_bootstrap import bundled_site_packages

import torch

from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan,PHASES

ROOT=Path(__file__).resolve().parent
CONTRACT='two_axis_full_FP32_probability_raw_adjoint_candidate_v1'
ttl=None
tt_lang_operation=None


def _once(body,old,new):
    if body.count(old)!=1:raise ValueError('sealed FP32 probability specialization boundary changed: '+old[:70])
    return body.replace(old,new,1)


def _check(plan):
    if plan.mask_operation not in ('additive','where'):
        raise ValueError('FP32 probability needs an explicit mask operation')
    if plan.mask_operation=='additive' and plan.geometry.mask_fill!=float('-inf'):
        raise ValueError('FP32 additive candidate represents only the actual zero/negative-infinity mask')


def _all_fp32(cbs):
    return [dict(c,data_format='Float32',page_size=4096,total_size=c['block_count']*4096) for c in cbs]


def _transport(body,mask_operation,*,reader):
    # In this profile EVERY tensor/CB page is FP32. All former2048 vector
    # and writer pages widen; compact-statistics4096 addresses are unchanged.
    body=body.replace('2048','4096')
    if reader and mask_operation=='additive':
        if 'bits[i]=permitted?' in body:
            body=_once(body,'bits[i]=permitted?0x3f800000u:0u;','bits[i]=permitted?0u:0xff800000u;')
        else:body=_once(body,'))?0x3f800000u:0u;', '))?0u:0xff800000u;')
    return body


def _fp32_probability(body,*,casts):
    init='    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();\n'
    cast='    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);\n'
    if body.count(init)!=casts or body.count(cast)!=casts:
        raise ValueError('sealed probability cast count changed')
    # The normalized FP32 pack/copy is preserved, only the BF16 conversion
    # is absent. CB13 is Float32 with FP32-preserving copy/transpose mode.
    return body.replace(init,'').replace(cast,'')


def _mask_score(body,operation):
    if operation=='where':return body
    marker='    // SFPU bit selection preserves'
    if body.count(marker)!=1 or body.count('template <PoolType kind')!=1:
        raise ValueError('sealed additive score helper boundaries changed')
    start=body.index(marker);end=body.index('template <PoolType kind',start)
    epilogue=(ROOT/'cpp/two_axis_fp32_additive_score.cpp').read_text()
    body=body[:start]+epilogue+'\n'+body[end:]
    return '#include "api/compute/eltwise_binary_sfpu.h"\n'+body


def _identity(plan):
    sdk=bundled_site_packages()/'pjrt_plugin_tt/tt-metal'
    headers=['tt_metal/hw/inc/api/compute/'+n+'.h' for n in ('eltwise_binary_sfpu','transpose')]
    value=dict(contract=CONTRACT,mask_operation=plan.mask_operation,geometry=vars(plan.geometry),program=plan.program(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_forward_dependency=NativeLoopForwardPlan(plan.geometry).identity(),
        original_backward_dependency=(NativeLoopBackwardPlan(plan.geometry,plan.phase).identity()
            if isinstance(plan,FP32ProbabilityBackwardPlan) else None),
        direct_sdk_sha256={n:hashlib.sha256((sdk/n).read_bytes()).hexdigest() for n in headers})
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class FP32ProbabilityForwardPlan(NativeLoopForwardPlan):
    mask_operation:str='additive'

    def __post_init__(self):
        super().__post_init__();_check(self)

    @property
    def arg_roles(self):return ('in',)*3+('out',)*3

    def cbs(self):return _all_fp32(NativeLoopForwardPlan.cbs(self))

    def program(self):
        p=NativeLoopForwardPlan.program(self)
        p['kernels'][0]['cpp_source']=_transport(p['kernels'][0]['cpp_source'],self.mask_operation,reader=True)
        p['kernels'][2]['cpp_source']=_transport(p['kernels'][2]['cpp_source'],self.mask_operation,reader=False)
        compute=p['kernels'][1]
        compute['cpp_source']=_fp32_probability(_mask_score(compute['cpp_source'],self.mask_operation),casts=1)
        # CB12's COPY preserves FP32 probability words, but CB13 is a
        # matmul source, not an unpack-to-DST SFPU input. The original MMA
        # source mode must remain Default even though its storage is FP32.
        compute['kernel_config']['unpack_to_dest_modes'][13]='Default'
        return p

    def identity(self):return _identity(self)


@dataclass(frozen=True)
class FP32ProbabilityBackwardPlan(NativeLoopBackwardPlan):
    mask_operation:str='additive'

    def __post_init__(self):
        super().__post_init__();_check(self)

    def cbs(self):return _all_fp32(NativeLoopBackwardPlan.cbs(self))

    def program(self):
        p=NativeLoopBackwardPlan.program(self)
        p['kernels'][0]['cpp_source']=_transport(p['kernels'][0]['cpp_source'],self.mask_operation,reader=True)
        reader=p['kernels'][0]['cpp_source']
        marker=f'''#if {self.phase_index} == 1
                retained_key.reserve_back(capacity);'''
        start=reader.index(marker);end=reader.index('#endif',start)
        # The QK MMA needs Q in a Default-unpack FIFO. dK's literal Q.T
        # transport needs the same FP32 words in an unpack-to-DST FIFO.
        # CB22 is mutually exclusive retained-K (dQ) / retained-Q (dKdV).
        alias=f'''#elif {self.phase_index} == 2
                retained_key.reserve_back(capacity);noc.async_write_zeros(retained_key,capacity*4096);
                noc.write_zeros_l1_barrier();
                for (uint32_t d=0;d<dt;++d)
                    noc.async_read(query,CoreLocalMem<uint32_t>(retained_key.get_write_ptr()+d*4096),4096,{{.page_id=qrow*dt+d}},{{}});
                noc.async_read_barrier();retained_key.push_back(capacity);
'''
        p['kernels'][0]['cpp_source']=reader[:end]+alias+reader[end:]
        p['kernels'][2]['cpp_source']=_transport(p['kernels'][2]['cpp_source'],self.mask_operation,reader=False)
        compute=p['kernels'][1];body=_mask_score(compute['cpp_source'],self.mask_operation)
        # Forward probability helper, backward probability helper, and the
        # old optional terminal cast's dead code. dQ/dK now pack raw FP32.
        body=_fp32_probability(body,casts=3)
        for out,role in ((19,'dq'),(21,'dk')):
            body=_once(body,f'{out},{self.geometry.k_phase(role)},true>',f'{out},{self.geometry.k_phase(role)},false>')
        body=_once(body,'transpose_one<0,30>(d)','transpose_one<22,30>(d)')
        body=_once(body,'                score_gradient();cb_wait_front(13,1);',
            '                score_gradient();cb_wait_front(22,capacity);cb_wait_front(13,1);')
        body=_once(body,'                cb_pop_front(31,1);cb_pop_front(27,1);cb_pop_front(25,1);',
            '                cb_pop_front(31,1);cb_pop_front(27,1);cb_pop_front(25,1);cb_pop_front(22,capacity);')
        if self.mask_operation=='additive':
            # Addition's score derivative is identity, not Boolean where.
            block='''    copy_tile_to_dst_init_short_with_dt(12,23);copy_tile(23,0,1);
    fill_tile_init();fill_tile(2,0.f);where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
'''
            body=_once(body,block,'')
        compute['cpp_source']=body
        # Copy/transpose and MMA source modes are DIFFERENT contracts even
        # for equal FP32 storage. Never globally mark every FP32 FIFO Fp32.
        # P13 and dK21 are transpose-only sources; dP24 feeds SFPU. The
        # transposed P31/Q30 are MMA sources and retain Default mode.
        for i in (13,21,24):compute['kernel_config']['unpack_to_dest_modes'][i]='Fp32'
        for i in (0,30,31):compute['kernel_config']['unpack_to_dest_modes'][i]='Default'
        compute['kernel_config']['unpack_to_dest_modes'][22]='Fp32' if self.phase=='dkdv' else 'Default'
        return p

    def identity(self):return _identity(self)


@lru_cache(maxsize=32)
def _build(plan):
    if not isinstance(plan,(FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan)):
        raise ValueError('all-FP32 two-axis operation needs its typed plan')
    from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
    program=plan.program()
    first,last=program['core_range']['start'],program['core_range']['end']
    if (first!=[0,0] or len(last)!=2 or any(type(v) is not int or v<0 for v in last)
            or any(v>=limit for v,limit in zip(last,BLACKHOLE_P150A_GRID,strict=True))):
        raise ValueError('FP32 probability needs its actual represented origin-based core range')
    core_grid=tuple(v+1 for v in last)
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    # Minimal compiler bootstrap, replaced by the physical native descriptor.
    # Literal arities are essential: variadic registration advertises zero.
    if isinstance(plan,FP32ProbabilityForwardPlan):
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,out,mx,iv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(out,shape=(1,1))
            ms=ttl.make_dataflow_buffer_like(mx,shape=(1,1));ins=ttl.make_dataflow_buffer_like(iv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(x)
                    with ms.reserve() as y:y.store(x)
                    with ins.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,out[0:1,0:1]);tx.wait()
                with ms.wait() as x:tx=ttl.copy(x,mx[0:1,0:1]);tx.wait()
                with ins.wait() as x:tx=ttl.copy(x,iv[0:1,0:1]);tx.wait()
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2
        def entry(q,k,v,out,mx,iv):return invoke(q,k,v,out,mx,iv)
    elif plan.phase=='row_correction':
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,mx,iv,c):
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
        def entry(q,k,v,dy,mx,iv,c):return invoke(q,k,v,dy,mx,iv,c)
    elif plan.phase=='dq':
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,mx,iv,c,dq):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,dq[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,mx,iv,c,dq):return invoke(q,k,v,dy,mx,iv,c,dq)
    else:
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,mx,iv,c,dk,dv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));a=ttl.make_dataflow_buffer_like(dk,shape=(1,1))
            b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with a.reserve() as y:y.store(x)
                    with b.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with a.wait() as x:tx=ttl.copy(x,dk[0:1,0:1]);tx.wait()
                with b.wait() as x:tx=ttl.copy(x,dv[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,mx,iv,c,dk,dv):return invoke(q,k,v,dy,mx,iv,c,dk,dv)
    if isinstance(plan,FP32ProbabilityBackwardPlan):
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*3+[plan.vector_shape]*(len(plan.arg_roles)-7)
    identity=plan.identity()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.'+CONTRACT+'.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.physical_programs=operation.public_custom_calls=1;operation.artifact_format=4
    operation.safe_default=False;operation._ttl_program=probe
    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or t.dtype!=torch.float32 or tuple(t.shape)!=s
                for t,s in zip(args,shapes,strict=True))):
            raise ValueError('all-FP32 two-axis operation changed its precision/geometry ABI')
        return operation(*args)
    return checked


def build_fp32_probability_forward(plan):
    if not isinstance(plan,FP32ProbabilityForwardPlan):raise ValueError('FP32 forward needs its typed plan')
    return _build(plan)


def build_fp32_probability_backward(plan):
    if not isinstance(plan,FP32ProbabilityBackwardPlan):raise ValueError('FP32 backward needs its typed plan')
    return _build(plan)
