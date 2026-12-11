"""Rectangular all-FP32 two-axis candidate for literal query-chunk adjoints.

The original contract reduces dK/dV inside each query chunk, then separately
scales/adds that FP32 partial. It is NOT a full-S reduction. Both attention
tiles stay32: a rectangular public vector ABI never implies Cq*S scratch.
This module is not publicly selected or numerically accepted.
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
from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan
from .interleaved_matmul_contract import interleaved_matmul_k_phase
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
from .tt_lang_two_axis_fp32_probability import (
    FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,PHASES,_once)

CONTRACT='two_axis_rectangular_FP32_post_QK_scale_literal_dS_transpose_Q_v1'
ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class QueryChunkGeometry(TwoAxisEagerPlan):
    query_tokens:int=128
    query_start:int=0
    score_scale:float=1.

    def __post_init__(self):
        super().__post_init__()
        if (type(self.query_tokens) is not int or self.query_tokens<=0 or self.query_tokens%32
                or type(self.query_start) is not int or self.query_start<0 or self.query_start%32
                or self.query_start+self.query_tokens>self.tokens
                or isinstance(self.score_scale,bool) or not isinstance(self.score_scale,(int,float))
                or not math.isfinite(self.score_scale) or self.score_scale<=0):
            raise ValueError('query chunk needs actual tiled query range and finite positive score scale')

    @property
    def query_shape(self):return self.batch_size,self.heads,self.query_tokens,self.dimension

    def k_phase(self,role):
        q,s,d=self.query_tokens,self.tokens,self.dimension
        # Literal dS.T@Q, not Q.T@dS followed by transpose. Source310's
        # complete-sequence split-root owner intentionally keeps the latter.
        shapes=dict(qk=(q,d,s),pv=(q,s,d),dp=(q,d,s),dq=(q,s,d),dk=(s,q,d),dv=(s,q,d))
        if role not in shapes:raise ValueError('unknown rectangular attention reduction role')
        m,k,n=shapes[role]
        return interleaved_matmul_k_phase(rows=m,reduction=k,columns=n)


def _require(g,mask):
    if not isinstance(g,QueryChunkGeometry) or mask!='where' or g.mask_fill!=float('-inf'):
        raise ValueError('query-chunk candidate requires explicit rectangular FP32 Boolean-mask semantics')


def _scaled_score(body,g):
    bits=struct.unpack('<I',struct.pack('<f',g.score_scale))[0]
    marker='    tile_regs_acquire();copy_tile(3,0,0);'
    scale=f'''\n    // Original packed FP32 QK, then scalar multiply, then Boolean mask.
    binop_with_scalar_tile_init();{{ volatile int32_t scalar={bits}u;mul_unary_tile(0,scalar); }}'''
    body=_once(body,marker,marker+scale)
    return '#include "api/compute/eltwise_unary/binop_with_scalar.h"\n'+body


def _identity(plan):
    scalar_header=bundled_site_packages()/'pjrt_plugin_tt/tt-metal/tt_metal/hw/inc/api/compute/eltwise_unary/binop_with_scalar.h'
    value=dict(contract=CONTRACT,geometry=vars(plan.geometry),program=plan.program(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scalar_sdk_header_sha256=hashlib.sha256(scalar_header.read_bytes()).hexdigest(),
        inherited_identity=(FP32ProbabilityBackwardPlan.identity(plan) if isinstance(plan,QueryChunkBackwardPlan)
            else FP32ProbabilityForwardPlan.identity(plan)))
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def query_chunk_head_grid(geometry):
    """Whole independent heads, not partial reductions, own worker cores.

    Use the smallest bounding rectangle in the existing qualified device
    grid. Extra rectangle cores are idle; more heads than cores stride by the
    physical rectangle size. No query/key reduction is split across cores.
    """
    if not isinstance(geometry,QueryChunkGeometry):
        raise ValueError('head scheduling requires actual query-chunk geometry')
    width,height=BLACKHOLE_P150A_GRID
    heads=min(geometry.batch_size*geometry.heads,width*height)
    _,_,x,y=min((x*y,-x,x,y) for x in range(1,width+1) for y in range(1,height+1) if x*y>=heads)
    return x,y


def _wrap_head_loop(body,header,replacement):
    """Wrap just a loop's schedule; its literal arithmetic body is untouched."""
    if body.count(header)!=1:
        raise ValueError('sealed query-chunk scheduling loop changed')
    start=body.index(header);opening=start+len(header)-1
    assert body[opening]=='{'
    depth=1;end=opening+1
    while depth:
        if body[end]=='{':depth+=1
        elif body[end]=='}':depth-=1
        end+=1
    return body[:start]+replacement+body[opening+1:end]+'\n    }'+body[end:]


def _head_parallel_program(program,geometry):
    """Shard complete head epochs without changing CBs or inner operations."""
    x,y=query_chunk_head_grid(geometry);workers=x*y
    if workers==1:return program
    bh=geometry.batch_size*geometry.heads
    q=geometry.query_tokens//32
    for kernel in program['kernels']:
        body=kernel['cpp_source']
        header=('api/compute/common.h' if kernel['thread_type']=='compute'
            else 'api/dataflow/dataflow_api.h')
        body='#include "'+header+'"\n'+body
        body=_once(body,'void kernel_main() {','void kernel_main() {\n'
            f'    const uint32_t attention_head_worker=get_absolute_logical_y()*{x}u+get_absolute_logical_x();')
        # Forward's flattened row jobs retain every original row/pack epoch.
        if 'group=job/qt,qi=job%qt' in body:
            old='for (uint32_t job=0;job<bh*qt;++job) {'
            new=f'for (uint32_t head_group=attention_head_worker;head_group<bh;head_group+={workers}u) {{\n'
            new+='        for (uint32_t job=head_group*qt;job<(head_group+1)*qt;++job) {'
            body=_wrap_head_loop(body,old,new)
        elif kernel['thread_type']=='compute' and f'job<{bh}u*{q}u' in body:
            old=f'for (uint32_t job=0;job<{bh}u*{q}u;++job) {{'
            new=f'for (uint32_t head_group=attention_head_worker;head_group<{bh}u;head_group+={workers}u) {{\n'
            new+=f'        for (uint32_t job=head_group*{q}u;job<(head_group+1)*{q}u;++job) {{'
            body=_wrap_head_loop(body,old,new)
        elif kernel['thread_type']=='noc' and 'for (uint32_t tile=0;' in body:
            # Writers keep the SAME global page IDs. Never let two head
            # owners write the same vector/statistic page or rounded partial.
            pattern=rf'for \(uint32_t tile=0;tile<{bh}u\*(\d+)u(?:\*(\d+)u)?;\+\+tile\) {{'
            matches=list(re.finditer(pattern,body))
            if not matches:raise ValueError('sealed query-chunk writer loop changed')
            for match in reversed(matches):
                per_head=int(match[1])*(int(match[2]) if match[2] else 1)
                new=f'for (uint32_t group=attention_head_worker;group<{bh}u;group+={workers}u) {{\n'
                new+=f'        for (uint32_t tile=group*{per_head}u;tile<(group+1)*{per_head}u;++tile) {{'
                # Different preprocessor branches can have the same loop
                # bound; operate on the selected suffix, not a global match.
                prefix=body[:match.start()]
                body=prefix+_wrap_head_loop(body[match.start():],match[0],new)
        else:
            bound='bh' if kernel['thread_type']=='noc' else f'{bh}u'
            body=_once(body,f'for (uint32_t group=0;group<{bound};++group) {{',
                f'for (uint32_t group=attention_head_worker;group<{bound};group+={workers}u) {{')
        kernel['cpp_source']=body
    program['core_range']=dict(start=[0,0],end=[x-1,y-1])
    return program


class _QueryABI:
    internal_program_tensors = ()

    @property
    def core_grid(self):return query_chunk_head_grid(self.geometry)

    @property
    def vector_shape(self):
        g=self.geometry
        return g.batch_size*g.heads*g.query_tokens,g.dimension

    @property
    def key_value_shape(self):
        g=self.geometry
        return g.batch_size*g.heads*g.tokens,g.dimension

    @property
    def statistics_shape(self):return self.vector_shape[0],32

    def identity(self):return _identity(self)


@dataclass(frozen=True)
class QueryChunkForwardPlan(_QueryABI,FP32ProbabilityForwardPlan):
    mask_operation:str='where'

    def __post_init__(self):
        super().__post_init__();_require(self.geometry,self.mask_operation)

    @property
    def normalization_reduction(self):
        from .tt_lang_attention_softmax_contract import FP32AttentionSoftmaxReduction
        return FP32AttentionSoftmaxReduction(self.geometry.tokens)

    def cbs(self):
        result=super().cbs()
        if self.normalization_reduction.large:
            result += [dict(buffer_index=i,data_format='Float32',page_size=4096,total_size=4096,
                num_tiles=1,block_count=1) for i in (21,22)]
        return result

    def _large_normalization(self,body):
        plan=self.normalization_reduction
        if not plan.large:return body
        helper=(Path(__file__).resolve().parent/'cpp/two_axis_large_softmax_pass.cpp').read_text()
        body=_once(body,'void kernel_main() {',helper+'\nvoid kernel_main() {')
        for kind,input_cb,scaler,even,odd,compute in (
                ('MAX',4,2,6,7,'score_tile();'),
                ('SUM',10,18,8,9,'score_tile();exponential_tile();')):
            old=f'''        for (uint32_t k=0;k<st;++k) {{
            {compute}
            if (k==0) reduce_tile<PoolType::{kind},{input_cb},{scaler},{even},{odd},true>();
            else if (k%2) reduce_tile<PoolType::{kind},{input_cb},{scaler},{odd},{even},false>();
            else reduce_tile<PoolType::{kind},{input_cb},{scaler},{even},{odd},false>();
        }}'''
            lines=[]
            for partial in (even,odd):
                lines.append(f'''                    if (pass==0) softmax_pass_combine<PoolType::{kind},{partial},22,21,true>();
                    else if (pass%2) softmax_pass_combine<PoolType::{kind},{partial},21,22,false>();
                    else softmax_pass_combine<PoolType::{kind},{partial},22,21,false>();''')
            new=f'''        for (uint32_t k=0;k<st;++k) {{
            {compute}
            if (k%{plan.pass_tiles}u==0) reduce_tile<PoolType::{kind},{input_cb},{scaler},{even},{odd},true>();
            else if (k%2) reduce_tile<PoolType::{kind},{input_cb},{scaler},{odd},{even},false>();
            else reduce_tile<PoolType::{kind},{input_cb},{scaler},{even},{odd},false>();
            if ((k+1)%{plan.pass_tiles}u==0 || k+1==st) {{
                const uint32_t pass=k/{plan.pass_tiles}u;
                if (k%2) {{
{lines[1]}
                }} else {{
{lines[0]}
                }}
            }}
        }}
        if constexpr (((st-1)/{plan.pass_tiles}u)%2) softmax_pass_publish<22,(st%2)?{even}:{odd}>();
        else softmax_pass_publish<21,(st%2)?{even}:{odd}>();'''
            body=_once(body,old,new)
        return body

    def program(self):
        p=super().program();g=self.geometry;q=g.query_tokens//32;s=g.tokens//32
        bh=g.batch_size*g.heads;d=g.dimension//32
        r,c,w=(k['cpp_source'] for k in p['kernels'])
        r=_once(r,'void kernel_main() {',f'void kernel_main() {{\n    constexpr uint32_t qt={q};')
        r=_once(r,'job<bh*st','job<bh*qt')
        r=_once(r,'group=job/st,qi=job%st','group=job/qt,qi=job%qt')
        r=_once(r,'row=qi*32+',f'row=(qi+{g.query_start//32}u)*32+')
        c=_once(c,f'job<{bh}u*st',f'job<{bh}u*{q}u')
        c=self._large_normalization(_scaled_score(c,g))
        w=_once(w,f'tile<{bh}u*{s}u*{d}u',f'tile<{bh}u*{q}u*{d}u')
        for k,body in zip(p['kernels'],(r,c,w),strict=True):k['cpp_source']=body
        return _head_parallel_program(p,g)


@dataclass(frozen=True)
class QueryChunkBackwardPlan(_QueryABI,FP32ProbabilityBackwardPlan):
    mask_operation:str='where'

    def __post_init__(self):
        super().__post_init__();_require(self.geometry,self.mask_operation)

    def program(self):
        p=super().program();g=self.geometry;q=g.query_tokens//32;s=g.tokens//32
        bh=g.batch_size*g.heads;d=g.dimension//32
        r,c,w=(k['cpp_source'] for k in p['kernels'])
        outer,inner=(s,q) if self.phase=='dkdv' else (q,s)
        r=_once(r,'outer<st',f'outer<{outer}u')
        r=_once(r,'inner<st',f'inner<{inner}u')
        r=_once(r,'qrow=group*st+qi,krow=group*st+ki',f'qrow=group*{q}u+qi,krow=group*st+ki')
        r=_once(r,'row=qi*32+',f'row=(qi+{g.query_start//32}u)*32+')
        # The literal dS.T@Q path needs no transpose-only Q alias. CB22 is
        # still reserved by the inherited fixed layout, never S-dependent.
        begin=r.index(f'#elif {self.phase_index} == 2')
        end=r.index('#endif',begin)
        r=r[:begin]+r[end:]
        c=_once(c,'outer<st',f'outer<{outer}u')
        c=_once(c,'inner<st',f'inner<{inner}u')
        c=c.replace('reduction_index+1==st',f'reduction_index+1=={inner}u')
        # The original safe adjoint explicitly forms P*(dP-rowdot), with
        # no second where on dS. Even masked P==0 may produce signed zero.
        # Preserve that literal contract instead of adding a Boolean VJP.
        mask_vjp='''    copy_tile_to_dst_init_short_with_dt(12,23);copy_tile(23,0,1);
    fill_tile_init();fill_tile(2,0.f);where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
'''
        c=_once(c,mask_vjp,'')
        start=c.index('                score_gradient();cb_wait_front(22,capacity);cb_wait_front(13,1);')
        stop=c.index('\n#endif',start)
        c=c[:start]+f'''                score_gradient();cb_wait_front(13,1);
                transpose_one<13,31>();cb_pop_front(13,1);
                cb_wait_front(31,1);cb_wait_front(27,1);
                transpose_one<27,30>();cb_wait_front(30,1);
                for (uint32_t d=0;d<dt;++d) {{
                    // Literal dS.T@Q retains the original operand order.
                    gradient_mma<30,0,16,17,19,{g.k_phase('dk')},false>(0,d,inner);
                    gradient_mma<31,2,28,29,26,{g.k_phase('dv')},false>(0,d,inner);
                }}
                cb_pop_front(30,1);cb_pop_front(31,1);cb_pop_front(27,1);cb_pop_front(25,1);'''+c[stop:]
        c=_scaled_score(c,g)
        # dS is MMA source in dQ, transpose source only in dK/dV. Storage
        # precision alone does not determine the correct FIFO unpack mode.
        if self.phase=='dkdv':p['kernels'][1]['kernel_config']['unpack_to_dest_modes'][27]='Fp32'
        w=_once(w,f'tile<{bh}u*{s}u;++tile',f'tile<{bh}u*{q}u;++tile')
        target_rows=s if self.phase=='dkdv' else q
        w=_once(w,f'tile<{bh}u*{s}u*{d}u',f'tile<{bh}u*{target_rows}u*{d}u')
        for k,body in zip(p['kernels'],(r,c,w),strict=True):k['cpp_source']=body
        return _head_parallel_program(p,g)


@lru_cache(maxsize=64)
def build_query_chunk(plan):
    if not isinstance(plan,(QueryChunkForwardPlan,QueryChunkBackwardPlan)):
        raise ValueError('rectangular attention operation requires its explicit typed plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    # Literal arities match the public descriptors; no variadic registration.
    if isinstance(plan,QueryChunkForwardPlan):
        @ttl.operation(grid=plan.core_grid)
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
        def entry(q,k,v,out,mx,iv):return invoke(q,k,v,out,mx,iv)
        shapes=[plan.vector_shape,plan.key_value_shape,plan.key_value_shape,plan.vector_shape]+[plan.statistics_shape]*2
    elif plan.phase=='row_correction':
        @ttl.operation(grid=plan.core_grid)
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
        @ttl.operation(grid=plan.core_grid)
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
        @ttl.operation(grid=plan.core_grid)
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
    if isinstance(plan,QueryChunkBackwardPlan):
        outputs=([plan.vector_shape] if plan.phase=='dq' else [plan.key_value_shape]*2 if plan.phase=='dkdv' else [])
        shapes=[plan.vector_shape,plan.key_value_shape,plan.key_value_shape,plan.vector_shape]+[plan.statistics_shape]*3+outputs
    identity,program=plan.identity(),plan.program()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program]
        compiled.internal_tensors=list(plan.internal_program_tensors)
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.'+CONTRACT+'.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity;operation._ttl_program=probe
    operation.physical_programs=operation.public_custom_calls=1;operation.artifact_format=4;operation.safe_default=False
    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or t.dtype!=torch.float32 or tuple(t.shape)!=shape
                for t,shape in zip(args,shapes,strict=True))):
            raise ValueError('rectangular two-axis operation changed its physical FP32 vector ABI')
        return operation(*args)
    return checked
