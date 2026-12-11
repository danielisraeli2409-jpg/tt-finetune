"""Real no-probability-dropout BF16 scalar/Boolean/softmax two-axis programs.

No RNG site, metadata input or stochastic transport is fabricated. Reuse the
qualified typed BF16 epilogues, preserving their separate PACK/RNE boundaries.
No change to the existing stochastic or flattened-MQA programs/references.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path

import torch

from .tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan
from .tt_lang_two_axis_canonical_bf16_softmax import (
    CanonicalBF16SoftmaxAttentionPlan,_scalar_helpers,_score_epilogue,_probability_function,_score_gradient)
from .tt_lang_two_axis_canonical_dropout import _once,_select_literal_branches
from .tt_lang_bf16_scalar_boundary import scalar_boundary_bits

ttl=None

def _plain_scalar_helpers(operations):
    # The stochastic parent supplied IEEE helpers as part of its coefficient
    # transport. The genuine no-site parent has no such transport: embed ONLY
    # the existing arithmetic definitions, with no RNG/metadata machinery.
    source=Path(__file__).with_name('cpp').joinpath('fp32_scalar_scale_reader.cpp').read_text()
    start='namespace {\n';end='FORCE_INLINE uint32_t canonical_ttnn_multiply'
    if source.count(start)!=1 or source.count(end)!=1:
        raise ValueError('qualified IEEE scalar helper boundary changed')
    ieee=source.split(start,1)[1].split(end,1)[0]
    return '\nnamespace {\n'+ieee+'} // namespace\n'+_scalar_helpers(operations)

@dataclass(frozen=True)
class PlainBF16SoftmaxAttentionPlan:
    parent:object
    score_operations:tuple

    def __post_init__(self):
        if (type(self.parent) not in (CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan)
                or self.geometry.mask_fill!=torch.finfo(torch.bfloat16).min
                or not isinstance(self.score_operations,tuple)):
            raise ValueError('plain BF16 softmax requires its actual typed causal/Boolean parent')
        from ..runtime.dense_score_pipeline import DenseScoreScalarPhase
        for op,scalar,dtype in self.score_operations:
            DenseScoreScalarPhase(op,scalar,dtype)
            if dtype!=torch.bfloat16:raise ValueError('BF16 phases cannot be silently promoted')
        if self.score_operations:scalar_boundary_bits(tuple((op,s) for op,s,_ in self.score_operations))

    @property
    def phase(self):return getattr(self.parent,'phase','forward')
    @property
    def geometry(self):return self.parent.geometry
    @property
    def vector_shape(self):return self.parent.vector_shape
    @property
    def statistics_shape(self):return self.parent.statistics_shape
    @property
    def arg_roles(self):return ('in',)*3+('out',)*3 if self.phase=='forward' else self.parent.arg_roles
    @property
    def cb_bytes(self):return sum(r['total_size'] for r in self.cbs())

    def cbs(self):
        rows=[dict(r) for r in self.parent.cbs()]
        if self.phase!='forward':
            bf16={12,20,25}|({26} if self.phase=='row_correction' else set())
            for row in rows:
                if row['buffer_index'] in bf16:
                    row.update(data_format='BFloat16',page_size=2048,total_size=row['block_count']*2048)
        return rows

    def program(self):
        value=self.parent.program();value['cb_configs']=self.cbs();reader,compute,writer=value['kernels']
        source=_once(reader['cpp_source'],'?0u:65407u;','?16256u:0u;')
        source=_once(source,'void kernel_main() {',_plain_scalar_helpers(self.score_operations)+'\nvoid kernel_main() {')
        gradient=',canonical_gradient(27),scalar_ready(18)' if self.phase in ('dq','dkdv') else ''
        source=_once(source,'    Noc noc(0);\n','    Noc noc(0);\n    CircularBuffer canonical_score(3)'+gradient+';\n')
        source=_once(source,'                mask.push_back(1);',
            '                canonical_bf16_scalar_tile(canonical_score,false);\n                mask.push_back(1);')
        body=compute['cpp_source']
        start=body.index('    // Actual whole-block contract:');end=body.index('template <PoolType kind',start)
        body=body[:start]+_score_epilogue()+body[end:]
        name='probability_tile' if self.phase=='forward' else 'backward_probability'
        start=body.index('void '+name+'() {');end=body.index('void value_tile(' if self.phase=='forward' else 'void probability_gradient()',start)
        body=body[:start]+_probability_function(self.phase)+body[end:]
        if self.phase=='row_correction':
            # Reuse the SAME independently measured SFPU product-RNE code,
            # not a new rounding implementation or a fabricated RNG input.
            from .tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan
            typed=CanonicalBF16SoftmaxAttentionPlan(CanonicalDropoutAttentionPlan(self.parent),self.score_operations).program()['kernels'][1]['cpp_source']
            start=body.index('void row_product() {');end=body.index('void score_gradient() {',start)
            a=typed.index('void row_product() {');b=typed.index('void score_gradient() {',a)
            body=body[:start]+typed[a:b]+body[end:]
            assert writer['cpp_source'].count('4096')==2
            writer['cpp_source']=writer['cpp_source'].replace('4096','2048')
        elif self.phase in ('dq','dkdv'):
            source=_once(source,'    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<18,ckernel::PoolType::SUM,ckernel::ReduceDim::REDUCE_ROW>();\n','')
            body=_once(body,'    cb_wait_front(18,1);\n','');body=_once(body,'    cb_pop_front(18,1);\n','')
            # Q/K/DY/statistics have already been published. Retained mask23
            # is the final input epoch; hold gradient27 until scalar ACK18.
            marker='                retained_mask.push_back(1);\n#endif'
            source=_once(source,marker,marker+'''
                canonical_bf16_scalar_tile(canonical_gradient,true);
                scalar_ready.reserve_back(1);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scalar_ready.get_write_ptr())=0u;
                scalar_ready.push_back(1);''')
            lines=source.splitlines(keepends=True);changed=0
            for i,line in enumerate(lines):
                if 'const auto corrections=' in line or 'noc.async_read(corrections,' in line:
                    assert line.count('4096')==1;lines[i]=line.replace('4096','2048');changed+=1
            assert changed==2;source=''.join(lines)
            start=body.index('void score_gradient() {');end=body.index('template <uint32_t source,uint32_t output>',start)
            body=body[:start]+_score_gradient()+body[end:]
            # Resolve the already-literal phase before requiring ONE actual
            # gradient handoff; the parent still contains dead DQ/DKV arms.
            body=_select_literal_branches(body)
            body=_once(body,'                score_gradient();','                score_gradient();cb_wait_front(18,1);cb_pop_front(18,1);')
        reader['cpp_source']=_select_literal_branches(source)
        compute['cpp_source']=_select_literal_branches(body)
        writer['cpp_source']=_select_literal_branches(writer['cpp_source'])
        if self.phase!='forward':
            for i in (12,20,25):compute['kernel_config']['unpack_to_dest_modes'][i]='Default'
            if self.phase=='row_correction':compute['kernel_config']['unpack_to_dest_modes'][26]='Default'
        return value

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='plain_BF16_scalar_Boolean_BF16_softmax_two_axis_v1',
            program=self.program(),parent=self.parent.identity(),
            typed_dependency_sha256=hashlib.sha256(Path(__file__).with_name('tt_lang_two_axis_canonical_bf16_softmax.py').read_bytes()).hexdigest(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_plain_bf16_softmax(plan):
    if type(plan) is not PlainBF16SoftmaxAttentionPlan:raise ValueError('plain BF16 operation needs its typed no-RNG plan')
    global ttl
    if ttl is None:import ttl as module;ttl=module
    from tt_torch.tt_lang import tt_lang_operation
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    # Literal signatures/arity; there is NO metadata tensor or unused binding.
    if plan.phase=='forward':
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,out,maximum,inverse):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            a=ttl.make_dataflow_buffer_like(out,shape=(1,1));b=ttl.make_dataflow_buffer_like(maximum,shape=(1,1));c=ttl.make_dataflow_buffer_like(inverse,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with a.reserve() as dst:dst.store(item)
                    with b.reserve() as dst:dst.store(ttl.math.typecast(item,torch.float32))
                    with c.reserve() as dst:dst.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with a.wait() as item:
                    tx=ttl.copy(item,out[0:1,0:1]);tx.wait()
                with b.wait() as item:
                    tx=ttl.copy(item,maximum[0:1,0:1]);tx.wait()
                with c.wait() as item:
                    tx=ttl.copy(item,inverse[0:1,0:1]);tx.wait()
        def entry(q,k,v,out,maximum,inverse):return invoke(q,k,v,out,maximum,inverse)
    elif plan.phase=='row_correction':
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,dy,maximum,inverse,correction):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1));a=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with a.reserve() as dst:dst.store(item)
            @ttl.datamovement()
            def write():
                with a.wait() as item:
                    tx=ttl.copy(item,correction[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,maximum,inverse,correction):return invoke(q,k,v,dy,maximum,inverse,correction)
    elif plan.phase=='dq':
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,dy,maximum,inverse,correction,dq):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1));a=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with a.reserve() as dst:dst.store(item)
            @ttl.datamovement()
            def write():
                with a.wait() as item:
                    tx=ttl.copy(item,dq[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,maximum,inverse,correction,dq):return invoke(q,k,v,dy,maximum,inverse,correction,dq)
    else:
        @ttl.operation(grid=(1,1))
        def probe(q,k,v,dy,maximum,inverse,correction,dk,dv):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1));a=ttl.make_dataflow_buffer_like(dk,shape=(1,1));b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with a.reserve() as dst:dst.store(item)
                    with b.reserve() as dst:dst.store(item)
            @ttl.datamovement()
            def write():
                with a.wait() as item:
                    tx=ttl.copy(item,dk[0:1,0:1]);tx.wait()
                with b.wait() as item:
                    tx=ttl.copy(item,dv[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,maximum,inverse,correction,dk,dv):return invoke(q,k,v,dy,maximum,inverse,correction,dk,dv)
    program,identity=plan.program(),plan.identity()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe);compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.plain_bf16_softmax_two_axis.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    @wraps(operation)
    def checked(*args):
        types=[torch.bfloat16]*3+[torch.bfloat16,torch.float32,torch.float32] if plan.phase=='forward' else [torch.bfloat16]*4+[torch.float32]*2+[torch.bfloat16]*(len(plan.arg_roles)-6)
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2 if plan.phase=='forward' else [plan.vector_shape]*4+[plan.statistics_shape]*2+[plan.statistics_shape]+[plan.vector_shape]*(len(plan.arg_roles)-7)
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(t.requires_grad or t.device!=args[0].device
                or t.dtype!=dtype or tuple(t.shape)!=shape for t,dtype,shape in zip(args,types,shapes,strict=True))):
            raise ValueError('plain BF16 operation changed exact typed no-metadata ABI')
        return operation(*args)
    return checked
