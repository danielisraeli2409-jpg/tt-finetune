"""Original ordinal score grammar with sequence-linear dynamic mask ports.

Causal WHERE and additive key-padding/segments are distinct source predicates.
CB5 encodes them as exact FP32 0/1/2; CB23 retains causal-only WHERE VJP.
No arithmetic, RNG, matmul/reduction, tensor padding, or parent default changes.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch

from .tt_lang_compact_attention_mask import extend_compact_reader, _once
from .tt_lang_two_axis_ordinal_mqa import OrdinalMQAForwardPlan, OrdinalMQABackwardPlan
from .tt_lang_two_axis_flattened_mqa import _score_epilogue
from .tt_lang_ordinal_attention_schedule import schedule_compact_mqa

ttl=None

CONTRACT='ORIGINAL_ORDINAL_CAUSAL_WHERE_THEN_COMPACT_ADDITIVE_MASK_V1'


@dataclass(frozen=True)
class CompactOrdinalAttentionMaskPlan:
    parent: object
    batch_size: int
    heads: int

    def __post_init__(self):
        if (type(self.parent)not in(OrdinalMQAForwardPlan,OrdinalMQABackwardPlan)
                or type(self.batch_size)is not int or self.batch_size<1
                or type(self.heads)is not int or self.heads<1
                or self.geometry.tokens>=2**24
                or (self.geometry.batch_size,self.geometry.heads)not in
                    ((self.batch_size,self.heads),(self.batch_size*self.heads,1))):
            raise ValueError('Compact ordinal mask requires its actual original B/H typed numerical parent')

    @property
    def geometry(self):return self.parent.geometry
    @property
    def forward(self):return type(self.parent)is OrdinalMQAForwardPlan
    @property
    def phase(self):return 'forward'if self.forward else self.parent.phase
    @property
    def context_shape(self):return self.batch_size*self.geometry.tokens,32
    @property
    def arg_roles(self):
        source=('in',)*4+('out',)*3 if self.forward else self.parent.arg_roles
        return ('in',)*(source.count('in')+1)+('out',)*source.count('out')
    @property
    def example_expression(self):
        # Flattened MQA dKdV group is B, with heads in its INNER reduction;
        # MHA group is B*H in all phases. Never flatten a reduction axis.
        mqa=self.geometry.heads==self.heads
        return 'group'if mqa and self.phase=='dkdv'else f'group/{self.heads}u'

    def program(self):
        value=extend_compact_reader(self.parent.program(),index=self.arg_roles.count('in')-1,
            example=self.example_expression,combine_predicate=False)
        reader,compute=value['kernels'][:2]
        allowed=('compact_key_live[col%32]!=0u && '
            'compact_query_segment[row%32]==compact_key_segment[col%32]')
        if self.forward:
            reader['cpp_source']=_once(reader['cpp_source'],
                'bits[i]=permitted?0x3f800000u:0u;',
                f'bits[i]=permitted?(({allowed})?0x40000000u:0x3f800000u):0u;')
        else:
            # Preserve `second[i]=bits`: retained CB23 is ONLY causal WHERE.
            reader['cpp_source']=_once(reader['cpp_source'],'first[i]=bits;',
                f'first[i]=bits?(({allowed})?0x40000000u:0x3f800000u):0u;')
        original=_score_epilogue(self.parent.divisor)
        modified=_once(original,
            '    fill_tile_init();fill_tile_bitcast(2,0xff7fffffu);',
            '    fill_tile_init();fill_tile(2,0.f);\n'
            '    gt_binary_tile_init();gt_binary_tile(1,2,1);\n'
            '    fill_tile_init();fill_tile_bitcast(2,0xff7fffffu);')
        modified=_once(modified,
            '    fill_tile_init();fill_tile(2,0.f);fill_tile_bitcast(3,0xff7f0000u);',
            '    fill_tile_init();fill_tile(3,2.f);\n'
            '    eq_binary_tile_init();eq_binary_tile(1,3,1);\n'
            '    fill_tile_init();fill_tile(2,0.f);fill_tile_bitcast(3,0xff7f0000u);')
        compute['cpp_source']=_once(compute['cpp_source'],original,modified)
        return schedule_compact_mqa(value, self.geometry)

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract=CONTRACT,
            parent=self.parent.identity(),batch_size=self.batch_size,heads=self.heads,
            program=self.program(),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            sort_keys=True).encode()).hexdigest()

    def provenance(self):
        return dict(contract=CONTRACT,context_shape=list(self.context_shape),
            context_bytes=self.context_shape[0]*32*4,additional_CB_bytes=0,
            reader_metadata_array_bytes=384,score_probability_scratch_shape=[32,32],
            mask_scratch_shape=[32,32],where_predicate='original_causal',
            additive_predicate='original_causal_AND_key_live_AND_same_segment',
            query_live_not_source_mask_predicate=True,
            where_VJP_uses_original_causal_only=True,
            actual_physical_peak='UNKNOWN',numerical_qualification=False,
            physical_qualification=False)


@lru_cache(maxsize=32)
def build_compact_ordinal_attention_mask(plan):
    if type(plan)is not CompactOrdinalAttentionMaskPlan:
        raise ValueError('Compact ordinal attention needs its explicit typed plan')
    from . import tt_lang_two_axis_ordinal_mqa as ordinal
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    program = plan.program()
    core_grid = native_attention_core_grid(program)
    global ttl
    ordinal._initialize_compiler()
    ttl=ordinal.ttl
    source=plan.parent
    # Literal signatures: all five/nine inputs precede every destination.
    if plan.forward:
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,state,compact,out,mx,iv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            a=ttl.make_dataflow_buffer_like(out,shape=(1,1))
            b=ttl.make_dataflow_buffer_like(mx,shape=(1,1))
            c=ttl.make_dataflow_buffer_like(iv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve()as x:ttl.copy(q[0:1,0:1],x).wait()
            @ttl.compute()
            def compute():
                with src.wait()as x:
                    with a.reserve()as y:y.store(x)
                    with b.reserve()as y:y.store(x)
                    with c.reserve()as y:y.store(x)
            @ttl.datamovement()
            def write():
                with a.wait()as x:ttl.copy(x,out[0:1,0:1]).wait()
                with b.wait()as x:ttl.copy(x,mx[0:1,0:1]).wait()
                with c.wait()as x:ttl.copy(x,iv[0:1,0:1]).wait()
        def entry(q,k,v,state,compact,out,mx,iv):return invoke(q,k,v,state,compact,out,mx,iv)
        shapes=[source.vector_shape,source.kv_shape,source.kv_shape,source.seed_shape,
            plan.context_shape,source.vector_shape,source.statistics_shape,source.statistics_shape]
        types=[torch.float32]*3+[torch.int32]+[torch.float32]*4
    elif plan.phase=='row_correction':
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,mx,iv,state,compact,c):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));out=ttl.make_dataflow_buffer_like(c,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve()as x:ttl.copy(q[0:1,0:1],x).wait()
            @ttl.compute()
            def compute():
                with src.wait()as x:
                    with out.reserve()as y:y.store(x)
            @ttl.datamovement()
            def write():
                with out.wait()as x:ttl.copy(x,c[0:1,0:1]).wait()
        def entry(q,k,v,dy,mx,iv,state,compact,c):return invoke(q,k,v,dy,mx,iv,state,compact,c)
        shapes=[source.vector_shape,source.kv_shape,source.kv_shape,source.vector_shape,
            source.statistics_shape,source.statistics_shape,source.seed_shape,plan.context_shape,source.statistics_shape]
        types=[torch.float32]*6+[torch.int32]+[torch.float32]*2
    elif plan.phase=='dq':
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,mx,iv,state,c,compact,dq):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));out=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve()as x:ttl.copy(q[0:1,0:1],x).wait()
            @ttl.compute()
            def compute():
                with src.wait()as x:
                    with out.reserve()as y:y.store(x)
            @ttl.datamovement()
            def write():
                with out.wait()as x:ttl.copy(x,dq[0:1,0:1]).wait()
        def entry(q,k,v,dy,mx,iv,state,c,compact,dq):return invoke(q,k,v,dy,mx,iv,state,c,compact,dq)
        shapes=[source.vector_shape,source.kv_shape,source.kv_shape,source.vector_shape,
            source.statistics_shape,source.statistics_shape,source.seed_shape,source.statistics_shape,
            plan.context_shape,source.vector_shape]
        types=[torch.float32]*6+[torch.int32]+[torch.float32]*3
    else:
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,mx,iv,state,c,compact,dk,dv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            a=ttl.make_dataflow_buffer_like(dk,shape=(1,1));b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve()as x:ttl.copy(q[0:1,0:1],x).wait()
            @ttl.compute()
            def compute():
                with src.wait()as x:
                    with a.reserve()as y:y.store(x)
                    with b.reserve()as y:y.store(x)
            @ttl.datamovement()
            def write():
                with a.wait()as x:ttl.copy(x,dk[0:1,0:1]).wait()
                with b.wait()as x:ttl.copy(x,dv[0:1,0:1]).wait()
        def entry(q,k,v,dy,mx,iv,state,c,compact,dk,dv):return invoke(q,k,v,dy,mx,iv,state,c,compact,dk,dv)
        shapes=[source.vector_shape,source.kv_shape,source.kv_shape,source.vector_shape,
            source.statistics_shape,source.statistics_shape,source.seed_shape,source.statistics_shape,
            plan.context_shape,source.kv_shape,source.kv_shape]
        types=[torch.float32]*6+[torch.int32]+[torch.float32]*4
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    return ordinal._register(plan,probe,entry,shapes,types,plan.arg_roles,invoke)
