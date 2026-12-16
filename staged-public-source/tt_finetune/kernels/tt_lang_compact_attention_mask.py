"""Compact dynamic padding/segment input for existing two-axis programs.

Only the NoC reader's mask producer is extended. Score/softmax/adjoint arithmetic,
reduction phases, output scheduling and the existing mask FIFOs are unchanged.
This candidate is not selected by constructing a descriptor or passing HOST tests.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import torch

from .tt_lang_program_composition import _ACCESSOR
from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from .tt_lang_two_axis_canonical_backward import CanonicalFP32BackwardPlan
from .tt_lang_two_axis_bf16_score import BF16ScoreForwardPlan,BF16ScoreBackwardPlan
from .tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan
from .tt_lang_two_axis_canonical_flattened_mqa import CanonicalFlattenedMQAAttentionPlan
from .tt_lang_two_axis_canonical_bf16_softmax import CanonicalBF16SoftmaxAttentionPlan
from .tt_lang_two_axis_plain_bf16_softmax import PlainBF16SoftmaxAttentionPlan
from .tt_lang_two_axis_phased_forward import MixedLoopForwardPlan
from .tt_lang_two_axis_phased_backward import MixedLoopBackwardPlan

ttl=None


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Compact mask needs its exact existing reader boundary: '+old[:64])
    return source.replace(old, new, 1)


@dataclass(frozen=True)
class CompactAttentionMaskPlan:
    parent: object

    def __post_init__(self):
        if not isinstance(self.parent, (NativeLoopForwardPlan, NativeLoopBackwardPlan,CanonicalDropoutAttentionPlan,CanonicalFlattenedMQAAttentionPlan,CanonicalBF16SoftmaxAttentionPlan,PlainBF16SoftmaxAttentionPlan)):
            raise ValueError('Compact mask needs an existing typed two-axis numerical plan')
        if self.geometry.tokens >= 2**24:
            raise ValueError('Compact segment ordinals must remain exactly representable')

    @property
    def geometry(self):
        return self.parent.geometry

    @property
    def forward(self):
        return getattr(self.parent,'phase',None)=='forward' or isinstance(self.parent,NativeLoopForwardPlan)

    @property
    def context_shape(self):
        return self.geometry.batch_size*self.geometry.tokens, 32

    @property
    def arg_roles(self):
        roles=getattr(self.parent,'arg_roles',('in','in','in','out','out','out'))
        return ('in',)*(roles.count('in')+1)+('out',)*roles.count('out')

    @property
    def qk_dtype(self):
        return getattr(self.parent,'qk_dtype',torch.bfloat16 if isinstance(self.parent,(BF16ScoreForwardPlan,BF16ScoreBackwardPlan,PlainBF16SoftmaxAttentionPlan)) else torch.float32)

    @property
    def context_bytes(self):
        return self.context_shape[0]*32*4

    def program(self):
        return extend_compact_reader(self.parent.program(),
            index=self.arg_roles.count('in')-1,
            example=f'group/{self.geometry.heads}u')

    def identity(self):
        return hashlib.sha256(json.dumps(dict(
            contract='COMPACT_DYNAMIC_KEY_PADDING_AND_BLOCK_CAUSAL_SEGMENTS_V1',
            parent=self.parent.identity(),program=self.program(),
            context_shape=self.context_shape,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            sort_keys=True).encode()).hexdigest()

    def provenance(self):
        return dict(contract='COMPACT_DYNAMIC_KEY_PADDING_AND_BLOCK_CAUSAL_SEGMENTS_V1',
            context_shape=list(self.context_shape),context_bytes=self.context_bytes,
            score_scratch_shape=[32,32],additional_CB_bytes=0,
            reader_metadata_array_bytes=384,reader_stack_actual_acceptance='PENDING',
            mask_page_reused_only_before_publication=True,
            score_softmax_gradient_arithmetic_unchanged=True,
            physical_qualification=False,numerical_qualification=False)


def extend_compact_reader(program, *, index, example, combine_predicate=True):
        """Extend the existing NoC producer; caller owns its exact score grammar.

        `example` is the actual phase/group address, not a guessed head quotient.
        With combine_predicate=False the causal Boolean is untouched and both
        metadata rows are available to a source-typed predicate encoder.
        """
        # TT-Lang's DPS ABI requires every input before every output. Move
        # only tensor references, preserving each kernel's local argument map.
        def shift_accessor(match):
            tensor = int(match[1])
            if tensor < index:
                return match[0]
            # Rebased children can use whitespace or a named CTA base.
            # Preserve those source bytes and edit only the shifted tensor ID.
            start, end = match.span(1)
            origin = match.start()
            return match[0][:start-origin] + str(tensor + 1) + match[0][end-origin:]

        for kernel in program['kernels']:
            kernel['tensor_indices']=[v+(v>=index) for v in kernel['tensor_indices']]
            kernel['cpp_source']=_ACCESSOR.sub(shift_accessor,kernel['cpp_source'])
        reader=program['kernels'][0]
        if reader['kernel_config']['type']!='ReaderKernelConfig':
            raise ValueError('Compact attention requires the actual NoC reader')
        slot=len(reader['tensor_indices'])
        cb_count=len(program['cb_configs'])
        accessor=(f'    const auto compact=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::'
            f'get_tensor_accessor_args_cta_offset<{index},{cb_count}>(),{slot}>(),'
            f'get_common_arg_val<uint32_t>({slot}),4096);\n'
            '    uint32_t compact_query_segment[32],compact_key_segment[32],compact_key_live[32];\n')
        source=_once(reader['cpp_source'],'    Noc noc(0);','    Noc noc(0);\n'+accessor)
        # Read only the first and third F32 faces (metadata columns 0/1).
        # Two 1 KiB faces fit the existing 2 KiB BF16 mask FIFO as well as
        # the F32 FIFO, without reserving another CB or changing its counters.
        # The reserved mask FIFO is not published until both reads finish.
        # Reuse that same mask page, retaining only 384 bytes of row metadata
        # in the reader's stack. No additional CB or DRAM tile is allocated.
        load=f'''mask.reserve_back(1);
                const uint32_t compact_example={example};
                const uint32_t compact_scratch=mask.get_write_ptr();
                noc.async_read(compact,CoreLocalMem<uint32_t>(compact_scratch),1024,
                    {{.page_id=compact_example*st+qi,.offset_bytes=0}},{{}});
                noc.async_read(compact,CoreLocalMem<uint32_t>(compact_scratch+1024),1024,
                    {{.page_id=compact_example*st+qi,.offset_bytes=2048}},{{}});
                noc.async_read_barrier();
                volatile tt_l1_ptr uint32_t* compact_words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(compact_scratch);
                for(uint32_t r=0;r<32;++r){{
                    const uint32_t offset=(r/16)*256+(r%16)*16;
                    compact_query_segment[r]=compact_words[offset+1];
                }}
                noc.async_read(compact,CoreLocalMem<uint32_t>(compact_scratch),1024,
                    {{.page_id=compact_example*st+ki,.offset_bytes=0}},{{}});
                noc.async_read(compact,CoreLocalMem<uint32_t>(compact_scratch+1024),1024,
                    {{.page_id=compact_example*st+ki,.offset_bytes=2048}},{{}});
                noc.async_read_barrier();
                for(uint32_t r=0;r<32;++r){{
                    const uint32_t offset=(r/16)*256+(r%16)*16;
                    compact_key_live[r]=compact_words[offset];
                    compact_key_segment[r]=compact_words[offset+1];
                }}'''
        source=_once(source,'\n                mask.reserve_back(1);','\n                '+load)
        causal='(!causal || col<=row) && (!window || col+window>row)'
        if combine_predicate:
            source=_once(source,causal,causal+' && compact_key_live[col%32]!=0u && '
                'compact_query_segment[row%32]==compact_key_segment[col%32]')
            from .tt_lang_compact_bf16_tiles import specialize_bf16_mask
            source=specialize_bf16_mask(source)
        reader['cpp_source']=source
        reader['tensor_indices'].append(index)
        program['num_tensors']+=1
        return program


@lru_cache(maxsize=32)
def build_compact_attention_mask(plan):
    if not isinstance(plan,CompactAttentionMaskPlan):
        raise ValueError('Compact attention needs its typed numerical parent')
    if isinstance(plan.parent,(CanonicalDropoutAttentionPlan,CanonicalFlattenedMQAAttentionPlan,
                                CanonicalBF16SoftmaxAttentionPlan,MixedLoopForwardPlan,MixedLoopBackwardPlan)):
        from .tt_lang_compact_stochastic_mask import build_compact_stochastic_mask
        return build_compact_stochastic_mask(plan)
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl=ttl_module
    from tt_torch.tt_lang import tt_lang_operation
    grid=native_attention_core_grid(plan.program())
    terminal_fp32=isinstance(plan.parent,CanonicalFP32BackwardPlan)
    if plan.forward:
        @ttl.operation(grid=grid)
        def probe(query,key,value,compact,output,maximum,inverse):
            incoming=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            a=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            b=ttl.make_dataflow_buffer_like(maximum,shape=(1,1))
            c=ttl.make_dataflow_buffer_like(inverse,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:ttl.copy(query[0:1,0:1],item).wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with a.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
                    with b.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
                    with c.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with a.wait() as item:ttl.copy(item,output[0:1,0:1]).wait()
                with b.wait() as item:ttl.copy(item,maximum[0:1,0:1]).wait()
                with c.wait() as item:ttl.copy(item,inverse[0:1,0:1]).wait()
        def entry(query,key,value,compact,output,maximum,inverse):
            return invoke(query,key,value,compact,output,maximum,inverse)
    elif isinstance(plan.parent,PlainBF16SoftmaxAttentionPlan) and plan.parent.phase=='row_correction':
        @ttl.operation(grid=grid)
        def probe(query,key,value,dy,maximum,inverse,compact,correction):
            incoming=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:ttl.copy(query[0:1,0:1],item).wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with out.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with out.wait() as item:ttl.copy(item,correction[0:1,0:1]).wait()
        def entry(query,key,value,dy,maximum,inverse,compact,correction):
            return invoke(query,key,value,dy,maximum,inverse,compact,correction)
    elif plan.parent.phase=='row_correction':
        @ttl.operation(grid=grid)
        def probe(query,key,value,dy,maximum,inverse,compact,correction):
            incoming=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:ttl.copy(query[0:1,0:1],item).wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with out.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with out.wait() as item:ttl.copy(item,correction[0:1,0:1]).wait()
        def entry(query,key,value,dy,maximum,inverse,compact,correction):
            return invoke(query,key,value,dy,maximum,inverse,compact,correction)
    elif plan.parent.phase=='dq' and terminal_fp32:
        @ttl.operation(grid=grid)
        def probe(query,key,value,dy,maximum,inverse,correction,compact,dq):
            incoming=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:ttl.copy(query[0:1,0:1],item).wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with out.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with out.wait() as item:ttl.copy(item,dq[0:1,0:1]).wait()
        def entry(query,key,value,dy,maximum,inverse,correction,compact,dq):
            return invoke(query,key,value,dy,maximum,inverse,correction,compact,dq)
    elif plan.parent.phase=='dq':
        @ttl.operation(grid=grid)
        def probe(query,key,value,dy,maximum,inverse,correction,compact,dq):
            incoming=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            out=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:ttl.copy(query[0:1,0:1],item).wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with out.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with out.wait() as item:ttl.copy(item,dq[0:1,0:1]).wait()
        def entry(query,key,value,dy,maximum,inverse,correction,compact,dq):
            return invoke(query,key,value,dy,maximum,inverse,correction,compact,dq)
    elif terminal_fp32:
        @ttl.operation(grid=grid)
        def probe(query,key,value,dy,maximum,inverse,correction,compact,dk,dv):
            incoming=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            a=ttl.make_dataflow_buffer_like(dk,shape=(1,1))
            b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:ttl.copy(query[0:1,0:1],item).wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with a.reserve() as target:target.store(item)
                    with b.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with a.wait() as item:ttl.copy(item,dk[0:1,0:1]).wait()
                with b.wait() as item:ttl.copy(item,dv[0:1,0:1]).wait()
        def entry(query,key,value,dy,maximum,inverse,correction,compact,dk,dv):
            return invoke(query,key,value,dy,maximum,inverse,correction,compact,dk,dv)
    else:
        @ttl.operation(grid=grid)
        def probe(query,key,value,dy,maximum,inverse,correction,compact,dk,dv):
            incoming=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            a=ttl.make_dataflow_buffer_like(dk,shape=(1,1))
            b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:ttl.copy(query[0:1,0:1],item).wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with a.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
                    with b.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with a.wait() as item:ttl.copy(item,dk[0:1,0:1]).wait()
                with b.wait() as item:ttl.copy(item,dv[0:1,0:1]).wait()
        def entry(query,key,value,dy,maximum,inverse,correction,compact,dk,dv):
            return invoke(query,key,value,dy,maximum,inverse,correction,compact,dk,dv)
    program=plan.program();identity=plan.identity()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(*args);compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.compact_attention_mask.'+identity,
        arg_roles=plan.arg_roles,version_tag='compact-attention-mask-v1-'+identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1;operation._ttl_program=probe
    @wraps(operation)
    def checked(*args):
        vector,statistics=plan.parent.vector_shape,plan.parent.statistics_shape
        if plan.forward:
            shapes=[vector]*4+[statistics]*2
            types=[plan.qk_dtype,plan.qk_dtype,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32]
        else:
            shapes=[vector]*4+[statistics]*3
            types=[plan.qk_dtype,plan.qk_dtype,torch.bfloat16,torch.bfloat16]+[torch.float32]*3
            if plan.parent.phase!='row_correction':
                shapes+=[vector];types+=[torch.float32 if terminal_fp32 else torch.bfloat16]
                if plan.parent.phase=='dkdv':shapes+=[vector];types+=[torch.bfloat16]
        if isinstance(plan.parent,PlainBF16SoftmaxAttentionPlan) and not plan.forward:types[6]=torch.bfloat16
        shapes+=[plan.context_shape];types+=[torch.float32]
        if (len(args)!=len(shapes) or args[0].device.type!='xla' or any(
            tuple(t.shape)!=shape or t.dtype!=dtype or t.device!=args[0].device
            for t,shape,dtype in zip(args,shapes,types,strict=True))):
            raise ValueError('Compact attention changed its numerical/sequence-linear ABI')
        inputs=plan.arg_roles.count('in')-1
        return operation(*args[:inputs],args[-1],*args[inputs:-1])
    return checked
