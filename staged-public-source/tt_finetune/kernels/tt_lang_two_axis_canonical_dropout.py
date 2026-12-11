"""Distinct canonical BF16 probability-dropout programs; UNROUTED candidate.

Preserve the accepted FP32 score/reduction and terminal QK owners. Only the
typed BF16 P/dP product is inserted. Metadata is an INPUT before outputs, never
an S-sized mask. Backward reuses a provably retired one-page CB, not CB33.
No change to any parent program or numerical reference.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import torch

from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from .tt_lang_two_axis_canonical_backward import CanonicalFP32BackwardPlan
from .tt_lang_two_axis_canonical_score import (CanonicalScoreForwardPlan,
    CanonicalScoreCorrectionPlan, CanonicalScoreBackwardPlan)
from .tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan

ROOT = Path(__file__).resolve().parent
ttl = None
tt_lang_operation = None


def _once(body, old, new):
    if body.count(old) != 1:
        raise ValueError('canonical dropout dependency boundary changed: '+old[:100])
    return body.replace(old, new, 1)


def _helpers():
    body = (ROOT/'cpp/fp32_scalar_scale_reader.cpp').read_text()
    ieee = body.split('namespace {\n', 1)[1].split(
        'FORCE_INLINE uint32_t canonical_ttnn_multiply', 1)[0]
    return ('\n'+(ROOT/'cpp/splitmix64_probability_tile.h').read_text()+'\nnamespace {\n'+ieee+
        (ROOT/'cpp/canonical_splitmix_attention_product.h').read_text()+'\n}\n')


def _select_literal_branches(source):
    """Resolve only already-substituted phase conditions, before ABI remap.

    Parent templates include dead phase accessors beyond their live arity.
    Never add invented bindings for those dead IDs or relax the remapper.
    Unknown preprocessor conditions fail closed, not guessed/silently erased.
    """
    import re
    stack=[];output=[];enabled=True
    def condition(text):
        match=re.fullmatch(r'([012])\s*(==|!=)\s*([012])',text.strip())
        if not match:raise ValueError('unrepresented phase preprocessor condition: '+text)
        left,operation,right=match.groups()
        return (left==right) if operation=='==' else (left!=right)
    for line in source.splitlines(keepends=True):
        stripped=line.strip()
        if stripped.startswith('#if '):
            selected=condition(stripped[4:]);stack.append([enabled,selected,False]);enabled=enabled and selected
        elif stripped.startswith('#elif '):
            if not stack or stack[-1][2]:raise ValueError('invalid phase elif')
            outer,taken,_=stack[-1];selected=condition(stripped[6:]);enabled=outer and not taken and selected
            stack[-1][1]=taken or selected
        elif stripped=='#else':
            if not stack or stack[-1][2]:raise ValueError('invalid phase else')
            outer,taken,_=stack[-1];enabled=outer and not taken;stack[-1][1:]=[True,True]
        elif stripped=='#endif':
            if not stack:raise ValueError('invalid phase endif')
            enabled=stack.pop()[0]
        elif stripped.startswith(('#if','#elif','#else','#endif')):
            raise ValueError('unrepresented phase directive')
        elif enabled:output.append(line)
    if stack:raise ValueError('unterminated phase condition')
    return ''.join(output)


@dataclass(frozen=True)
class CanonicalDropoutAttentionPlan:
    parent: object

    def __post_init__(self):
        if type(self.parent) not in (NativeLoopForwardPlan, CanonicalScoreForwardPlan,
                NativeLoopBackwardPlan, CanonicalScoreCorrectionPlan,
                CanonicalFP32BackwardPlan, CanonicalScoreBackwardPlan,
                CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan):
            raise ValueError('canonical dropout needs an explicit typed-score/BF16-P canonical parent')
        if type(self.parent) is NativeLoopBackwardPlan and self.parent.phase != 'row_correction':
            raise ValueError('canonical QK adjoints must retain their FP32 terminal parent')
        if self.cb_bytes > 1408*1024:
            raise ValueError('canonical dropout exceeds bounded actual CB/L1 admission')

    @property
    def phase(self):
        return getattr(self.parent, 'phase', 'forward')

    @property
    def geometry(self): return self.parent.geometry
    @property
    def vector_shape(self): return self.parent.vector_shape
    @property
    def statistics_shape(self): return self.parent.statistics_shape
    @property
    def qk_dtype(self):
        return torch.bfloat16 if type(self.parent) in (CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan) else torch.float32
    @property
    def arg_roles(self):
        roles=('in',)*3+('out',)*3 if self.phase=='forward' else self.parent.arg_roles
        n=roles.index('out')
        return roles[:n]+('in',)+roles[n:]

    def cbs(self):
        result = self.parent.cbs()
        if self.phase == 'forward':
            result += [dict(buffer_index=i, data_format=dtype, page_size=size,
                total_size=size, num_tiles=1, block_count=1)
                for i, dtype, size in ((len(result), 'Int32', 4096), (len(result)+1, 'BFloat16', 2048))]
        return result

    @property
    def cb_bytes(self): return sum(row['total_size'] for row in self.cbs())

    def program(self):
        result = self.parent.program()
        result['num_tensors'] += 1
        result['cb_configs'] = self.cbs()
        reader, compute, writer = result['kernels']
        source = reader['cpp_source']
        cb_count = len(result['cb_configs'])
        if self.phase == 'forward':
            from .tt_lang_program_composition import _rebase_tensor_accessor_cta_offsets
            if _rebase_tensor_accessor_cta_offsets(result['kernels'], old_offset=len(self.parent.cbs()), new_offset=cb_count) != 6:
                raise ValueError('canonical forward TensorAccessor ownership changed')
            source = reader['cpp_source']
        index, local = result['num_tensors']-1, len(reader['tensor_indices'])
        reader['tensor_indices'].append(index)
        scratch = len(self.parent.cbs()) if self.phase=='forward' else 31 if self.phase=='row_correction' else 18
        product_cb=scratch+1 if self.phase=='forward' else scratch
        # BW metadata is RAW pre-pair scratch, NOT a published CB epoch.
        # NoC-only pop does not advance compute's LOCAL tiles_acked. Reusing
        # that CB afterward would let compute consume a stale metadata token.
        # Adjoint18 has no live reduction scaler;20 remains compute-owned.
        setup = f'''    const auto probability_metadata=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<{index},{cb_count}>(),{local}>(),get_common_arg_val<uint32_t>({local}),4096);
    CircularBuffer probability_state({scratch}),probability_input(13),probability_dp(24),probability_product({product_cb});
'''
        if self.phase=='forward':
            setup+='''    probability_state.reserve_back(1);
    noc.async_read(probability_metadata,CoreLocalMem<uint32_t>(probability_state.get_write_ptr()),4096,{.page_id=0},{});
    noc.async_read_barrier();probability_state.push_back(1);probability_state.wait_front(1);
    const auto probability_key=canonical_probability_state(probability_state.get_read_ptr());
    probability_state.pop_front(1);
'''
        else:
            setup+='''    // RAW private startup scratch, no FIFO counter or pointer mutation.
    const uint32_t metadata_address=probability_state.get_write_ptr();
    noc.async_read(probability_metadata,CoreLocalMem<uint32_t>(metadata_address),32,{.page_id=0},{});
    noc.async_read_barrier();
    const auto probability_key=canonical_probability_state(metadata_address);
'''
        source = _once(source, '    Noc noc(0);\n', '    Noc noc(0);\n'+setup)
        source = _helpers()+source
        # Helpers need dataflow types before their declarations.
        source = '#include "api/dataflow/circular_buffer.h"\n#include "api/core_local_mem.h"\n'+source
        body = compute['cpp_source']
        if self.phase == 'forward':
            marker = 'noc.async_read_barrier();v.push_back(capacity);'
            source = _once(source, marker, marker+f'''
                    canonical_probability_tile(probability_input,probability_product,group,qi,ki,{self.geometry.tokens}u,probability_key,false);''')
            start = body.index('void value_tile(')
            end = body.index('\n}', start)+2
            segment = body[start:end]
            import re
            segment = re.sub(r'\b13\b', str(product_cb), segment)
            body = body[:start]+segment+body[end:]
        else:
            if self.phase!='row_correction':
                source=_once(source,'    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<18,ckernel::PoolType::SUM,ckernel::ReduceDim::REDUCE_ROW>();\n','')
                body=_once(body,'    cb_wait_front(18,1);\n','')
                body=_once(body,'    cb_pop_front(18,1);\n','')
            marker = '                retained_mask.push_back(1);\n#endif'
            source = _once(source, marker, marker+f'''
#if {self.parent.phase_index} == 2
                canonical_probability_tile_inplace(probability_input,probability_product,group,qi,ki,{self.geometry.tokens}u,probability_key);
#endif
                canonical_probability_tile_inplace(probability_dp,probability_product,group,qi,ki,{self.geometry.tokens}u,probability_key);''')
            before_dp=('\n                cb_wait_front(18,1);transpose_one<13,31>();'
                'cb_pop_front(13,1);cb_pop_front(18,1);') if self.phase=='dkdv' else ''
            body=_once(body,'score_tile();exponential_tile();backward_probability();probability_gradient();',
                'score_tile();exponential_tile();backward_probability();'+before_dp+
                f'\n                probability_gradient();cb_wait_front({scratch},1);cb_pop_front({scratch},1);')
            if self.phase=='dkdv':
                body = _once(body, 'score_gradient();cb_wait_front(13,1);transpose_one<13,31>();cb_pop_front(13,1);',
                    'score_gradient();')
            # Original BF16 dP consumers and BF16 P transpose remain literal.
            # The q0-last epoch prevents next-pair handoff during score work;
            # row correction uses dormant31, NOT writer-owned20. Adjoint18
            # has ONE producer (NoC) and ONE consumer (compute); compute20
            # keeps its original pack/unpack counters and scalar ownership.
        reader['cpp_source'], compute['cpp_source'] = source, body
        # Physical construction above appends metadata to avoid ad-hoc edits
        # to common runtime argument positions. Publish the mandatory DPS
        # in* out+ ABI using the existing qualified full TensorAccessor remap.
        from .tt_lang_program_composition import remap_serialized_child
        for kernel in result['kernels']:
            kernel['cpp_source']=_select_literal_branches(kernel['cpp_source'])
        insertion=self.arg_roles.index('out')-1
        mapping={i:i if i<insertion else i+1 for i in range(index)}
        mapping[index]=insertion
        return remap_serialized_child(result,mapping)

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='canonical_splitmix_BF16_probability_two_axis_v1',
            phase=self.phase, program=self.program(), parent=self.parent.identity(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_canonical_dropout_attention(plan):
    from .tt_lang_two_axis_canonical_flattened_mqa import CanonicalFlattenedMQAAttentionPlan
    from .tt_lang_two_axis_canonical_bf16_softmax import CanonicalBF16SoftmaxAttentionPlan
    if type(plan) not in (CanonicalDropoutAttentionPlan,CanonicalFlattenedMQAAttentionPlan,CanonicalBF16SoftmaxAttentionPlan):
        raise ValueError('canonical dropout requires its explicit typed program')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    # Literal public signatures preserve tensor arity and mandatory in* out+.
    if plan.phase == 'forward':
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,metadata,out,maximum,inverse):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(out,shape=(1,1))
            second=ttl.make_dataflow_buffer_like(maximum,shape=(1,1))
            third=ttl.make_dataflow_buffer_like(inverse,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
                    with second.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
                    with third.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,out[0:1,0:1]);tx.wait()
                with second.wait() as item:
                    tx=ttl.copy(item,maximum[0:1,0:1]);tx.wait()
                with third.wait() as item:
                    tx=ttl.copy(item,inverse[0:1,0:1]);tx.wait()
    elif plan.phase == 'row_correction' and type(plan) is CanonicalBF16SoftmaxAttentionPlan:
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,dy,maximum,inverse,metadata,correction):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,correction[0:1,0:1]);tx.wait()
    elif plan.phase == 'row_correction':
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,dy,maximum,inverse,metadata,correction):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,correction[0:1,0:1]);tx.wait()
    elif plan.phase == 'dq':
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,dy,maximum,inverse,correction,metadata,out):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(out,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,out[0:1,0:1]);tx.wait()
    else:
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,dy,maximum,inverse,correction,metadata,dk,dv):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(dk,shape=(1,1))
            second=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(item)
                    with second.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,dk[0:1,0:1]);tx.wait()
                with second.wait() as item:
                    tx=ttl.copy(item,dv[0:1,0:1]);tx.wait()
    program, identity = plan.program(), plan.identity()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    if plan.phase == 'forward':
        def entry(q,k,v,metadata,out,maximum,inverse):return invoke(q,k,v,metadata,out,maximum,inverse)
    elif plan.phase == 'row_correction':
        def entry(q,k,v,dy,maximum,inverse,metadata,correction):return invoke(q,k,v,dy,maximum,inverse,metadata,correction)
    elif plan.phase == 'dq':
        def entry(q,k,v,dy,maximum,inverse,correction,metadata,dq):return invoke(q,k,v,dy,maximum,inverse,correction,metadata,dq)
    else:
        def entry(q,k,v,dy,maximum,inverse,correction,metadata,dk,dv):return invoke(q,k,v,dy,maximum,inverse,correction,metadata,dk,dv)
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.canonical_two_axis_dropout.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.physical_programs=operation.public_custom_calls=1
    operation.artifact_format,operation.safe_default=4,False
    @wraps(operation)
    def checked(*args):
        correction_dtype=plan.correction_dtype if type(plan) is CanonicalBF16SoftmaxAttentionPlan else torch.float32
        if plan.phase == 'forward':
            types=[plan.qk_dtype,plan.qk_dtype,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32]
            shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2
        else:
            types=[plan.qk_dtype,plan.qk_dtype,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32]
            shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2
            if plan.phase != 'row_correction':types.append(correction_dtype);shapes.append(plan.statistics_shape)
            types.append(correction_dtype if plan.phase=='row_correction' else plan.qk_dtype)
            shapes.append(plan.statistics_shape if plan.phase=='row_correction' else plan.vector_shape)
            if plan.phase == 'dkdv':types.append(torch.bfloat16);shapes.append(plan.vector_shape)
        if type(plan) in (CanonicalFlattenedMQAAttentionPlan,CanonicalBF16SoftmaxAttentionPlan):
            shapes[1]=shapes[2]=plan.kv_shape
            if plan.phase=='dkdv':shapes[-2:]=[plan.kv_shape,plan.kv_shape]
        insertion=plan.arg_roles.index('out')-1
        types.insert(insertion,torch.int32);shapes.insert(insertion,(32,32))
        if (len(args)!=len(types) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or t.dtype!=dtype or tuple(t.shape)!=shape or t.requires_grad
                for t,dtype,shape in zip(args,types,shapes,strict=True))):
            raise ValueError('canonical dropout changed its exact typed tensor/metadata ABI')
        return operation(*args)
    return checked
