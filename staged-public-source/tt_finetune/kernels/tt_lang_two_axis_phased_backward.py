"""Unrouted complete mixed/phased native-loop adjoint candidate.

Three fixed-count programs: row correction, dQ, literal Q.T@dS plus dV.
QK/dS/dQ/dK phase BF16 or F32; P/dropout/dP/dY/PV remain F32.
All score/probability/mask/dropout scratch is32x32; compact row statistics
and linear vectors only. No current model or physical-peak acceptance.
"""
from dataclasses import dataclass,field
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path
import re

import torch
from tt_finetune.kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from tt_finetune.kernels import tt_lang_two_axis_bf16_score as bf16
from tt_finetune.kernels import tt_lang_two_axis_fp32_probability as fp32
from tt_finetune.kernels.tt_lang_two_axis_typed_attention import once
from .tt_lang_two_axis_phased_forward import MixedLoopForwardPlan
from .tt_lang_two_axis_canonical_score import CanonicalScorePhases, _scalar_fifo
from .tt_lang_phased_dropout_boundary import dropout_fragment
from .tt_lang_two_axis_finite_floor import maximum_adjoint

ttl=None
tt_lang_operation=None


def inplace_dropout(value,mask,temporary,probability):
    # Both input FIFOs are popped after the first PACK, BEFORE the final
    # output reservation. Thus value may safely publish its next generation.
    body=dropout_fragment(value,mask,temporary,31,probability)
    for old,new in ((f'compute_kernel_hw_startup({temporary},31)',f'compute_kernel_hw_startup({temporary},{value})'),
            ('cb_reserve_back(31,1)',f'cb_reserve_back({value},1)'),
            ('pack_reconfig_data_format(31)',f'pack_reconfig_data_format({value})'),
            ('pack_tile(0,31)',f'pack_tile(0,{value})'),('cb_push_back(31,1)',f'cb_push_back({value},1)')):
        body=once(body,old,new)
    return body


def score_gradient(bf16_phase):
    cast=('    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();\n'
          '    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);\n') if bf16_phase else ''
    return '''void score_gradient() {
    cb_wait_front(24,1);cb_wait_front(12,1);cb_wait_front(25,1);cb_wait_front(23,1);
    unary_op_init_common(24,20);unary_bcast_init<BroadcastType::COL>(25,20);
    tile_regs_acquire();unary_bcast<BroadcastType::COL>(25,0,1);
    copy_tile_to_dst_init_short_with_dt(25,24);copy_tile(24,0,0);
    sub_binary_tile_init();sub_binary_tile(0,1,0);
    copy_tile_to_dst_init_short_with_dt(24,12);copy_tile(12,0,1);
    mul_binary_tile_init();mul_binary_tile(0,1,0);
    // Preserve the original FP32 softmax-VJP publication before maximum VJP.
    tile_regs_commit();cb_reserve_back(20,1);tile_regs_wait();
    pack_reconfig_data_format(20);pack_tile(0,20);
    tile_regs_release();cb_push_back(20,1);cb_pop_front(24,1);cb_pop_front(12,1);
    cb_wait_front(20,1);compute_kernel_hw_startup(20,27);
'''+maximum_adjoint(20)+cast+'''    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);cb_pop_front(20,1);cb_pop_front(23,1);
}

'''


def additive_score_gradient(phases):
    source=score_gradient(False)
    source=once(source,'cb_wait_front(23,1);','')
    source=once(source,'cb_pop_front(23,1);','')
    pack='    cb_wait_front(20,1);compute_kernel_hw_startup(20,27);\n'
    inverse=''.join(_scalar_fifo(20,phase) for phase in reversed(phases.operations))
    transfer='    copy_tile_to_dst_init_short(20);tile_regs_acquire();copy_tile(20,0,0);\n'
    source=once(source,pack+maximum_adjoint(20),inverse+pack+transfer)
    return once(source,' before maximum VJP','')


@dataclass(frozen=True)
class MixedLoopBackwardPlan(NativeLoopBackwardPlan):
    qkv_dtype:torch.dtype=torch.bfloat16
    probability:float=.1
    functional_fp32:bool=field(default=False,kw_only=True)
    score_phases:CanonicalScorePhases|None=field(default=None,kw_only=True)

    def __post_init__(self):
        super().__post_init__();self.forward_plan

    @property
    def forward_plan(self):
        return MixedLoopForwardPlan(self.geometry,self.qkv_dtype,self.probability,
            functional_fp32=self.functional_fp32,score_phases=self.score_phases)
    @property
    def dropout_mask_cb(self):return 7 if (self.geometry.tokens//32)%2 else 6
    @property
    def arg_roles(self):
        return (('in',)*7+('out',) if self.phase=='row_correction' else
            ('in',)*8+('out',)*(2 if self.phase=='dkdv' else 1))

    def cbs(self):
        rows=NativeLoopBackwardPlan.cbs(self)
        indices={0,1,3,5,19,21,22,23,30} if self.qkv_dtype==torch.bfloat16 else set()
        if self.qkv_dtype==torch.bfloat16 and self.phase_index:indices.add(27)
        if self.qkv_dtype==torch.bfloat16 and self.phase=='dkdv':indices.add(26)
        return bf16._cbs(rows,indices)

    def program(self):
        p=NativeLoopBackwardPlan.program(self);f=self.forward_plan.program()
        reader=p['kernels'][0];body=reader['cpp_source'].replace('2048','4096')
        # CB23 is compute-owned saved ADD output, NEVER a reader Boolean mask.
        body=once(body,'CircularBuffer mask(5),retained_mask(23),retained_key(22);',
            f'CircularBuffer mask(5),retained_key(22),dropout_mask({self.dropout_mask_cb});')
        phase=self.phase_index
        for fragment in (
            f'#if {phase} != 0\n                retained_mask.reserve_back(1);\n#endif\n',
            f'#if {phase} != 0\n                volatile tt_l1_ptr uint32_t* second=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(retained_mask.get_write_ptr());\n#endif\n',
            f'#if {phase} != 0\n                    second[i]=bits;\n#endif\n',
            f'#if {phase} != 0\n                retained_mask.push_back(1);\n#endif\n'):
            body=once(body,fragment,'')
        # dK literally transposes Q; retain its full words through an actual
        # copy/transpose unpack mode, separate from the QK MMA input's mode.
        marker=f'#if {phase} == 1\n                retained_key.reserve_back(capacity);'
        start=body.index(marker);end=body.index('#endif',start)
        alias=f'''#elif {phase} == 2
                retained_key.reserve_back(capacity);noc.async_write_zeros(retained_key,capacity*4096);
                noc.write_zeros_l1_barrier();
                for (uint32_t d=0;d<dt;++d)
                    noc.async_read(query,CoreLocalMem<uint32_t>(retained_key.get_write_ptr()+d*4096),4096,{{.page_id=qrow*dt+d}},{{}});
                noc.async_read_barrier();retained_key.push_back(capacity);
'''
        body=body[:end]+alias+body[end:]
        if self.qkv_dtype==torch.bfloat16:body=bf16._reader(body)
        else:body=once(body,'))?0x3f800000u:0u;',f'))?0u:{self.forward_plan.mask_word}u;')
        offset=len(self.cbs())
        body=once(body,f'_offset<6,{offset}>(),6>()',f'_offset<7,{offset}>(),6>()')
        # Reader's final local argument is state; corrections retain local6.
        local=6 if phase==0 else 7
        metadata=f'''
    const auto rng_state=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<6,{offset}>(),{local}>(),get_common_arg_val<uint32_t>({local}),4096);
    // Reader-only pre-pair raw scratch. Do NOT publish a FIFO token: writer
    // may already be waiting for correction20. Compute cannot touch any pair
    // scratch before the first Q epoch, which is published strictly below.
    const uint32_t metadata_address=dropout_mask.get_write_ptr();
    noc.async_read(rng_state,CoreLocalMem<uint32_t>(metadata_address),4096,{{.page_id=0}},{{}});
    noc.async_read_barrier();
    const volatile tt_l1_ptr uint32_t* metadata=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(metadata_address);
    const uint32_t rng_k0=metadata[0],rng_k1=metadata[1];
    const uint64_t rng_base=uint64_t(metadata[2])|(uint64_t(metadata[3])<<32);
'''
        marker=f'    CircularBuffer mask(5),retained_key(22),dropout_mask({self.dropout_mask_cb});'
        body=once(body,marker,marker+'\n'+metadata)
        fw_reader=f['kernels'][0]['cpp_source']
        rng_helpers=fw_reader[fw_reader.index('static inline uint32_t rotate_left('):fw_reader.index('\nvoid kernel_main()')]
        body=once(body,'void kernel_main() {',rng_helpers+'\nvoid kernel_main() {')
        generation='                prepare_dropout(dropout_mask,rng_k0,rng_k1,rng_base,group,qi,ki);\n'
        if phase==2:generation+=generation
        body=once(body,'                mask.push_back(1);','                mask.push_back(1);\n'+generation)
        reader['cpp_source']=body
        reader['tensor_indices']=list(range(6))+([7] if phase else [])+[6]
        writer=p['kernels'][2];body=writer['cpp_source']
        for index in (8,7,6):body=once(body,f'_offset<{index},{offset}>()',f'_offset<{index+1},{offset}>()')
        if self.qkv_dtype==torch.float32:body=body.replace('2048','4096')
        writer['cpp_source']=body;writer['tensor_indices']=[7] if phase==0 else [8] if phase==1 else [8,9]
        compute=p['kernels'][1];body=compute['cpp_source']
        start=body.index('\nnamespace {\nvoid backward_probability()')
        helpers=f['kernels'][1]['cpp_source'].split('void reciprocal_tile()',1)[0]
        # Reuse exact score/exp/reduction grammar but retain actual masked
        # score23 for the floor-tie derivative. Row correction retires it here.
        stop=helpers.index('template <PoolType kind')
        score=helpers[:stop]
        if self.score_phases is None:
            score=re.sub(r'\b21\b','23',score)
            if phase:score=once(score,'cb_pop_front(23,1);','')
        helpers=score+helpers[stop:]+'} // namespace\n#include "api/compute/transpose.h"\n'
        body=helpers+body[start:]
        a=body.index('void backward_probability()');b=body.index('void probability_gradient()',a)
        body=body[:a]+fp32._fp32_probability(body[a:b],casts=1)+body[b:]
        a=body.index('void score_gradient()');b=body.index('template <uint32_t source,uint32_t output>',a)
        gradient=(score_gradient(self.qkv_dtype==torch.bfloat16) if self.score_phases is None
            else additive_score_gradient(self.score_phases))
        body=body[:a]+gradient+body[b:]
        for out,role in ((19,'dq'),(21,'dk')):
            body=once(body,f'{out},{self.geometry.k_phase(role)},true>',f'{out},{self.geometry.k_phase(role)},false>')
        if self.qkv_dtype==torch.bfloat16:
            body=once(body,f'26,{self.geometry.k_phase("dv")},false>',f'26,{self.geometry.k_phase("dv")},true>')
        # UNPACK must wait for the final published dS generation.
        marker=f'#elif {phase} == 1\n                score_gradient();cb_wait_front(22,capacity);'
        body=once(body,marker,marker.replace('score_gradient();','score_gradient();cb_wait_front(27,1);'))
        body=once(body,'transpose_one<0,30>(d)','transpose_one<22,30>(d)')
        body=once(body,'                score_gradient();cb_wait_front(13,1);',
            '                score_gradient();cb_wait_front(22,capacity);cb_wait_front(13,1);')
        body=once(body,'                cb_pop_front(31,1);cb_pop_front(27,1);cb_pop_front(25,1);',
            '                cb_pop_front(31,1);cb_pop_front(27,1);cb_pop_front(25,1);cb_pop_front(22,capacity);')
        # Row-correction writer owns CB20 from entry; never publish dropout
        # intermediates there. dS27 is unused in that phase and is FP32.
        temporary=27 if phase==0 else 20
        if self.functional_fp32:
            from .tt_lang_two_axis_ordinal_mqa import coefficient_product
            dp=coefficient_product(24,self.dropout_mask_cb,24)
            probability=coefficient_product(13,self.dropout_mask_cb,13)
        else:
            dp=inplace_dropout(24,self.dropout_mask_cb,temporary,self.probability)
            probability=inplace_dropout(13,self.dropout_mask_cb,temporary,self.probability)
        insert='\nvoid dropout_dp() {\n'+dp+'}\n'
        if phase==2:insert+='\nvoid dropout_probability() {\n'+probability+'}\n'
        marker='void publish_correction() {';body=once(body,marker,insert+'\n'+marker)
        marker='score_tile();exponential_tile();backward_probability();probability_gradient();'
        replacement=marker+'dropout_dp();'+('dropout_probability();' if phase==2 else '')
        body=once(body,marker,replacement);compute['cpp_source']=body
        modes=compute['kernel_config']['unpack_to_dest_modes']
        for i in (13,24,self.dropout_mask_cb):modes[i]='Fp32'
        if phase==0:modes[27]='Fp32'
        for i in (3,5,21,23):modes[i]='Default' if self.qkv_dtype==torch.bfloat16 else 'Fp32'
        modes[22]='Fp32' if phase==2 and self.qkv_dtype==torch.float32 else 'Default'
        for i in (0,30,31):modes[i]='Default'
        return p

    def identity(self):
        return hashlib.sha256(json.dumps(dict(program=self.program(),forward_dependency=self.forward_plan.identity(),
            parent=NativeLoopBackwardPlan(self.geometry,self.phase).identity(),phase=self.phase,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=16)
def build(plan):
    from .tt_lang_two_axis_head_parallel_phased import HeadParallelMixedBackwardPlan
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    if type(plan) not in (MixedLoopBackwardPlan, HeadParallelMixedBackwardPlan):raise ValueError('explicit mixed backward phase plan required')
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if plan.phase=='row_correction':
        @ttl.operation(grid=native_attention_core_grid(plan.program()))
        def probe(q,k,v,dy,mx,iv,state,c):
            src=ttl.make_dataflow_buffer_like(dy,shape=(1,1));dst=ttl.make_dataflow_buffer_like(c,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(dy[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,c[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,mx,iv,state,c):return invoke(q,k,v,dy,mx,iv,state,c)
    elif plan.phase=='dq':
        @ttl.operation(grid=native_attention_core_grid(plan.program()))
        def probe(q,k,v,dy,mx,iv,state,c,dq):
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
        def entry(q,k,v,dy,mx,iv,state,c,dq):return invoke(q,k,v,dy,mx,iv,state,c,dq)
    else:
        @ttl.operation(grid=native_attention_core_grid(plan.program()))
        def probe(q,k,v,dy,mx,iv,state,c,dk,dv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            a=ttl.make_dataflow_buffer_like(dk,shape=(1,1));b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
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
        def entry(q,k,v,dy,mx,iv,state,c,dk,dv):return invoke(q,k,v,dy,mx,iv,state,c,dk,dv)
    program=plan.program();identity=plan.identity()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.mixed_phased_native_loop_backward.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1
    @wraps(operation)
    def checked(*args):
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2+[(32,32),plan.statistics_shape]
        types=[plan.qkv_dtype]*2+[torch.float32]*4+[torch.int32,torch.float32]
        if plan.phase_index:
            shapes+=[plan.vector_shape]*(len(plan.arg_roles)-8)
            types+=[plan.qkv_dtype]*(len(plan.arg_roles)-8)
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(
                x.device!=args[0].device or tuple(x.shape)!=shape or x.dtype!=dtype or x.requires_grad
                for x,shape,dtype in zip(args,shapes,types,strict=True))):
            raise ValueError('mixed backward changed physical precision/geometry/manual-adjoint ABI')
        return operation(*args)
    return checked

