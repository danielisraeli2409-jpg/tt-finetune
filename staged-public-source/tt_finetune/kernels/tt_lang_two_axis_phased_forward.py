"""Unrouted mixed-phase forward: all q/k sweeps execute inside native loops.

Actual BF16/F32 QK, additive mask, FP32 floor/softmax/dropout/PV.
ThreeFry uses the complete logical site's coordinates and runtime key/counter.
Only linear vectors/statistics and one fixed metadata tile reach DRAM.
Not model accuracy, routing, physical-peak or whole-engine acceptance.
"""
from dataclasses import dataclass,field
from functools import lru_cache,wraps
import hashlib
import json
import math
from pathlib import Path
import struct

import torch
from tt_finetune.kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from tt_finetune.kernels import tt_lang_two_axis_bf16_score as bf16
from tt_finetune.kernels import tt_lang_two_axis_fp32_probability as fp32
from tt_finetune.kernels.tt_lang_two_axis_typed_attention import once
from .tt_lang_threefry_random_access import ThreeFryTilePlan
from .tt_lang_phased_dropout_boundary import dropout_fragment, functional_fp32_gain_bits
from .tt_lang_two_axis_canonical_score import CanonicalScorePhases, _post_mask_scalar_score, _scalar_fifo
from .tt_lang_two_axis_finite_floor import maximum_to_score

ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class MixedLoopForwardPlan(NativeLoopForwardPlan):
    qkv_dtype:torch.dtype=torch.bfloat16
    probability:float=.1
    functional_fp32:bool=field(default=False,kw_only=True)
    score_phases:CanonicalScorePhases|None=field(default=None,kw_only=True)
    actual_batch_owned=False

    def __post_init__(self):
        super().__post_init__();g=self.geometry
        if ((g.batch_size!=1 and not (self.actual_batch_owned or self.functional_fp32))
                or type(self.functional_fp32) is not bool
                or (self.functional_fp32 and self.qkv_dtype != torch.float32)
                or not g.causal or g.window is not None
                or (self.score_phases is None and g.mask_fill!=torch.finfo(torch.bfloat16).min)
                or (self.score_phases is not None and (type(self.score_phases) is not CanonicalScorePhases
                    or self.qkv_dtype!=torch.float32 or not math.isfinite(g.mask_fill)))
                or self.qkv_dtype not in (torch.bfloat16,torch.float32)
                or type(self.probability) is not float or not math.isfinite(self.probability)
                or not 0.<self.probability<1.):
            raise ValueError('mixed loop requires actual phased MHA causal finite-mask/probability contract')
        self.rng_plan

    @property
    def rng_plan(self):
        g=self.geometry
        shape=(g.heads,g.tokens,g.tokens) if g.batch_size==1 else (g.batch_size,g.heads,g.tokens,g.tokens)
        return ThreeFryTilePlan(shape,23)

    @property
    def arg_roles(self):
        return ('in',)*4+('out',)*3

    @property
    def mask_word(self):
        return format(struct.unpack('<I',struct.pack('<f',self.geometry.mask_fill))[0],'#x')

    def cbs(self):
        rows=NativeLoopForwardPlan.cbs(self)
        rows.extend(dict(buffer_index=i,block_count=1,num_tiles=1) for i in range(21,26))
        rows=bf16._cbs(rows,{0,1,3,5,21} if self.qkv_dtype==torch.bfloat16 else set())
        rows[25].update(data_format='Int32')
        return rows

    def program(self):
        g=self.geometry;p=NativeLoopForwardPlan.program(self);p['num_tensors']=7
        reader=p['kernels'][0];body=reader['cpp_source'].replace('2048','4096')
        offset=len(self.cbs())
        body=once(body,f'_offset<4,{offset}>()',f'_offset<5,{offset}>()')
        body=once(body,f'_offset<5,{offset}>(),4>()',f'_offset<6,{offset}>(),4>()')
        if self.qkv_dtype==torch.bfloat16:body=bf16._reader(body)
        else:body=once(body,'bits[i]=permitted?0x3f800000u:0u;',f'bits[i]=permitted?0u:{self.mask_word}u;')
        # Preserve the already-proven full-site integer RNG helpers unchanged.
        rng=self.rng_plan;random_source=rng.program()['kernels'][0]['cpp_source']
        helpers=random_source[random_source.index('static inline uint32_t rotate_left('):random_source.index('\nvoid kernel_main()')]
        keep_bits=struct.unpack('<I',struct.pack('<f',1.-self.probability))[0]
        gain_bits=functional_fp32_gain_bits(self.probability) if self.functional_fp32 else 0x3f800000
        mask_function=f'''
void prepare_dropout(CircularBuffer& keep,uint32_t k0,uint32_t k1,uint64_t base,uint32_t head,uint32_t qi,uint32_t ki){{
    keep.reserve_back(1);
    volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(keep.get_write_ptr());
    for(uint32_t r=0;r<32;++r)for(uint32_t c=0;c<32;++c){{
        const uint64_t row=uint64_t(head)*{g.tokens}ull+qi*32+r;
        const uint64_t flat=row*{rng.columns}ull+ki*32+c;
        const uint64_t prefix=flat/({rng.axis_extent}ull*{rng.suffix}ull);
        const uint64_t coordinate=(flat/{rng.suffix}ull)%{rng.axis_extent}ull;
        const uint64_t counter=base+prefix*({rng.axis_extent}ull/2*{rng.suffix}ull)+(coordinate/2)*{rng.suffix}ull+flat%{rng.suffix}ull;
        uint32_t a,b;threefry(k0,k1,uint32_t(counter),uint32_t(counter>>32),a,b);
        const uint32_t uniform=uniform_f32_bits((coordinate&1u)?b:a);
        const uint32_t face=(r/16)*512+(c/16)*256+(r%16)*16+c%16;
        words[face]=uniform<{keep_bits}u?{gain_bits:#x}u:0u;
    }}
    keep.push_back(1);
}}
'''
        body=once(body,'void kernel_main() {',helpers+'\n'+mask_function+'\nvoid kernel_main() {')
        metadata=f'''
    const auto rng_state=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<3,{offset}>(),5>(),get_common_arg_val<uint32_t>(5),4096);
    CircularBuffer state(25),dropout_mask(22);state.reserve_back(1);
    noc.async_read(rng_state,CoreLocalMem<uint32_t>(state.get_write_ptr()),4096,{{.page_id=0}},{{}});
    noc.async_read_barrier();state.push_back(1);state.wait_front(1);
    const volatile tt_l1_ptr uint32_t* metadata=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(state.get_read_ptr());
    const uint32_t rng_k0=metadata[0],rng_k1=metadata[1];
    const uint64_t rng_base=uint64_t(metadata[2])|(uint64_t(metadata[3])<<32);
    state.pop_front(1);
'''
        body=once(body,'    CircularBuffer q(0),k(1),mask(5),v(14),ready(20);',metadata+'    CircularBuffer q(0),k(1),mask(5),v(14),ready(20);')
        body=once(body,'                    noc.async_read_barrier();v.push_back(capacity);',
            '                    noc.async_read_barrier();v.push_back(capacity);\n                    prepare_dropout(dropout_mask,rng_k0,rng_k1,rng_base,group,qi,ki);')
        reader['cpp_source']=body;reader['tensor_indices']=[0,1,2,5,6,3]
        writer=p['kernels'][2]
        writer['cpp_source']=once(writer['cpp_source'].replace('2048','4096'),f'_offset<3,{offset}>()',f'_offset<4,{offset}>()')
        writer['tensor_indices']=[4]
        compute=p['kernels'][1];body=compute['cpp_source']
        if self.score_phases is not None:
            body=fp32._mask_score(body,'additive')
            start=body.index('    // Distinct actual FP32 ADD mask boundary.')
            end=body.index('template <PoolType kind',start)
            split=self.score_phases.mask_after_phase
            before=''.join(_scalar_fifo(3,phase) for phase in self.score_phases.operations[:split])
            after=self.score_phases.operations[split:]
            add=_post_mask_scalar_score(after) if after else body[start:end]
            body=body[:start]+before+add+body[end:]
        elif self.qkv_dtype==torch.bfloat16:
            body=bf16._score_helpers(body)
            start=body.index('    // The explicit BF16 pack above');end=body.index('template <PoolType kind',start)
        else:
            body=fp32._mask_score(body,'additive')
            start=body.index('    // Distinct actual FP32 ADD mask boundary.');end=body.index('template <PoolType kind',start)
            fragment=body[start:end]
            for a,b in (('unary_op_init_common(3,4)','unary_op_init_common(3,21)'),
                    ('cb_reserve_back(4,1)','cb_reserve_back(21,1)'),('pack_reconfig_data_format(4)','pack_reconfig_data_format(21)'),
                    ('pack_tile(0,4)','pack_tile(0,21)'),('cb_push_back(4,1)','cb_push_back(21,1)')):
                fragment=once(fragment,a,b)
            body=body[:start]+fragment+body[end:]
            end=body.index('template <PoolType kind',start)
            start=body.index('}\n',start)
        if self.score_phases is None:
            # The legacy ADD terminal pack precedes the separate FP32 maximum.
            body=body[:start]+maximum_to_score(21)+body[end:]
        body=fp32._fp32_probability(body,casts=1)
        start=body.index('void probability_tile() {');end=body.index('void value_tile(',start)
        fragment=body[start:end];close=fragment.rfind('}')
        if self.functional_fp32:
            from .tt_lang_two_axis_ordinal_mqa import coefficient_product
            dropout=coefficient_product(13,22,24)
        else:
            dropout=dropout_fragment(13,22,23,24,self.probability)
        fragment=fragment[:close]+dropout+fragment[close:]
        body=body[:start]+fragment+body[end:]
        start=body.index('void value_tile(');end=body.index('} // namespace',start)
        fragment=body[start:end].replace('(13,','(24,').replace(',13,',',24,')
        body=body[:start]+fragment+body[end:]
        compute['cpp_source']='''#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"
'''+body
        modes=compute['kernel_config']['unpack_to_dest_modes']
        for i in (13,22,23):modes[i]='Fp32'
        modes[21]='Default' if self.qkv_dtype==torch.bfloat16 else 'Fp32'
        for i in (3,5):modes[i]='Default' if self.qkv_dtype==torch.bfloat16 else 'Fp32'
        modes[24]='Default'
        return p

    def identity(self):
        return hashlib.sha256(json.dumps(dict(program=self.program(),rng_identity=self.rng_plan.identity(),
            parent=NativeLoopForwardPlan(self.geometry).identity(),dtype=str(self.qkv_dtype),probability=self.probability,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=8)
def build(plan):
    from .tt_lang_two_axis_head_parallel_phased import HeadParallelMixedForwardPlan
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    if type(plan) not in (MixedLoopForwardPlan, HeadParallelMixedForwardPlan):raise ValueError('explicit mixed forward plan required')
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=native_attention_core_grid(plan.program()))
    def probe(q,k,v,state,out,mx,iv):
        src=ttl.make_dataflow_buffer_like(v,shape=(1,1));dst=ttl.make_dataflow_buffer_like(out,shape=(1,1))
        ms=ttl.make_dataflow_buffer_like(mx,shape=(1,1));ins=ttl.make_dataflow_buffer_like(iv,shape=(1,1))
        @ttl.datamovement()
        def read():
            with src.reserve() as x:tx=ttl.copy(v[0:1,0:1],x);tx.wait()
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
    program=plan.program();identity=plan.identity()
    @tt_lang_operation(operation_id='tt_finetune.experimental.mixed_phased_native_loop_forward.'+identity,
        arg_roles=('in',)*4+('out',)*3,version_tag=identity)
    def operation(q,k,v,state,out,mx,iv):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(q,k,v,state,out,mx,iv)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=7;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1
    @wraps(operation)
    def checked(q,k,v,state,out,mx,iv):
        values=(q,k,v,state,out,mx,iv)
        shapes=[plan.vector_shape]*3+[(32,32),plan.vector_shape]+[plan.statistics_shape]*2
        types=[plan.qkv_dtype]*2+[torch.float32,torch.int32,torch.float32,torch.float32,torch.float32]
        if (q.device.type!='xla' or any(x.device!=q.device or x.dtype!=dtype or tuple(x.shape)!=shape or x.requires_grad
                for x,dtype,shape in zip(values,types,shapes,strict=True))):
            raise ValueError('mixed forward changed physical precision/geometry ABI')
        return operation(*values)
    return checked


