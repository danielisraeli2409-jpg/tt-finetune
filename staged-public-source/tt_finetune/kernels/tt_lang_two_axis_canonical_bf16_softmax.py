"""Distinct BF16 score/scalar/Boolean/softmax canonical two-axis profile.

Direct BF16 softmax PACK is not FP32-softmax followed by an SFPU cast.
BF16 saved probability feeds backward. The actual compiled decomposition has
BF16 product, SUM terminal and SUB boundaries before the BF16 VJP pack; this
is NOT the SDK moreh FP32-intermediate profile. Scalar phases keep IEEE/RNE BF16
boundaries and reverse order in backward. UNROUTED, not numerical acceptance.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from .tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan
from .tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan,_once
from .tt_lang_two_axis_canonical_flattened_mqa import CanonicalFlattenedMQAAttentionPlan
from .tt_lang_two_axis_finite_floor import maximum_adjoint, maximum_to_score
from .tt_lang_bf16_scalar_boundary import scalar_boundary_bits

ROOT=Path(__file__).resolve().parent


def _scalar_helpers(operations, *, exact_tables=False):
    # Reuse the independently qualified IEEE divide/multiply and BF16 RNE,
    # not the FP32 TTNN multiply's different one-ULP packing adjustment.
    source=(ROOT/'cpp/bf16_scalar_boundary_reader.cpp').read_text()
    start='FORCE_INLINE uint64_t round_divide';end='FORCE_INLINE uint32_t scale_word'
    if source.count(start)!=1 or source.count(end)!=1:
        raise ValueError('qualified BF16 scalar helper boundary changed')
    helpers=start+source.split(start,1)[1].split(end,1)[0]
    phases=scalar_boundary_bits(tuple((op,value) for op,value,_ in operations)) if operations else ()
    from .tt_lang_attention_coefficients import score_tables
    tables = score_tables(phases) if exact_tables else {}
    helpers += ''.join(tables.values())
    def body(values):
        return '\n'.join('value=scale_score(value);' if op == 'mul' and bits in tables else
            f'value=narrow_bf16({"multiply_rne" if op=="mul" else "divide_rne"}(value<<16,0x{bits:08x}u));'
            for op,bits in values)
    return '\nnamespace {\n'+helpers+f'''
static inline uint32_t canonical_bf16_scalar_word(uint32_t value,bool backward) {{
    if (backward) {{ {body(reversed(phases))} }}
    else {{ {body(phases)} }}
    return value;
}}
static inline void canonical_bf16_scalar_tile(CircularBuffer& input,bool backward) {{
    input.wait_front(1);
    volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input.get_read_ptr());
    for (uint32_t i=0;i<512u;++i) {{
        const uint32_t pair=words[i];
        words[i]=canonical_bf16_scalar_word(pair&0xffffu,backward)|
            (canonical_bf16_scalar_word(pair>>16,backward)<<16);
    }}
}}
}} // namespace
'''


def _score_epilogue():
    return '''    // Distinct BF16 scalar -> Boolean WHERE -> BF16 softmax input.
    // Reader has completed all scalar phases BEFORE publishing mask5.
    cb_wait_front(3,1);cb_wait_front(5,1);
    compute_kernel_hw_startup(3,5,21);copy_tile_to_dst_init_short(3);
    tile_regs_acquire();copy_tile(3,0,0);
    copy_tile_to_dst_init_short_with_dt(3,5);copy_tile(5,0,1);
    fill_tile_init();fill_tile_bitcast(2,0xff7f0000u);
    where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
    tile_regs_commit();cb_reserve_back(21,1);tile_regs_wait();
    pack_reconfig_data_format(21);pack_tile(0,21);
    tile_regs_release();cb_push_back(21,1);cb_pop_front(3,1);cb_pop_front(5,1);
    cb_wait_front(21,1);compute_kernel_hw_startup(21,4);
    copy_tile_to_dst_init_short(21);tile_regs_acquire();copy_tile(21,0,0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);cb_pop_front(21,1);
}

'''


def _finite_floor_score_epilogue(retain_score):
    source = (ROOT/'cpp/two_axis_bf16_score_epilogue.cpp').read_text()
    addition, _ = source.split('    // The explicit BF16 pack above', 1)
    # Use the existing BF16 addition and pack. In adjoints CB23 replaces
    # its Boolean-mask epoch with the actual pre-maximum BF16 score.
    destination = 23 if retain_score else 21
    if retain_score:
        for old, new in (
            ('compute_kernel_hw_startup(3,5,21)', 'compute_kernel_hw_startup(3,5,23)'),
            ('cb_reserve_back(21,1)', 'cb_reserve_back(23,1)'),
            ('pack_reconfig_data_format(21)', 'pack_reconfig_data_format(23)'),
            ('pack_tile(0,21)', 'pack_tile(0,23)'),
            ('cb_push_back(21,1)', 'cb_push_back(23,1)'),
        ):
            addition = _once(addition, old, new)
    return addition + maximum_to_score(destination, retire=not retain_score)


def _finite_floor_reader(source, retain_score):
    if not retain_score:
        return source
    # CB23's producer changes from NoC to compute in both adjoints.
    for line in (
        '                retained_mask.reserve_back(1);\n',
        '                volatile tt_l1_ptr uint16_t* second=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(retained_mask.get_write_ptr());\n',
        '                    second[i]=bits;\n',
        '                retained_mask.push_back(1);\n',
    ):
        source = _once(source, line, '')
    return _once(source, 'mask(5),retained_mask(23),retained_key(22)', 'mask(5),retained_key(22)')


def _probability_function(phase):
    # BF16 softmax has a direct terminal pack; NO extra F32 pack/typecast.
    target=13 if phase=='forward' else 21
    name='probability_tile' if phase=='forward' else 'backward_probability'
    body=f'''void {name}() {{
    cb_wait_front(10,1);cb_wait_front(11,1);
    binary_op_init_common(10,11,{target});mul_bcast_cols_init_short(10,11);
    tile_regs_acquire();mul_tiles_bcast<BroadcastType::COL>(10,11,0,0,0);
    tile_regs_commit();cb_reserve_back({target},1);tile_regs_wait();
    pack_reconfig_data_format({target});pack_tile(0,{target});
    tile_regs_release();cb_push_back({target},1);cb_pop_front(10,1);
'''
    if phase!='forward':
        # Publish raw P to NoC13 ONLY after its exact copy to saved BF16 P12.
        # CB21 is retired before its later VJP or dK-terminal generation.
        body+='''    cb_wait_front(21,1);compute_kernel_hw_startup(21,12);
    copy_tile_to_dst_init_short(21);tile_regs_acquire();copy_tile(21,0,0);
    tile_regs_commit();cb_reserve_back(12,1);tile_regs_wait();
    pack_reconfig_data_format(12);pack_tile(0,12);
    tile_regs_release();cb_push_back(12,1);
'''
        if phase=='dkdv':
            body+='''    compute_kernel_hw_startup(21,13);copy_tile_to_dst_init_short(21);
    tile_regs_acquire();copy_tile(21,0,0);
    tile_regs_commit();cb_reserve_back(13,1);tile_regs_wait();
    pack_reconfig_data_format(13);pack_tile(0,13);
    tile_regs_release();cb_push_back(13,1);
'''
        body+='    cb_pop_front(21,1);\n'
    return body+'}\n\n'


def _score_gradient(finite_floor=False):
    body = '''void score_gradient() {
    // Literal compiled BF16 backward: BF16 SUM input, BF16 SUB and MUL
    // packs, THEN Boolean masked-fill derivative and reverse scalars.
    cb_wait_front(24,1);cb_wait_front(25,1);cb_wait_front(12,1);
    binary_op_init_common(24,25,20);sub_bcast_cols_init_short(24,25);
    tile_regs_acquire();sub_tiles_bcast_cols(24,25,0,0,0);
    tile_regs_commit();cb_reserve_back(20,1);tile_regs_wait();
    pack_reconfig_data_format(20);pack_tile(0,20);
    tile_regs_release();cb_push_back(20,1);cb_pop_front(24,1);
    cb_wait_front(20,1);binary_op_init_common(12,20,21);mul_tiles_init(12,20);
    tile_regs_acquire();mul_tiles(12,20,0,0,0);
    // The captured compiled BF16 VJP MUL rounds exact midpoint products
    // to nearest-even. Keep the FPU SUB/MUL instruction order; only retire
    // this product through explicit RNE, not the softmax or MMA PACKs.
    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();cb_reserve_back(21,1);tile_regs_wait();
    pack_reconfig_data_format(21);pack_tile(0,21);
    tile_regs_release();cb_push_back(21,1);cb_pop_front(20,1);cb_pop_front(12,1);
    cb_wait_front(21,1);cb_wait_front(23,1);compute_kernel_hw_startup(21,23,27);
    copy_tile_to_dst_init_short(21);tile_regs_acquire();copy_tile(21,0,0);
    copy_tile_to_dst_init_short_with_dt(21,23);copy_tile(23,0,1);
    fill_tile_init();fill_tile(2,0.f);where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);cb_pop_front(21,1);cb_pop_front(23,1);
}

'''
    if finite_floor:
        begin = body.index('    copy_tile_to_dst_init_short(21);')
        end = body.index('    tile_regs_commit();cb_reserve_back(27,1);', begin)
        body = body[:begin]+maximum_adjoint(21)+body[end:]
    return body


@dataclass(frozen=True)
class CanonicalBF16SoftmaxAttentionPlan:
    parent:object
    score_operations:tuple
    score_mask_operation:str='where'

    def __post_init__(self):
        if type(self.parent) not in (CanonicalDropoutAttentionPlan,CanonicalFlattenedMQAAttentionPlan):
            raise ValueError('BF16 softmax needs an explicit canonical probability parent')
        root=self.parent.parent if type(self.parent) is CanonicalFlattenedMQAAttentionPlan else self.parent
        if (type(root.parent) not in (CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan)
                or self.geometry.mask_fill!=torch.finfo(torch.bfloat16).min
                or not isinstance(self.score_operations,tuple)):
            raise ValueError('BF16 softmax needs its actual finite BF16 score context')
        if (self.score_mask_operation not in ('where','additive_maximum')
                or (self.score_mask_operation=='additive_maximum'
                    and type(self.parent) is not CanonicalDropoutAttentionPlan)):
            raise ValueError('finite-floor BF16 softmax requires the literal stochastic head owner')
        from ..runtime.dense_score_pipeline import DenseScoreScalarPhase
        for operation,scalar,dtype in self.score_operations:
            DenseScoreScalarPhase(operation,scalar,dtype)
            if dtype!=torch.bfloat16:raise ValueError('BF16 score phases must not be silently promoted')
        if self.score_operations:scalar_boundary_bits(tuple((o,s) for o,s,_ in self.score_operations))

    @property
    def phase(self):return self.parent.phase
    @property
    def geometry(self):return self.parent.geometry
    @property
    def vector_shape(self):return self.parent.vector_shape
    @property
    def kv_shape(self):return getattr(self.parent,'kv_shape',self.vector_shape)
    @property
    def statistics_shape(self):return self.parent.statistics_shape
    @property
    def qk_dtype(self):return torch.bfloat16
    @property
    def correction_dtype(self):return torch.bfloat16
    @property
    def arg_roles(self):return self.parent.arg_roles
    @property
    def cb_bytes(self):return sum(row['total_size'] for row in self.cbs())
    def cbs(self):
        rows=[dict(row) for row in self.parent.cbs()]
        if self.phase!='forward':
            # P, reduction output and subtract are actual BF16 tensors in
            # the unmodified compiled IR, not FP32 moreh intermediates.
            bf16={12,20,25}|({26} if self.phase=='row_correction' else set())
            for row in rows:
                if row['buffer_index'] in bf16:
                    row.update(data_format='BFloat16',page_size=2048,total_size=row['block_count']*2048)
        return rows

    def program(self):
        program=self.parent.program();program['cb_configs']=self.cbs();reader,compute,writer=program['kernels']
        source=reader['cpp_source']
        finite_floor=self.score_mask_operation=='additive_maximum'
        adjoint=self.phase in ('dq','dkdv')
        if not finite_floor:
            source=_once(source,'?0u:65407u;','?16256u:0u;')
        source=_scalar_helpers(self.score_operations)+source
        # Helpers need NoC types and the unchanged IEEE implementation first.
        start=source.index('\nnamespace {\nFORCE_INLINE uint64_t round_divide')
        finish=source.index('} // namespace\n',start)+len('} // namespace\n')
        helpers=source[start:finish];source=source[:start]+source[finish:]
        marker='void kernel_main() {'
        source=_once(source,marker,helpers+'\n'+marker)
        gradient_buffer=',canonical_score_gradient(27)' if self.phase in ('dq','dkdv') else ''
        source=_once(source,'    Noc noc(0);\n',
            '    Noc noc(0);\n    CircularBuffer canonical_score_words(3)'+gradient_buffer+';\n')
        source=_once(source,'                mask.push_back(1);',
            '                canonical_bf16_scalar_tile(canonical_score_words,false);\n                mask.push_back(1);')
        if self.phase in ('dq','dkdv'):
            marker=next(line for line in source.splitlines() if 'canonical_probability_tile_inplace(probability_dp,' in line)
            source=_once(source,marker,marker+'''
                canonical_bf16_scalar_tile(canonical_score_gradient,true);
                probability_product.reserve_back(1);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(probability_product.get_write_ptr())=0u;
                probability_product.push_back(1);''')
        if finite_floor:
            source=_finite_floor_reader(source, adjoint)
        reader['cpp_source']=source
        if self.phase in ('dq','dkdv'):
            lines=reader['cpp_source'].splitlines(keepends=True)
            changed=0
            for i,line in enumerate(lines):
                if 'const auto corrections=' in line or 'noc.async_read(corrections,' in line:
                    if line.count('4096')!=1:raise ValueError('BF16 correction INPUT page boundary changed')
                    lines[i]=line.replace('4096','2048');changed+=1
            if changed!=2:raise ValueError('BF16 correction reader ABI changed')
            reader['cpp_source']=''.join(lines)
        elif self.phase=='row_correction':
            if writer['cpp_source'].count('4096')!=2:
                raise ValueError('BF16 correction OUTPUT page boundary changed')
            writer['cpp_source']=writer['cpp_source'].replace('4096','2048')
        body=compute['cpp_source'];start=body.index('    // Actual whole-block contract:');end=body.index('template <PoolType kind',start)
        epilogue=_finite_floor_score_epilogue(adjoint) if finite_floor else _score_epilogue()
        body=body[:start]+epilogue+body[end:]
        name='probability_tile' if self.phase=='forward' else 'backward_probability'
        start=body.index('void '+name+'() {')
        end=body.index('void value_tile(' if self.phase=='forward' else 'void probability_gradient()',start)
        body=body[:start]+_probability_function(self.phase)+body[end:]
        if self.phase=='row_correction':
            start=body.index('void row_product() {');end=body.index('void score_gradient() {',start)
            segment=body[start:end]
            marker='    mul_binary_tile_init();mul_binary_tile(0,1,0);\n'
            segment=_once(segment,marker,marker+'''    // Actual TTNN BF16 elementwise MUL is RNE. A bare BF16 PACK
    // rounds midpoint products upward (captured369); do not conflate it
    // with the separate softmax/MMA terminal PACK numerical contract.
    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
''')
            body=body[:start]+segment+body[end:]
        if self.phase in ('dq','dkdv'):
            start=body.index('void score_gradient() {');end=body.index('template <uint32_t source,uint32_t output>',start)
            body=body[:start]+_score_gradient(finite_floor)+body[end:]
            body=_once(body,'                score_gradient();',
                '                score_gradient();cb_wait_front(18,1);cb_pop_front(18,1);')
        if finite_floor:
            body=('#include "api/compute/binary_max_min.h"\n'
                  '#include "api/compute/eltwise_unary/binop_with_scalar.h"\n'
                  '#include "api/compute/eltwise_binary_sfpu.h"\n'+body)
        compute['cpp_source']=body
        if self.phase!='forward':
            modes=compute['kernel_config']['unpack_to_dest_modes']
            for index in (12,20,25):modes[index]='Default'
            if self.phase=='row_correction':modes[26]='Default'
        return program

    def identity(self):
        return hashlib.sha256(json.dumps(dict(
            contract=('canonical_BF16_scalar_finite_floor_product_VJP_RNE_FPU_order_two_axis_v1'
                      if self.score_mask_operation=='additive_maximum'
                      else 'canonical_BF16_scalar_Boolean_product_VJP_RNE_FPU_order_two_axis_v5'),
            program=self.program(),score_operations=tuple((o,s,str(t)) for o,s,t in self.score_operations),
            parent=self.parent.identity(),implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()
