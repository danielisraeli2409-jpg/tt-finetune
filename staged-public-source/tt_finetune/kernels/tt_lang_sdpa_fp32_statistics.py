"""Experimental stable-statistics descriptor, never automatic model routing.

Separate bounded FP32 score scratch avoids artifact-v3 same-format alias
collapse. Existing QK/PV matmul operand formats and scaling remain unchanged.
Maxima, score copy, exp sums and LSE broadcast use full FP32 statistics.
Finite output alone is NOT numerical, family or public-lifecycle acceptance.
"""
import hashlib
from pathlib import Path
import re

from .tt_lang_explicit_scale_sdpa import (
    ExplicitScaleSDPAPlan, _BUDGET, _cb, explicit_scale_sdpa_program)

_OVERRIDES=Path(__file__).with_name('cpp')/'sdpa_fp32_statistics_overrides.hpp'
_PRECISION='fp32-statistics-separate-scratch-v1'


def _function(source,name):
    pattern=r'(?:template <[^\n]*>\n)?void '+re.escape(name)+r'\('
    matches=list(re.finditer(pattern,source))
    if len(matches)!=1:
        raise RuntimeError(f'SDPA function ABI changed: {name} ({len(matches)})')
    start=matches[0].start()
    brace=source.index('{',matches[0].end())
    depth=0
    # Ignore comments/literals rather than mistaking explanatory braces for
    # C++ structure. Only one complete matching function is transformed.
    tokens=re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}]')
    for token in tokens.finditer(source,brace):
        if token.group()=='{': depth+=1
        elif token.group()=='}':
            depth-=1
            if depth==0: return source[start:token.end()]
    raise RuntimeError(f'SDPA function braces changed: {name}')


def _replace(source,old,new,count=1):
    actual=source.count(old)
    if actual!=count:
        raise RuntimeError(f'SDPA source ABI changed ({actual} != {count}): {old[:96]}')
    return source.replace(old,new)


def fp32_statistics_sdpa_program(plan,kind):
    if not isinstance(plan,ExplicitScaleSDPAPlan):
        raise ValueError('FP32 statistics requires the existing explicit-scale geometry plan')
    artifact,provenance=explicit_scale_sdpa_program(plan,kind)
    helpers=_OVERRIDES.read_text()
    provenance['owned/kernels/cpp/'+_OVERRIDES.name]=hashlib.sha256(helpers.encode()).hexdigest()
    compute=artifact['kernels'][1]
    source=compute['cpp_source']
    modes=compute['kernel_config']['unpack_to_dest_modes']
    if kind=='fw':
        chunk=next(n for n in (4,2,1) if (plan.sequence//32)%n==0)
        cbs=artifact['cb_configs']
        for index in (8,9): cbs[index]=_cb(index,1,True)
        cbs.append(_cb(17,chunk,True))
        if sum(cb['total_size'] for cb in cbs)>_BUDGET:
            raise ValueError('FP32 statistics scratch exceeds PROGRAM L1 CB capacity')
        # Original descriptor/SDK paths retain literal CB count16. This new
        # bank makes count17, NOT highest hardware ID+1 (there is a CB16 hole).
        for kernel in artifact['kernels']:
            kernel['cpp_source']=re.sub(r'get_tensor_accessor_args_cta_offset<(\d+),16>',
                r'get_tensor_accessor_args_cta_offset<\1,17>',kernel['cpp_source'])
        source=artifact['kernels'][1]['cpp_source']
        for name in ('update_cur_row_max_value','apply_exp_inplace_and_find_exp_sum',
                     'update_exp_max_diff','update_cur_exp_sum_inplace','init_unary_bcast_col'):
            source=_replace(source,_function(source,name),_function(helpers,name))
        source=('#include <cstdint>\n#include "api/compute/copy_dest_values.h"\n'
                'void init_unary_bcast_col(uint32_t cb_col_vec);\n'+source)
        # The score scratch receives the SAME freshly accumulated DST values,
        # before release, plus the SAME causal packer stamp. No BF16/Tf32 copy.
        source=_replace(source,
            'cb_reserve_back(cb_attention_weights, Sk_chunk_t);\n        for (uint32_t n = 0; n < Sk_chunk_t; ++n) {\n            pack_tile(n, cb_attention_weights);\n        }\n        cb_push_back(cb_attention_weights, Sk_chunk_t);',
            '''cb_reserve_back(cb_attention_weights, Sk_chunk_t);
        cb_reserve_back(tt::CBIndex::c_17, Sk_chunk_t);
        for (uint32_t n = 0; n < Sk_chunk_t; ++n) {
            pack_reconfig_data_format(cb_attention_weights);
            pack_tile(n, cb_attention_weights);
            pack_reconfig_data_format(tt::CBIndex::c_17);
            pack_tile(n, tt::CBIndex::c_17);
        }
        pack_reconfig_data_format(cb_attention_weights);
        cb_push_back(cb_attention_weights, Sk_chunk_t);
        cb_push_back(tt::CBIndex::c_17, Sk_chunk_t);''')
        source=_replace(source,
            'cb_reserve_back(cb_attention_weights, Sk_chunk_t);\n\n            // Unpacker',
            '''cb_reserve_back(cb_attention_weights, Sk_chunk_t);
            cb_wait_front(tt::CBIndex::c_17, Sk_chunk_t);
            cb_pop_front(tt::CBIndex::c_17, Sk_chunk_t);
            cb_reserve_back(tt::CBIndex::c_17, Sk_chunk_t);

            // Unpacker''')
        source=_replace(source,
            'pack_tile</* out_of_order */ true>(/* dst */ 0, cb_attention_weights, /* offset */ n);',
            '''pack_reconfig_data_format(cb_attention_weights);
                pack_tile</* out_of_order */ true>(/* dst */ 0, cb_attention_weights, /* offset */ n);
                pack_reconfig_data_format(tt::CBIndex::c_17);
                pack_tile</* out_of_order */ true>(/* dst */ 0, tt::CBIndex::c_17, /* offset */ n);
                pack_reconfig_data_format(cb_attention_weights);''')
        source=_replace(source,'cb_push_back(cb_attention_weights, Sk_chunk_t);\n        }\n#else',
            'cb_push_back(cb_attention_weights, Sk_chunk_t);\n            cb_push_back(tt::CBIndex::c_17, Sk_chunk_t);\n        }\n#else')
        source=_replace(source,
            'update_cur_row_max_value<PoolType::MAX, ReduceDim::REDUCE_ROW, Sk_chunk_t>(\n            cb_attention_weights,',
            'update_cur_row_max_value<PoolType::MAX, ReduceDim::REDUCE_ROW, Sk_chunk_t>(\n            tt::CBIndex::c_17,')
        source=_replace(source,
            'row_reduce_tile_inplace<cb_reduction_scaler, cb_matmul_reduce>(alias_cb_prev_sum_exp);',
            '// FP32 SFPU already reduced each probability row exactly once.')
        for index in (8,9,10,11,12,13,14,17): modes[index]='Fp32'
    else:
        source=_replace(source,_function(source,'apply_softmax_statistics_on_dst'),
            _function(helpers,'apply_softmax_statistics_on_dst'))
        source=_replace(source,'apply_softmax_statistics_on_dst(matmul_accum_reg, cb_intermediates);',
            'apply_softmax_statistics_on_dst(matmul_accum_reg, cb_intermediates, cb_attention_weights);')
        modes[6]='Fp32'
    compute['cpp_source']=source
    return artifact,provenance
