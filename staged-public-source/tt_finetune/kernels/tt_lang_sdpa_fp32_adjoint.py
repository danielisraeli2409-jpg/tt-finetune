"""Explicit experimental FP32 dP-U subtraction; no automatic public routing."""
import hashlib
from pathlib import Path
import re
from .tt_lang_sdpa_fp32_statistics import fp32_statistics_sdpa_program,_function,_replace
from .tt_lang_explicit_scale_sdpa import _cb,_BUDGET

_OVERRIDES=Path(__file__).with_name('cpp')/'sdpa_fp32_adjoint_overrides.hpp'

def fp32_adjoint_sdpa_program(plan,kind):
    artifact,provenance=fp32_statistics_sdpa_program(plan,kind)
    if kind=='fw':return artifact,provenance
    if kind=='q':
        # CB12 is ALSO a matmul operand during U reduction. Changing its
        # unpack mode to full FP32 makes that original MM produce zero U.
        # Retain it literally; duplicate the final DST U into independent
        # CB17 for the new A2D subtraction. No alias or reduction rewrite.
        artifact['cb_configs'].append(_cb(17,1,True))
        if sum(cb['total_size'] for cb in artifact['cb_configs'])>_BUDGET:
            raise ValueError('FP32 adjoint scratch exceeds PROGRAM L1 CB capacity')
        for kernel in artifact['kernels']:
            kernel['cpp_source']=re.sub(r'get_tensor_accessor_args_cta_offset<(\d+),15>',
                r'get_tensor_accessor_args_cta_offset<\1,16>',kernel['cpp_source'])
    helpers=_OVERRIDES.read_text()
    provenance['owned/kernels/cpp/'+_OVERRIDES.name]=hashlib.sha256(helpers.encode()).hexdigest()
    compute=artifact['kernels'][1]
    compute['cpp_source']=_replace(compute['cpp_source'],
        _function(compute['cpp_source'],'compute_grad_scores'),_function(helpers,'compute_grad_scores'))
    if kind=='q':
        source=compute['cpp_source']
        source=_replace(source,
            'cb_push_back(cb_u_scaler_output, onetile);\n\n    tile_regs_release();',
            '''cb_push_back(cb_u_scaler_output, onetile);
    cb_reserve_back(tt::CBIndex::c_17, onetile);
    pack_reconfig_data_format(tt::CBIndex::c_17);
    pack_tile(accum_register, tt::CBIndex::c_17);
    cb_push_back(tt::CBIndex::c_17, onetile);

    tile_regs_release();''')
        source=_replace(source,
            'compute_grad_scores(cb_grad_attn_weights, cb_attention_weights, cb_u_scalar_row, scaler_bits, cb_grad_scores);',
            'compute_grad_scores(cb_grad_attn_weights, cb_attention_weights, tt::CBIndex::c_17, scaler_bits, cb_grad_scores);')
        source=_replace(source,
            'cb_pop_front(cb_u_scalar_row, onetile);\n    cb_pop_front(cb_intermediates, num_of_interm_tiles);',
            'cb_pop_front(cb_u_scalar_row, onetile);\n    cb_pop_front(tt::CBIndex::c_17, onetile);\n    cb_pop_front(cb_intermediates, num_of_interm_tiles);')
        compute['cpp_source']=source
    # KV only reads the published U; it does not perform Q's reduction MM.
    dp,u=(10,17) if kind=='q' else (11,14)
    for index in (dp,u):compute['kernel_config']['unpack_to_dest_modes'][index]='Fp32'
    return artifact,provenance
