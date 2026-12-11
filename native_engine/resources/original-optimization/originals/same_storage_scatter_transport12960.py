"""Elide identity page transport only after actual source/destination equality.

No allocation or alias permission changes. Nonidentical addresses, changed
rows, dropped labels, physical padding and vocabulary tails use original code.
"""
from zero_slice_scatter_fastpath12881 import transform as inspect_geometry


def transform(reader):
    selection = inspect_geometry(reader)
    if selection is None:
        return None
    _, proof = selection
    if proof['mode'] != 'UNCHANGED_PREVIOUS_PAGE':
        return None
    begin, end = proof['source_interval']
    anchor = '        if(page>=kPages)continue;'
    assert reader.count(anchor) == 1
    # The addresses are the actual arguments used by the unchanged original
    # TensorAccessors, not inferred from matching shapes or logical labels.
    for literal in [
        'get_tensor_accessor_args_cta_offset<1,3>(),0>(),get_common_arg_val<uint32_t>(1),2048)',
        'get_tensor_accessor_args_cta_offset<2,3>(),0>(),get_common_arg_val<uint32_t>(2),2048)',
    ]:
        assert literal in reader
    fast = '''
        const uint32_t identity_first12960=(page/kColumns)*32u;
        const uint32_t identity_last12960=identity_first12960+31u;
        const uint32_t identity_lo12960=(identity_first12960/kS)*(kS-1u)+identity_first12960%kS;
        const uint32_t identity_hi12960=(identity_last12960/kS)*(kS-1u)+identity_last12960%kS;
        if(get_common_arg_val<uint32_t>(1)==get_common_arg_val<uint32_t>(2) &&
           identity_last12960<kOutputRows && identity_first12960/kS==identity_last12960/kS &&
           identity_last12960%kS<kS-1u && (page%kColumns)*32u+31u<kVocabulary &&
           (identity_hi12960<@BEGIN@u || identity_lo12960>=@END@u)){
            // Original operation is a byte identity on this same physical
            // page. No pending transfer was issued; no barrier is removed.
            continue;
        }
'''.replace('@BEGIN@', str(begin)).replace('@END@', str(end))
    proof.update(actual_address_equality_required=True,
                 different_addresses_keep_original_code=True,
                 no_new_alias_or_readonly_credit=True,
                 original_owner_and_completion_schedule_unchanged=True)
    return reader.replace(anchor, anchor + fast), proof
