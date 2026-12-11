"""Skip unchanged publication pages only for actual identical device storage.

All copied/cleared BF16 words, NoC barriers, CBs and the distinct-output path
remain literal. Padding is still explicitly cleared even for arbitrary prior
state. This experimental transform is geometry-driven and opt-in only.
"""
from contextlib import contextmanager

from tt_finetune.kernels import tt_lang_batched_nll_words as original

original_program = original.BatchedNLLWordsPlan.program


def program(plan):
    value = original_program(plan)
    if plan.direction != 'publish' or plan.first:
        return value
    assert plan.sequence_length % 32 == 0
    assert value['num_tensors'] == 3 and len(value['kernels']) == 1
    reader = value['kernels'][0]['cpp_source']
    before = '        if(page>=kPages)continue;\n'
    assert reader.count(before) == 1
    # S is tiled, so each output tile belongs to exactly one batch item.
    # A causal-tail row or padded vocabulary column still needs zeroing.
    after = before + '''        if(get_common_arg_val<uint32_t>(1)==get_common_arg_val<uint32_t>(2)){
            const uint32_t token0=((page/kColumns)*32u)%kS;
            const uint32_t batch=((page/kColumns)*32u)/kS;
            const uint32_t compact0=batch*(kS-1u)+token0;
            const uint32_t active=token0+32u<kS?32u:kS-1u-token0;
            const bool writes_chunk=compact0<@END@u && compact0+active>@BEGIN@u;
            const bool clears_causal_tail=token0+32u==kS;
            const bool clears_vocabulary_tail=kVocabulary%32u && page%kColumns+1u==kColumns;
            if(!writes_chunk && !clears_causal_tail && !clears_vocabulary_tail)continue;
        }
'''.replace('@BEGIN@', str(plan.begin)).replace('@END@', str(plan.begin+plan.rows))
    value['kernels'][0]['cpp_source'] = reader.replace(before, after)
    assert value['kernels'][0]['cpp_source'].replace(after, before) == reader
    return value


@contextmanager
def install():
    assert original.BatchedNLLWordsPlan.program is original_program
    original.build_batched_nll_words.cache_clear()
    original.BatchedNLLWordsPlan.program = program
    try:
        yield
    finally:
        original.BatchedNLLWordsPlan.program = original_program
        original.build_batched_nll_words.cache_clear()
