"""Dispatch only changed/zero-padding pages when prior/output storage aliases.

Keep the original per-page word mapping and all distinct-output behavior.
The schedule is derived only from B/S/V and the compact causal row interval.
"""
from contextlib import contextmanager
from tt_finetune.kernels import tt_lang_batched_nll_words as original

original_program = original.BatchedNLLWordsPlan.program


def row_intervals(plan):
    assert plan.direction == 'publish' and not plan.first
    assert plan.sequence_length % 32 == 0
    s = plan.sequence_length
    intervals = []
    for batch in range(plan.batch_size):
        base = batch*(s-1)
        lo, hi = max(plan.begin, base), min(plan.begin+plan.rows, base+s-1)
        if lo < hi:
            intervals.append((batch*(s//32)+(lo-base)//32,
                              batch*(s//32)+(hi-base+31)//32))
        intervals.append(((batch+1)*(s//32)-1, (batch+1)*(s//32)))
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def program(plan):
    value = original_program(plan)
    if plan.direction != 'publish' or plan.first:
        return value
    intervals = row_intervals(plan)
    columns = (plan.vocabulary_size+31)//32
    total_tiles = plan.batch_size*(plan.sequence_length//32)
    full_pages = sum(hi-lo for lo, hi in intervals)*columns
    padding_work = total_tiles if plan.vocabulary_size % 32 else 0
    alias_work = full_pages+padding_work
    bounds = ','.join(f'{lo}u,{hi}u' for lo, hi in intervals)
    reader = value['kernels'][0]['cpp_source']
    before = '''    for(uint32_t local=0;local<kPerCore;++local){
        const uint32_t page=node*kPerCore+local;
        if(page>=kPages)continue;
'''
    after = f'''    const bool same_storage=get_common_arg_val<uint32_t>(1)==get_common_arg_val<uint32_t>(2);
    constexpr uint32_t bounds[]={{ {bounds} }};
    constexpr uint32_t kIntervals={len(intervals)}u,kAliasFullPages={full_pages}u,kAliasWork={alias_work}u;
    const uint32_t work_per_core=same_storage?{(alias_work+109)//110}u:kPerCore;
    for(uint32_t local=0;local<work_per_core;++local){{
        uint32_t page=node*work_per_core+local;
        if(same_storage){{
            if(page>=kAliasWork)continue;
            if(page<kAliasFullPages){{
                uint32_t offset=page;
                for(uint32_t interval=0;interval<kIntervals;++interval){{
                    const uint32_t count=(bounds[interval*2u+1u]-bounds[interval*2u])*kColumns;
                    if(offset<count){{page=bounds[interval*2u]*kColumns+offset;break;}}
                    offset-=count;
                }}
            }}else{{
                const uint32_t row_tile=page-kAliasFullPages;
                bool already_selected=false;
                for(uint32_t interval=0;interval<kIntervals;++interval)
                    already_selected=already_selected||(row_tile>=bounds[interval*2u]&&row_tile<bounds[interval*2u+1u]);
                if(already_selected)continue;
                page=row_tile*kColumns+kColumns-1u;
            }}
        }}else if(page>=kPages)continue;
'''
    assert reader.count(before) == 1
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
