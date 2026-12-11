"""Plan explicit owning tokens for internal borrowed reshape destinations.

Only ownership is extended to the last potential alias retirement. Tokens are
never numerical ports after their original value has been retired/overwritten.
"""
from collections import defaultdict
from pointwise_DPS_lifetimes_5312 import lower as prior_lower,eligible,select
from pointwise_DPS_plan_5299 import VIEWS
from last_use_region_plan_5273 import rw
from pure_region_memory_schedule_5225 import graph

def lower(root,choices):
    result=prior_lower(root,choices)
    mutations={a['operation']:a for a in result['actions'] if a['kind']=='pointwise'}
    _,frees,_,initial,_=graph(root);storage={g:g for g in initial};producer={};uses=defaultdict(list)
    for i,op in enumerate(root['operations']):
        reads,writes=rw(op)
        for g in reads:uses[g].append(i)
        for g in writes:producer[g]=i
        if i in mutations:
            a=mutations[i];origin=storage[a['old_value_global_id']]
            assert origin==a['composed_storage_origin'];storage[a['out']]=origin
            a['owner_root']=origin
        else:
            for g in writes:storage[g]=storage[next(iter(reads))] if op['type_type'] in VIEWS and len(reads)==1 else g
    required={a['owner_root'] for a in mutations.values() if len(a['fresh_owner_path'])>1}
    public={r['global_id'] for r in root['outputs']};tokens=[]
    for origin in sorted(required):
        aliases={g for g,v in storage.items() if v==origin}
        if aliases&public:raise ValueError('BORROWED_OWNER_TRANSFER_TO_PUBLIC_OUTPUT_NOT_QUALIFIED')
        last=max([*[(max(uses[g]) if uses[g] else producer.get(g,0)) for g in aliases],
                  *[frees[g] for g in aliases if g in frees]])
        definition=producer[origin]
        created=[a for a in result['actions'] if a['kind']=='literal' and a['begin']<=definition<a['end']]
        assert len(created)==1
        # Exact retirement cuts guarantee the origin exists at this interface.
        assert origin in created[0]['outputs'],'OWNING_ORIGIN_MUST_BE_EXPORTED_BEFORE_ITS_FREE'
        release=[a for a in result['actions'] if a['kind']=='literal' and a['begin']<=last<a['end']]
        assert len(release)==1 and release[0]['end']-1==last
        release[0].setdefault('release_owner_roots',[]).append(origin)
        tokens.append(dict(owner_root=origin,definition_operation=definition,last_alias_operation=last,
            potential_alias_value_ids=sorted(aliases),numerical_use_of_token_forbidden=True,
            actual_owning_buffer_and_equal_physical_view_extent_required=True))
    result.update(schema='experimental_pointwise_output_with_owned_view_tokens_v4',owner_tokens=tokens,
        extra_DEVICE_allocations_for_tokens=0,owner_tokens_are_original_runtime_handle_copies=True,
        no_borrowed_owner_transfer_to_public_outputs=True)
    return result
