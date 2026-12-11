"""Keep last-use physical ownership cuts at original nonforced retirements.

Returned fragment inputs must not be retained until later numerical work in
that fragment. End a literal region at every original retirement, so the
coordinator drops its internal handle before the next numerical operation.
Public root inputs and cached backing retain their existing external owners.
"""
from collections import defaultdict
from pointwise_DPS_plan_5299 import eligible,select,lower as parent_lower
from last_use_region_plan_5273 import rw
from pure_region_memory_schedule_5225 import graph

def lower(root,choices):
    result=parent_lower(root,choices)
    mutation={a['operation']:a for a in result['actions'] if a['kind']=='pointwise'}
    actions=[];start=0
    for i,op in enumerate(root['operations']):
        if i in mutation:
            if start<i:actions.append(dict(kind='literal',begin=start,end=i))
            actions.append(mutation[i]);start=i+1
        elif op['type_type']=='DeallocateOp':
            actions.append(dict(kind='literal',begin=start,end=i+1));start=i+1
    if start<len(root['operations']):actions.append(dict(kind='literal',begin=start,end=len(root['operations'])))
    _,frees,_,initial,_=graph(root);public={r['global_id'] for r in root['outputs']}
    all_uses=defaultdict(list)
    for i,op in enumerate(root['operations']):
        for g in rw(op,include_retirement=True)[0]:all_uses[g].append(i)
    fragment=0;available=set(initial);expanded=[]
    for a in actions:
        if a['kind']=='pointwise':
            expanded.append(a['operation'])
            assert set(a['input_ports'].values())<=available
            available.add(a['out']);continue
        created=set();inputs=set()
        for op in root['operations'][a['begin']:a['end']]:
            reads,writes=rw(op,include_retirement=True);inputs|=reads-created;created|=writes
        outputs={g for g in created if g in public or any(i>=a['end'] for i in all_uses[g])}
        released=[g for g in sorted(inputs) if a['begin']<=frees.get(g,-1)<a['end']]
        assert all(frees[g]==a['end']-1 for g in released)
        assert set(inputs)<=available
        a.update(fragment=fragment,operation_indices=list(range(a['begin'],a['end'])),
            inputs=sorted(inputs),outputs=sorted(outputs),release_after=released,
            retirement_is_the_last_operation_in_region=bool(released))
        expanded.extend(a['operation_indices']);available.update(outputs);available.difference_update(released);fragment+=1
    assert expanded==list(range(len(root['operations']))) and public<=available
    result.update(schema='experimental_pointwise_output_and_exact_retirement_v3',actions=actions,
        no_internal_fragment_input_kept_past_its_original_free_before_later_math=True,
        external_root_and_cached_owners_remain_protected=True,
        actual_owning_generation_retirement_and_peak_require_DEVICE_evidence=True)
    return result
