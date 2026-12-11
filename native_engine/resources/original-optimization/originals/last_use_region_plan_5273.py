"""Literal-region/DPS lowering with composed value generations.

This is a prelaunch compiler recipe, never an admission or physical alias proof.
Every original numerical operation executes once, with the same operand order.
"""
from collections import defaultdict
from last_use_output_reuse_5258 import candidates,POTENTIAL_VIEWS
from pure_region_memory_schedule_5225 import graph,refs

def rw(op, *, include_retirement=False):
    v=op['type']
    if op['type_type']=='DeallocateOp':
        return ({v['in']['global_id']} if include_retirement else set()),set()
    return ({r['global_id'] for k,x in v.items() if k not in ('out','outputs') for r in refs(x)},
            {r['global_id'] for r in refs(v.get('out',v.get('outputs',[])))})

def lower(root,choices):
    nodes,frees,descriptors,initial,cached=graph(root)
    selected=dict(choices)
    if len(selected)!=len(choices) or not selected:
        raise ValueError('ONE_DESTINATION_PER_SELECTED_OPERATION_REQUIRED')
    eligible={(x['operation'],x['reusable_operand']):x for x in candidates(root)['candidates']}
    for i,port in selected.items():
        if (i,port) not in eligible:raise ValueError('UNPROVED_LAST_USE_SELECTION')
        if eligible[i,port]['identical_input_output_descriptor']['layout']['memory_desc']['tile_shape']!={'x':32,'y':32}:
            raise ValueError('SDK_DESTINATION_SCOPE_REQUIRES32X32_TILE')
    uses=defaultdict(list);producer={}
    all_uses=defaultdict(list)
    for i,op in enumerate(root['operations']):
        reads,writes=rw(op)
        for g in reads:uses[g].append(i)
        for g in rw(op,include_retirement=True)[0]:all_uses[g].append(i)
        for g in writes:producer[g]=i
    public={r['global_id'] for r in root['outputs']}
    storage={g:g for g in initial};generation=defaultdict(int)
    stale=set();live=set(initial);actions=[];mutations=[]
    for i,op in enumerate(root['operations']):
        reads,writes=rw(op)
        if op['type_type']=='DeallocateOp':
            live.remove(op['type']['in']['global_id']);continue
        if reads&stale:raise ValueError('READ_OF_OVERWRITTEN_VALUE_GENERATION')
        if i in selected:
            v=op['type'];port=selected[i];old=v[port]['global_id'];out=v['out']['global_id']
            source=storage[old]
            if any(storage[g]==source for g in reads-{old}):
                raise ValueError('COMPOSED_OTHER_OPERAND_ALIAS')
            later={g for g in live-{old} if storage[g]==source and
                   (any(n>=i for n in uses[g]) or g in public or g in initial)}
            if later:raise ValueError('COMPOSED_ALIAS_HAS_LATER_READER')
            generation[source]+=1;storage[out]=source;stale.add(old)
            mutations.append(dict(operation=i,reusable_operand=port,
                old_value_global_id=old,new_value_global_id=out,
                composed_storage_origin=source,new_storage_generation=generation[source],
                lhs=v['lhs']['global_id'],rhs=v['rhs']['global_id'],out=out,
                output_dtype=v['output_dtype'],memory_config=v['memory_config'],
                expected_shape=v['out']['desc']['shape'],
                original_operation=op,
                physical_overlap_and_fresh_owner_check_required=True))
        else:
            for g in writes:
                storage[g]=storage[next(iter(reads))] if op['type_type'] in POTENTIAL_VIEWS and len(reads)==1 else g
        live.update(writes)
    start=0
    for i in sorted(selected):
        if start<i:actions.append(dict(kind='literal',begin=start,end=i))
        actions.append(dict(kind='multiply',**next(x for x in mutations if x['operation']==i)))
        start=i+1
    if start<len(root['operations']):actions.append(dict(kind='literal',begin=start,end=len(root['operations'])))
    first_extra=None;fragment=0
    for action in actions:
        if action['kind']!='literal':continue
        begin,end=action['begin'],action['end'];created=set();inputs=set()
        for op in root['operations'][begin:end]:
            reads,writes=rw(op,include_retirement=True)
            inputs|=reads-created;created|=writes
        outputs={g for g in created if g in public or any(i>=end for i in all_uses[g])}
        action.update(fragment=fragment,operation_indices=list(range(begin,end)),
            inputs=sorted(inputs),outputs=sorted(outputs),
            release_after=[g for g in sorted(inputs) if begin<=frees.get(g,-1)<end])
        fragment+=1
    expanded=[]
    for a in actions:
        expanded.extend(a['operation_indices'] if a['kind']=='literal' else [a['operation']])
    assert expanded==list(range(len(root['operations'])))
    # Validate actual region interfaces without assuming all live tensors are outputs.
    available=set(initial)
    for a in actions:
        if a['kind']=='literal':
            if not set(a['inputs'])<=available:raise ValueError('MISSING_FRAGMENT_INPUT')
            available.update(a['outputs']);available.difference_update(a['release_after'])
        else:
            if {a['lhs'],a['rhs']}-available:raise ValueError('MISSING_MULTIPLY_INPUT')
            available.add(a['out'])
    if not public<=available:raise ValueError('MISSING_PUBLIC_OUTPUT')
    return dict(schema='experimental_literal_regions_and_explicit_output_v1',
        inputs=[r['global_id'] for r in root['inputs']],outputs=[r['global_id'] for r in root['outputs']],
        actions=actions,descriptors={str(g):r for g,r in descriptors.items()},
        all_original_operation_indices_exactly_once=True,
        original_arithmetic_operand_order_and_reduction_nodes_UNCHANGED=True,
        original_nonforced_retirement_order_UNCHANGED=True,
        new_runtime_wrapper_per_mutating_value_required=True,
        prelaunch_construction_only_no_after_launch_HOST_work=True,
        model_name_dispatch=False,physical_or_numerical_or_speedup_acceptance=False)
