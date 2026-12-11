"""Generic last-use output planning for qualified binary and where semantics.

An eligible leading-singleton reshape may keep a fresh internal owner. Actual
backing ownership, alias ranges and generation freshness remain runtime gates.
"""
from collections import defaultdict
from pure_region_memory_schedule_5225 import graph,refs
from last_use_region_plan_5273 import rw
from last_use_output_reuse_5258 import POTENTIAL_VIEWS,FRESH_CANDIDATE_PRODUCERS

VIEWS=POTENTIAL_VIEWS|{'PadOp','RepeatOp'}

def ports(op):
    v=op['type']
    if op['type_type']=='EltwiseBinaryOp' and v['type'] in ('Multiply','Subtract'):
        if set(v)-{'lhs','rhs','out','type','output_dtype','memory_config'}:return None
        return v['type'],{'lhs':v['lhs'],'rhs':v['rhs']}
    if op['type_type']=='EltwiseTernaryWhereOp':
        if set(v)-{'first','second','third','out','memory_config'}:return None
        return 'Where',{k:v[k] for k in ('first','second','third')}
    return None

def eligible(root):
    _,frees,descs,initial,_=graph(root);public={r['global_id'] for r in root['outputs']}
    external=initial|{r['global_id'] for o in root['operations'] if o['type_type']=='LoadCachedOp' for r in o['type']['outputs']}
    producer={};uses=defaultdict(list);parent={g:g for g in descs}
    def find(g):
        if parent[g]!=g:parent[g]=find(parent[g])
        return parent[g]
    for i,op in enumerate(root['operations']):
        reads,writes=rw(op)
        for g in reads:uses[g].append(i)
        for g in writes:producer[g]=i
        if op['type_type'] in VIEWS:
            for a in reads:
                for b in writes:parent[find(b)]=find(a)
    groups=defaultdict(set)
    for g in descs:groups[find(g)].add(g)
    def strip(s):
        s=list(s)
        while s and s[0]==1:s.pop(0)
        return s
    def origin(g):
        if g not in producer:return None
        op=root['operations'][producer[g]]
        if op['type_type'] in FRESH_CANDIDATE_PRODUCERS:return [g]
        if op['type_type']!='ReshapeOp':return None
        value=op['type'];before,after=value['in'],value['out']
        if before['desc']['layout']!=after['desc']['layout']:return None
        if strip(before['desc']['shape'])!=strip(after['desc']['shape']):return None
        if strip(before['desc']['local_shape'])!=strip(after['desc']['local_shape']):return None
        path=origin(before['global_id']);return [g]+path if path else None
    accepted=[];refused=[]
    for index,op in enumerate(root['operations']):
        p=ports(op)
        if p is None:continue
        fn,inputs=p;output=op['type']['out']
        for port,operand in inputs.items():
            # Predicate aliasing is deliberately outside the qualified where scope.
            if fn=='Where' and port=='first':continue
            g=operand['global_id'];why=[]
            if operand['desc']!=output['desc']:why.append('DESTINATION_DESCRIPTOR_MUST_EQUAL_FULL_OUTPUT')
            if g in external|public:why.append('PUBLIC_OR_CACHED_OWNER')
            if uses[g][-1]!=index:why.append('FUTURE_NUMERICAL_USE')
            path=origin(g)
            if not path:why.append('NO_FRESH_POINTWISE_OR_LEADING_SINGLETON_VIEW_ANCESTOR')
            if g not in frees:why.append('NO_ORIGINAL_RETIREMENT')
            aliases=groups[find(g)]
            if aliases&(external|public):why.append('POTENTIAL_EXTERNAL_ALIAS')
            if any(a!=g and any(i>=index for i in uses[a]) for a in aliases):why.append('LATER_ALIAS_READER')
            md=operand['desc']['layout']['memory_desc']
            if md['data_type']!='BFloat16' or md['tile_shape']!={'x':32,'y':32} or md['memory_config']!=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'):
                why.append('INITIAL_BACKEND_REQUIRES_TILED_BF16_INTERLEAVED_DRAM')
            if any(r['desc']['layout']['memory_desc']['data_type']!='BFloat16' for r in inputs.values()):
                why.append('INPUT_DTYPE_OUTSIDE_COMPONENT_SCOPE')
            if why:refused.append(dict(operation=index,port=port,reasons=why));continue
            accepted.append(dict(operation=index,operation_type=fn,reusable_operand=port,
                old_value_global_id=g,new_value_global_id=output['global_id'],fresh_owner_path=path,
                physical_backing_generation_and_alias_checks_required=True))
    return dict(candidates=accepted,refused=refused)

def lower(root,choices):
    _,frees,descs,initial,_=graph(root);selection=dict(choices)
    if len(selection)!=len(choices) or not selection:raise ValueError('ONE_DESTINATION_PER_OPERATION')
    candidates={(x['operation'],x['reusable_operand']):x for x in eligible(root)['candidates']}
    if any((i,p) not in candidates for i,p in selection.items()):raise ValueError('UNPROVED_DPS_CHOICE')
    numerical_uses=defaultdict(list);all_uses=defaultdict(list)
    for i,op in enumerate(root['operations']):
        for g in rw(op)[0]:numerical_uses[g].append(i)
        for g in rw(op,include_retirement=True)[0]:all_uses[g].append(i)
    public={r['global_id'] for r in root['outputs']};storage={g:g for g in initial}
    generation=defaultdict(int);live=set(initial);stale=set();mutations={}
    for i,op in enumerate(root['operations']):
        if op['type_type']=='DeallocateOp':live.remove(op['type']['in']['global_id']);continue
        reads,writes=rw(op)
        if reads&stale:raise ValueError('READ_OF_OVERWRITTEN_GENERATION')
        if i in selection:
            fn,inputs=ports(op);old=inputs[selection[i]]['global_id'];out=op['type']['out']['global_id'];source=storage[old]
            if any(storage[g]==source for g in reads-{old}):raise ValueError('OTHER_OPERAND_ALIAS')
            if any(storage[g]==source and (g in public|initial or any(n>=i for n in numerical_uses[g])) for g in live-{old}):
                raise ValueError('LATER_COMPOSED_ALIAS_READER')
            generation[source]+=1;storage[out]=source;stale.add(old)
            mutations[i]=dict(kind='pointwise',operation=i,operation_type=fn,
                input_ports={k:v['global_id'] for k,v in inputs.items()},reusable_operand=selection[i],
                old_value_global_id=old,out=out,expected_shape=op['type']['out']['desc']['shape'],
                output_dtype=op['type']['out']['desc']['layout']['memory_desc']['data_type'],
                memory_config=op['type']['memory_config'],composed_storage_origin=source,
                new_storage_generation=generation[source],fresh_owner_path=candidates[i,selection[i]]['fresh_owner_path'])
        else:
            for g in writes:storage[g]=storage[next(iter(reads))] if op['type_type'] in VIEWS and len(reads)==1 else g
        live.update(writes)
    actions=[];start=0
    for i in sorted(selection):
        if start<i:actions.append(dict(kind='literal',begin=start,end=i))
        actions.append(mutations[i]);start=i+1
    if start<len(root['operations']):actions.append(dict(kind='literal',begin=start,end=len(root['operations'])))
    fragment=0
    for a in actions:
        if a['kind']!='literal':continue
        created=set();inputs=set()
        for op in root['operations'][a['begin']:a['end']]:
            reads,writes=rw(op,include_retirement=True);inputs|=reads-created;created|=writes
        outputs={g for g in created if g in public or any(i>=a['end'] for i in all_uses[g])}
        a.update(fragment=fragment,operation_indices=list(range(a['begin'],a['end'])),
            inputs=sorted(inputs),outputs=sorted(outputs),
            release_after=[g for g in sorted(inputs) if a['begin']<=frees.get(g,-1)<a['end']])
        fragment+=1
    expanded=[];available=set(initial)
    for a in actions:
        if a['kind']=='literal':
            expanded.extend(a['operation_indices'])
            if not set(a['inputs'])<=available:raise ValueError('MISSING_FRAGMENT_INPUT')
            available.update(a['outputs']);available.difference_update(a['release_after'])
        else:
            expanded.append(a['operation'])
            if not set(a['input_ports'].values())<=available:raise ValueError('MISSING_DPS_INPUT')
            available.add(a['out'])
    assert expanded==list(range(len(root['operations'])))
    if not public<=available:raise ValueError('MISSING_PUBLIC_OUTPUT')
    return dict(schema='experimental_literal_regions_and_pointwise_output_v2',
        inputs=[r['global_id'] for r in root['inputs']],outputs=[r['global_id'] for r in root['outputs']],
        actions=actions,descriptors={str(g):r for g,r in descs.items()},
        all_original_operation_indices_exactly_once=True,
        original_arithmetic_operand_order_and_reduction_nodes_UNCHANGED=True,
        original_nonforced_retirement_order_UNCHANGED=True,
        new_runtime_wrapper_per_mutating_value_required=True,model_name_dispatch=False,
        physical_or_numerical_or_speedup_acceptance=False)

def select(root):
    choices={}
    for c in eligible(root)['candidates']:
        key=c['operation'];old=choices.get(key)
        if old is None or len(c['fresh_owner_path'])<len(old['fresh_owner_path']):choices[key]=c
    return [(i,c['reusable_operand']) for i,c in sorted(choices.items())]
