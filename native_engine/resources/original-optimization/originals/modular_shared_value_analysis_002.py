"""Exact typed value numbering across module ports; no arithmetic rewriting.

Unrecognized owners never become pure simply because their shapes agree.
All float attributes are compared as IEEE words, including signed zero.
"""
import collections,copy,hashlib,json,math,struct

PURE={
 'ToLayoutOp':('in',),'SliceOp':('in',),'ReshapeOp':('in',),
 'MatmulOp':('a','b'),'ReductionOp':('in',),
 'EltwiseBinaryOp':('lhs','rhs'),'EltwiseUnaryOp':('in',),
 'EltwiseTernaryWhereOp':('first','second','third'),'RepeatOp':('in',),
}
def stable(x):
    if isinstance(x,float):
        assert math.isfinite(x),'NONFINITE_ATTRIBUTE_NEEDS_RAW_SCHEMA_COMPARISON'
        return ('float64',struct.pack('<d',x).hex())
    if isinstance(x,dict):return tuple((k,stable(v)) for k,v in sorted(x.items()))
    if isinstance(x,list):return tuple(map(stable,x))
    return (type(x).__name__,x)
def digest(x):return hashlib.sha256(repr(x).encode()).hexdigest()
def pure_graph(program,bound_inputs):
    assert len(program['inputs'])==len(bound_inputs)
    value={r['global_id']:('port',cell,stable(r['desc'])) for r,cell in zip(program['inputs'],bound_inputs,strict=True)}
    definitions={};by_signature={};dependencies={};op_outputs={};refs={r['global_id']:r for r in program['inputs']}
    for i,op in enumerate(program['operations']):
        kind=op['type_type'];p=op['type']
        if kind=='DeallocateOp':continue
        if kind=='LoadCachedOp':
            assert not p['inputs'],'DYNAMIC_CONSTANT_CACHE_NOT_ELIGIBLE'
            for n,out in enumerate(p['outputs']):
                gid=out['global_id'];sig=('immutable_const',p['program_hash'],n,stable(out['desc']))
                value[gid]=sig;definitions[gid]=i;dependencies[gid]=[];refs[gid]=out;by_signature[digest(sig)]=gid
            op_outputs[i]=[r['global_id'] for r in p['outputs']];continue
        if kind not in PURE:continue
        ports=PURE[kind]
        if any(k not in p or p[k]['global_id'] not in value for k in ports):continue
        assert 'out' in p
        attrs={k:v for k,v in p.items() if k not in (*ports,'out')}
        gid=p['out']['global_id'];deps=[p[k]['global_id'] for k in ports]
        sig=(kind,tuple(value[k] for k in deps),stable(attrs),stable(p['out']['desc']))
        value[gid]=sig;definitions[gid]=i;dependencies[gid]=deps;refs[gid]=p['out'];op_outputs[i]=[gid];by_signature[digest(sig)]=gid
    return dict(value=value,definitions=definitions,by_signature=by_signature,dependencies=dependencies,op_outputs=op_outputs,refs=refs)

def tensor_ids(x):
    if isinstance(x,dict):
        if 'global_id' in x and 'desc' in x:return [x['global_id']]
        return [n for v in x.values() for n in tensor_ids(v)]
    if isinstance(x,list):return [n for v in x for n in tensor_ids(v)]
    return []

def plan(producer,consumer,producer_inputs,consumer_inputs):
    a=pure_graph(producer,producer_inputs);b=pure_graph(consumer,consumer_inputs)
    common={gid:a['by_signature'][digest(sig)] for gid,sig in b['value'].items()
        if gid in b['definitions'] and digest(sig) in a['by_signature']}
    if not common:return None
    matched_ops={b['definitions'][gid] for gid in common}
    # Multi-output constants are removed only if ALL their words have matching
    # immutable definitions. No side-effecting numerical owner is elided.
    matched_ops={i for i in matched_ops if all(gid in common for gid in b['op_outputs'][i])}
    common={gid:other for gid,other in common.items() if b['definitions'][gid] in matched_ops}
    frontier=set()
    for i,op in enumerate(consumer['operations']):
        if i in matched_ops or op['type_type']=='DeallocateOp':continue
        frontier.update(set(tensor_ids(op['type']))&set(common))
    frontier.update({r['global_id'] for r in consumer['outputs']}&set(common))
    if not frontier:return None
    imported=sorted(frontier);exported=[common[g] for g in imported]
    assert len(exported)==len(set(exported)), 'AMBIGUOUS_DUPLICATE_EXPORT_NEEDS_PORT_ALIAS_POLICY'
    drop=set(matched_ops)
    # Deallocate only definitions that still exist. Retain force=false inputs
    # and exported values through ordinary existing module/step ownership.
    removed={g for g in common if g not in frontier}
    for i,op in enumerate(consumer['operations']):
        if op['type_type']=='DeallocateOp' and op['type']['in']['global_id'] in removed:
            assert not op['type']['force'];drop.add(i)
    pdrop=[]
    for i,op in enumerate(producer['operations']):
        if op['type_type']=='DeallocateOp' and op['type']['in']['global_id'] in exported:
            assert not op['type']['force'];pdrop.append(i)
    # Imported refs MUST be exactly the old definition's physical type/layout.
    seams=[]
    for x,y in zip(imported,exported,strict=True):
        assert b['refs'][x]['desc']==a['refs'][y]['desc']
        seams.append(dict(producer_value=y,consumer_value=x,descriptor=a['refs'][y]['desc'],
            signature=digest(a['value'][y]),producer_definition=a['definitions'][y],consumer_definition=b['definitions'][x]))
    return dict(schema='exact_typed_shared_pure_value_plan_v1',producer_exports=exported,consumer_imports=imported,
        producer_drop_ops=pdrop,consumer_drop_ops=sorted(drop),shared_definitions=len(common),
        elided_operations=collections.Counter(consumer['operations'][i]['type_type'] for i in matched_ops),seams=seams,
        no_arithmetic_rounding_reduction_shape_or_kernel_rewrite=True,
        state_or_Generation_compatibility_requires_separate_outer_plan_proof=True)
