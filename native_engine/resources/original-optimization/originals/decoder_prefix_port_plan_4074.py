"""Minimize retained decoder ports while preserving the distinct replay suffix.

Prune only externally dead return ports, never numerical operations in the
suffix. Move the cut backwards over literal slices to reuse existing exports.
This is a source-bound lowering plan, not numerical or physical acceptance.
"""
import collections,json
from pathlib import Path
from modular_shared_value_analysis_002 import tensor_ids,stable
from decoder_retention_effects_4068 import pair_calls,qualified_contracts,generic_key
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def access(op,known):
    p=op['type'];kind=op['type_type'];out=set(tensor_ids(p.get('out',[]))+tensor_ids(p.get('outputs',[])))
    if kind in ('GetDeviceOp','DeallocateOp'):return set(),set()
    if kind=='GenericOp':
        c=known.get(generic_key(op));ids=[v['global_id']for v in p['io_tensors']]
        if c:return {ids[i]for i in c['reads']},{ids[i]for i in c['writes']}
        return set(ids),set() # conservative read set; no guessed write-kill
    if kind in ('MatmulOp','LinearOp'):
        incoming={p[k]['global_id']for k in ('a','b','bias')if isinstance(p.get(k),dict)}
        if p.get('optional_output_tensor')is not None:out.update(tensor_ids(p['optional_output_tensor']))
        return incoming,out
    return set(tensor_ids(p))-out,out

def plan_ports(row,known):
    p=read(row['program']['path']);a=read(row['producer']['metadata']['path'])['programs'][0];b=read(row['consumer']['metadata']['path'])['programs'][0]
    blocks=['first']+[v['block']for v in p['variant_schedule']['cycle']];pairs={};needed_outputs=set()
    for block in blocks:
        seq=p['blocks'][block];pairs[block]=pair_calls(seq,len(a['inputs']))
        for pair in pairs[block]:
            ci=pair['consumer_event'];later_reads={g for e in seq[ci+1:]for g in e['inputs']}
            ce=seq[ci];needed_outputs.update(i for i,g in enumerate(ce['outputs'])if g in later_reads)
    # Only the selected consumer variant loses these return ports. The original
    # image and all unaffected call sites remain unchanged.
    retained_outputs=[i for i in range(len(b['outputs']))if i in needed_outputs]
    numeric=[(i,o)for i,o in enumerate(b['operations'])if o['type_type']!='DeallocateOp']
    n=row['literal_numerical_prefix_operations'];cut=row['first_distinct_consumer_operation']
    while n and numeric[n-1][1]['type_type']=='SliceOp':n-=1;cut=numeric[n][0]
    anumeric=[(i,o)for i,o in enumerate(a['operations'])if o['type_type']!='DeallocateOp']
    assert all(stable(x[1])==stable(y[1])for x,y in zip(anumeric[:n],numeric[:n],strict=True))
    defined=set();refs={v['global_id']:v for v in b['inputs']}
    def collect(v):
        if isinstance(v,dict):
            if 'global_id'in v and'desc'in v:refs[v['global_id']]=v
            else:
                for w in v.values():collect(w)
        elif isinstance(v,list):
            for w in v:collect(w)
    for op in b['operations']:collect(op['type'])
    for op in b['operations'][:cut]:defined.update(access(op,known)[1])
    needed=set();new=set()
    for op in b['operations'][cut:]:
        reads,writes=access(op,known);needed.update((reads-new)&defined);new.update(writes)
    needed.update({b['outputs'][i]['global_id']for i in retained_outputs}-new)
    frontier=sorted(needed&defined)
    exports={v['global_id']:i for i,v in enumerate(a['outputs'])};inputs={v['global_id']:i for i,v in enumerate(b['inputs'])}
    assert set(frontier)<=set(exports),'MISSING_EXISTING_FORWARD_EXPORT'
    removed=defined-set(frontier);drop=[i for i,o in enumerate(b['operations'][:cut])if o['type_type']!='GetDeviceOp']
    for i,op in enumerate(b['operations'][cut:],cut):
        if op['type_type']=='DeallocateOp'and op['type']['in']['global_id']in defined:
            assert not op['type']['force'];drop.append(i)
    # Import the exact physical TensorRef, using existing root destination ports
    # where possible. Extra imports are values with no existing root input.
    from modular_phase_resource_geometry_001 import device_bytes
    seams=[dict(global_id=g,producer_output_port=exports[g],consumer_existing_input_port=inputs.get(g),
        descriptor=refs[g]['desc'],typed_bytes=device_bytes(refs[g]))for g in frontier]
    return dict(checkpoint=row['model'],run=row['run'],program=row['program'],producer=row['producer'],consumer=row['consumer'],
        pairs_by_actual_block=pairs,consumer_drop_ops=sorted(set(drop)),consumer_preserve_output_ports=retained_outputs,
        consumer_extra_input_global_ids=[g for g in frontier if g not in inputs],
        literal_elided_numerical_operations=n,consumer_suffix_first_operation=cut,
        seams=seams,typed_retention_upper_per_layer_bytes=sum(v['typed_bytes']for v in seams),
        producer_extra_output_ports=0,distinct_SiLU_suffix_literal=True,
        possible_alias_credit_bytes=0,actual_additional_memory_and_peak='UNKNOWN;TYPED_UPPER_IS_NOT_MEASURED_PEAK',
        no_execution_or_allocator_permission=True)

def main():
    rows=[plan_ports(r,qualified_contracts())for r in read(M/'DECODER_PREFIX_RETENTION_CENSUS_4060.json')['cases']]
    save(M/'DECODER_PREFIX_PORT_PLAN_4074.json',dict(status='MINIMAL_EXISTING_FORWARD_EXPORT_TO_REPLAY_PORT_PLAN;NOT_RETENTION_ACCEPTANCE',
        cases=rows,producer=pin(Path(__file__))))
    for r in rows:print(r['checkpoint'],len(r['seams']),'seams',r['typed_retention_upper_per_layer_bytes']/2**20,'MiB/layer',r['literal_elided_numerical_operations'],'elided operations; no new forward exports')
if __name__=='__main__':main()
