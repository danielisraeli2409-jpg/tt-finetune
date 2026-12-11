"""Find literal forward/replay prefixes and their retained-value frontier.

Discovery only. Fresh destination contents, Generic writes, optional-output
aliases, mutation, bank footprint and actual peak require further proof.
This does not grant purity/readonly permissions or change an execution plan.
"""
import argparse,collections,json,math
from pathlib import Path
from qualify_reporting_followup import save,sha
from modular_shared_value_analysis_002 import stable,tensor_ids
from modular_phase_resource_geometry_001 import device_bytes
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def census(run_path,producer_id,consumer_id):
    run=read(run_path);assert pin(run['program']['path'])==run['program'];plan=read(run['program']['path'])
    modules={m['image']['binary_id']:m for m in plan['modules']};docs={}
    for bid in (producer_id,consumer_id):
        mod=modules[bid];assert pin(mod['metadata']['path'])==mod['metadata'];docs[bid]=read(mod['metadata']['path'])
    a,b=(docs[k]['programs'][0]for k in (producer_id,consumer_id));assert a['inputs']==b['inputs']
    aa=[(i,o)for i,o in enumerate(a['operations'])if o['type_type']!='DeallocateOp']
    bb=[(i,o)for i,o in enumerate(b['operations'])if o['type_type']!='DeallocateOp']
    n=0
    for x,y in zip(aa,bb):
        if stable(x[1])!=stable(y[1]):break
        n+=1
    assert n and n<min(len(aa),len(bb))
    cut_a=aa[n][0];cut_b=bb[n][0];prefix=b['operations'][:cut_b]
    refs={r['global_id']:r for r in b['inputs']};defined=set();generic=[];optional=[]
    def collect(value):
        if isinstance(value,dict):
            if 'global_id'in value and'desc'in value:refs[value['global_id']]=value
            else:
                for v in value.values():collect(v)
        elif isinstance(value,list):
            for v in value:collect(v)
    for o in b['operations']:collect(o['type'])
    for i,o in enumerate(prefix):
        p=o['type'];kind=o['type_type']
        if kind=='GenericOp':
            ids=[x['global_id']for x in p['io_tensors']];defined.update(ids)
            generic.append(dict(operation=i,io=ids,
                kernel_source_sha256=[__import__('hashlib').sha256(k['source'].encode()).hexdigest()for k in p['program']['kernels']],
                write_only_complete_outputs='UNPROVEN;IO list alone is not a read/write contract'))
        else:
            if isinstance(p.get('out'),dict):defined.update(tensor_ids(p['out']))
            if isinstance(p.get('outputs'),list):defined.update(tensor_ids(p['outputs']))
            if p.get('optional_output_tensor')is not None:
                destination=p['optional_output_tensor'];ids=tensor_ids(destination);assert len(ids)==1
                defined.update(ids);optional.append(dict(operation=i,kind=kind,destination=ids[0],
                    aliases_return=True,existing_FRESH_effect_rule_is_insufficient_for_this_operation=True))
    used=set(tensor_ids(b['outputs']))
    for o in b['operations'][cut_b:]:
        if o['type_type']!='DeallocateOp':used.update(tensor_ids(o['type']))
    inputs={r['global_id']:i for i,r in enumerate(b['inputs'])};exports={r['global_id']:i for i,r in enumerate(a['outputs'])}
    frontier=[]
    for gid in sorted(defined&used):
        ref=refs[gid];frontier.append(dict(global_id=gid,descriptor=ref['desc'],typed_bytes=device_bytes(ref),
            consumer_existing_input_port=inputs.get(gid),producer_existing_output_port=exports.get(gid),
            needs_new_producer_export=gid not in exports and gid not in inputs,
            consumer_binding_kind='replace_existing_destination'if gid in inputs else'new_retained_input'))
    counts=collections.Counter(o['type_type']for i,o in aa[:n]);blocks=[]
    for block in ('first','body'):
        seq=plan['blocks'][block];producers=[(i,e)for i,e in enumerate(seq)if e.get('binary_id')==producer_id]
        consumers=[(i,e)for i,e in enumerate(seq)if e.get('binary_id')==consumer_id]
        assert len(producers)==len(consumers)>0
        proposals=[]
        for port in range(len(a['inputs'])):
            pm={e['inputs'][port]:i for i,e in producers};cm={e['inputs'][port]:i for i,e in consumers}
            if len(pm)!=len(producers)or len(cm)!=len(consumers)or set(pm)!=set(cm):continue
            proposals.append((port,{cm[cell]:pm[cell]for cell in pm}))
        assert proposals,'NO_UNIQUE_MATCHED_CALLER_GENERATION_PORT'
        mapping=proposals[0][1];assert all(v==mapping for port,v in proposals),'AMBIGUOUS_LAYER_PAIRING'
        pairs=[];by_index=dict(producers)
        for ci,ce in consumers:
            pi=mapping[ci];pe=by_index[pi];assert pi<ci
            equal=[j for j,(x,y)in enumerate(zip(pe['inputs'],ce['inputs'],strict=True))if x==y]
            different=[j for j in range(len(a['inputs']))if j not in equal]
            pairs.append(dict(producer_event=pi,consumer_event=ci,same_root_cell_ports=equal,
                differing_root_cell_ports=different,differing_ports_must_be_proven_write_only_not_assumed=True))
        blocks.append(dict(block=block,pairs=pairs,unambiguous_identity_ports=[port for port,v in proposals],
            naive_all_layer_typed_retention_upper_bytes=sum(x['typed_bytes']for x in frontier)*len(pairs),
            physical_peak_or_resource_admission=False))
    return dict(run=pin(run_path),program=run['program'],source=run['source'],model=run['model'],geometry=run['geometry'],
        producer=modules[producer_id],consumer=modules[consumer_id],literal_numerical_prefix_operations=n,
        first_distinct_producer_operation=cut_a,first_distinct_consumer_operation=cut_b,prefix_kinds=dict(counts),
        frontier=frontier,frontier_typed_bytes=sum(v['typed_bytes']for v in frontier),
        already_exported_frontier=sum(v['producer_existing_output_port']is not None for v in frontier),
        new_exports_required=sum(v['needs_new_producer_export']for v in frontier),
        Generic_contract_obligations=generic,optional_destination_alias_obligations=optional,caller_generations=blocks,
        distinct_suffix_preserved=True,execution_rewrite=False,numerical_retention_acceptance=False,
        no_allocator_alias_or_readonly_credit=True,actual_DRAM_peak='UNKNOWN;final allocator sample is not peak')

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[census(path,99,177)for path in a.run]
    save(a.output,dict(status='LITERAL_DECODER_PREFIX_AND_RETENTION_FRONTIER_CENSUS;NOT_RETENTION_ACCEPTANCE',cases=rows,
        producer=pin(Path(__file__)),no_device_model_download_compilation_or_training=True))
    for x in rows:print(x['model'],x['literal_numerical_prefix_operations'],'prefix_ops',len(x['frontier']),'frontier_values',x['frontier_typed_bytes']/2**20,'MiB/layer',x['new_exports_required'],'new_exports')
if __name__=='__main__':main()
