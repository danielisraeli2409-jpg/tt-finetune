"""Swap two actual cache owners with typed copy-cone and public-port proofs."""
import argparse,copy,json
from pathlib import Path
from qualify_reporting_followup import save,sha
from resident_pair_program_linker_3177 import ports as old_ports
from export_internal_KV_3410 import ports as new_ports
from inspect_compact_KV_cones_3340 import cone
from compile_variant_completion_liveness_685 import compile_liveness
from plan_streamed_owner_retirement_1678 import simulate
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from resident_current_transport_region_3176 import ResidentStatisticsCorrection
from query_reader_invariant_L1_3111 import ReaderTransportBackward
from distributed_KV_cache_3386 import transform
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def link(parent,replacements):
    p=copy.deepcopy(parent);changes=[]
    for block,seq in p['blocks'].items():
        definitions={}
        for index,e in enumerate(seq):
            if e['kind']=='submit' and e['binary_id'] in replacements:
                spec=replacements[e['binary_id']];a=spec['old_ports'];b=spec['new_ports']
                logical=[e['inputs'][at] for at in a['logical_inputs']];checks=[]
                for role,cell in zip(('key','value'),logical[1:3],strict=True):
                    source_cell=cell;at,producer=definitions[cell]
                    while producer['kind']=='toLayout':cell=producer['inputs'][0];at,producer=definitions[cell]
                    assert producer['kind']=='submit','CACHE_HEAD_COMPRESSION_REQUIRES_LITERAL_TYPED_PRODUCER'
                    module=next(m for m in parent['modules'] if m['image']['binary_id']==producer['binary_id'])
                    doc=read(module['metadata']['path']);root=doc['programs'][0]
                    output=root['outputs'][producer['outputs'].index(cell)];proof=cone(root,output)
                    assert proof['GQA_repeat']==spec['head_repeats']
                    assert proof['input_descriptor']['shape'][1]==spec['KVheads']
                    checks.append(dict(role=role,source_cell=source_cell,producer_event=at,producer_binary=producer['binary_id'],proof=proof))
                ins=[None]*8;outs=[None]*len(e['outputs'])
                for cell,at in zip(logical,b['logical_inputs'],strict=True):ins[at]=cell
                logical_out=[e['outputs'][at] for at in a['logical_outputs']]
                for cell,at in zip(logical_out,b['logical_outputs'],strict=True):outs[at]=cell
                assert None not in ins+outs and sorted(ins)==sorted(e['inputs']) and sorted(outs)==sorted(e['outputs'])
                original=copy.deepcopy(e);e.update(inputs=ins,outputs=outs)
                changes.append(dict(block=block,event=index,role=spec['role'],original=original,candidate=copy.deepcopy(e),typed_copy_cones=checks))
            for cell in e['outputs']:definitions[cell]=(index,e)
    assert len(changes)==216,'Expected both existing owners across all real decoder generations'
    p['modules']=[replacements[m['image']['binary_id']]['candidate'] if m['image']['binary_id'] in replacements else m for m in p['modules']]
    q=compile_liveness(p);assert q==p,'Changing only port permutations must preserve every liveness boundary'
    sims=[simulate(p,n) for n in (4,8)]
    return p,dict(changes=changes,simulations=sims,external_ownership_and_all_training_boundaries_unchanged=True,
        no_new_HOST_initializer_or_per_operation_preparation=True,whole_step_HOST_autonomy=False)

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--parent',type=Path,required=True);cli.add_argument('--output',type=Path,required=True);a=cli.parse_args()
    assert a.parent.is_absolute() and a.output.is_absolute() and not a.output.exists()
    run=read(a.parent);assert pin(run['program']['path'])==run['program'];parent=read(run['program']['path'])
    for f in ('whole_query_statistics_review','whole_query_DQ_review'):assert pin(run[f]['path'])==run[f]
    stats=read(run['whole_query_statistics_review']['path']);dq=read(run['whole_query_DQ_review']['path'])
    selected=[('statistics_correction',stats['full_module']),('dq',dq['resident_DQ'])]
    export_path=M/'internal-KV-compiled-regions-3410/RESULT.json';export=read(export_path)
    assert export['status']=='ACTUAL_EXACT_INTERNAL_DISTRIBUTED_KV_REGIONS_EXPORTED'
    replacements={}
    for role,old in selected:
        doc=read(old['metadata']['path']);abi=old_ports(doc,8,4 if role=='statistics_correction' else 1)
        shape=abi['logical_descriptors'][0]['shape'];assert len(shape)==4
        b,h,s,d=shape;rows=[c for c in export['cases'] if c['role']==role and [c['geometry'][k] for k in ('batch_size','heads','tokens','dimension')]==shape]
        assert len(rows)==1;row,=rows;region=row['full_ports']
        for f in ('image','metadata','proof'):assert pin(region[f]['path'])==region[f]
        candidate_doc=read(region['metadata']['path']);next_abi=new_ports(candidate_doc,4 if role=='statistics_correction' else 1)
        assert abi['logical_descriptors']==next_abi['logical_descriptors'],'Public numerical tensor descriptors changed'
        g=UniformReferenceQueryContext(**row['geometry'])
        plan=ResidentStatisticsCorrection(g) if role=='statistics_correction' else ReaderTransportBackward(g,'dq')
        old_program=plan.program();new_program,proof=transform(old_program,g,row['KVheads'],role=role)
        native=lambda x:next(o['type'] for o in x['programs'][0]['operations'] if o['type_type']=='GenericOp')
        assert [k['source'] for k in native(doc)['program']['kernels']]==[k['cpp_source'] for k in old_program['kernels']]
        assert [k['source'] for k in native(candidate_doc)['program']['kernels']]==[k['cpp_source'] for k in new_program['kernels']]
        bid=old['image']['binary_id'];candidate=dict(image=dict(region['image'],binary_id=bid),metadata=region['metadata'])
        replacements[bid]=dict(role=role,original=old,candidate=candidate,old_ports=abi,new_ports=next_abi,
            head_repeats=proof['head_repeats'],KVheads=row['KVheads'],cache_proof=proof,exported_region=row)
    program,graph=link(parent,replacements);a.output.mkdir();save(a.output/'PROGRAM.json',program)
    files=[Path(__file__),R/'export_internal_KV_3410.py',R/'distributed_KV_internal_3402.py',R/'distributed_KV_cache_3386.py',
        R/'peer_L1_explicit_source_3391.py',R/'peer_L1_transport_3375.py',R/'noc_topology_probe_3370.py',
        R/'inspect_compact_KV_cones_3340.py',R/'uniform_reference_query_context_3210.py',R/'resident_current_transport_region_3176.py',
        R/'query_reader_invariant_L1_3111.py',R/'compile_variant_completion_liveness_685.py',R/'plan_streamed_owner_retirement_1678.py']
    review=dict(status='DISTRIBUTED_KV_TRAINING_HOST_TYPED_CONES_PORTS_LIFETIMES_PASS;MODEL_DEVICE_UNTESTED',parent_run=pin(a.parent),program=pin(a.output/'PROGRAM.json'),
        replacements={str(k):v for k,v in replacements.items()},graph_proof=graph,compiled_regions=pin(export_path),
        source_files={str(p):sha(p) for p in files},no_model_name_dispatch=True,whole_step_HOST_autonomy=False,
        final_model_state_physical_peak_and_clean_performance_acceptance=False)
    save(a.output/'DISTRIBUTED_KV_REVIEW.json',review);run.update(program=pin(a.output/'PROGRAM.json'),distributed_KV_review=pin(a.output/'DISTRIBUTED_KV_REVIEW.json'))
    save(a.output/'RUN.json',run);print(review['status'],len(graph['changes']))
if __name__=='__main__':main()
