"""Link independent-output MMA while preserving every public state edge."""
import argparse,copy,json,re
from pathlib import Path
from qualify_reporting_followup import save,sha
from resident_pair_program_linker_3177 import ports as original_ports
from export_two_key_packet_4098 import ports as cached_ports
from resident_two_key_query_packet_4091 import TwoKeyQueryPacketKV
from distributed_read_cache_3456 import transform
from resident_query_epoch_kv_3275 import ResidentQueryEpochKV
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from compile_variant_completion_liveness_685 import compile_liveness
from plan_streamed_owner_retirement_1678 import simulate
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
def replace(parent,spec):
    p=copy.deepcopy(parent);a=spec['old_ports'];b=spec['new_ports'];bid=spec['original']['image']['binary_id'];changes=[]
    for block,seq in p['blocks'].items():
        for i,e in enumerate(seq):
            if e['kind']!='submit' or e['binary_id']!=bid:continue
            old=copy.deepcopy(e);logical=[e['inputs'][at] for at in a['logical_inputs']];ins=[None]*9;outs=[None]*2
            for cell,at in zip(logical,b['logical_inputs'],strict=True):ins[at]=cell
            for cell,at in zip([e['outputs'][at] for at in a['logical_outputs']],b['logical_outputs'],strict=True):outs[at]=cell
            assert None not in ins+outs and sorted(ins)==sorted(e['inputs']) and sorted(outs)==sorted(e['outputs'])
            e.update(inputs=ins,outputs=outs);changes.append(dict(block=block,event=i,original=old,candidate=copy.deepcopy(e)))
    assert len(changes)==sum(e['kind']=='submit' and e.get('binary_id')==bid for seq in parent['blocks'].values() for e in seq)>0
    p['modules']=[spec['candidate'] if m['image']['binary_id']==bid else m for m in parent['modules']]
    assert compile_liveness(p)==p,'PURE_PORT_PERMUTATION_MUST_PRESERVE_LIVENESS'
    return p,dict(changes=changes,simulations=[simulate(p,n) for n in (4,8)],all_external_live_generations_CQ_RNG_optimizer_and_training_boundaries_unchanged=True)
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--parent',type=Path,required=True);cli.add_argument('--output',type=Path,required=True);a=cli.parse_args()
    assert a.parent.is_absolute() and a.output.is_absolute() and not a.output.exists()
    prepared=read(a.parent);run=read(prepared['source_run']['path']);run['program']=prepared['program'];assert pin(run['program']['path'])==run['program'];parent=read(run['program']['path'])
    kvp=run['resident_query_KV_review'];assert pin(kvp['path'])==kvp;kv=read(kvp['path']);old=kv['resident_module'];bid=old['image']['binary_id']
    assert next(m for m in parent['modules'] if m['image']['binary_id']==bid)==old
    doc=read(old['metadata']['path']);oldabi=original_ports(doc,9,2)
    shape=oldabi['logical_descriptors'][0]['shape'];assert len(shape)==4
    export_path=M/'two-key-packet-regions-4491/RESULT.json';export=read(export_path)
    assert export['status']=='CHECKED_TWO_KEY_QUERY_PACKET_CURRENT_RKV_PROGRAMS_EXPORTED'
    matches=[r for r in export['cases'] if [r['geometry'][k] for k in ('batch_size','heads','tokens','dimension')]==shape];assert len(matches)==1;row,=matches
    for field in ('image','metadata','proof'):assert pin(row['full_ports'][field]['path'])==row['full_ports'][field]
    for field in ('component','execution','source_contract','actual_program'):assert pin(row[field]['path'])==row[field]
    newdoc=read(row['full_ports']['metadata']['path']);newabi=cached_ports(newdoc);assert oldabi['logical_descriptors']==newabi['logical_descriptors']
    g=QueryChunkGeometry(**row['geometry']);oldp=ResidentQueryEpochKV(g,'dkdv').program();newp=TwoKeyQueryPacketKV(g,'dkdv').program();proof=row['proof']
    assert proof['policy']=={'transport':'PER_CORE_TWO_AXIS_PACKET_NO_PEER_TRANSPORT_AND_NO_EXTERNAL_WORKSPACE'}
    assert sum(c['total_size']for c in newp['cb_configs'])+131072<=1395968
    generic=lambda d:next(o['type'] for o in d['programs'][0]['operations'] if o['type_type']=='GenericOp')
    assert [k['source'] for k in generic(doc)['program']['kernels']]==[k['cpp_source'] for k in oldp['kernels']]
    assert [k['source'] for k in generic(newdoc)['program']['kernels']]==[k['cpp_source'] for k in newp['kernels']]
    spec=dict(original=old,candidate=dict(image=dict(row['full_ports']['image'],binary_id=bid),metadata=row['full_ports']['metadata']),
        old_ports=oldabi,new_ports=newabi,exported_region=row,geometry=vars(g),cache_proof=proof)
    p,graph=replace(parent,spec);a.output.mkdir();save(a.output/'PROGRAM.json',p)
    files=[Path(__file__),R/'export_two_key_packet_4098.py',R/'export_two_key_packet_4491.py',R/'prepare_two_key_packet_4099.py',R/'resident_two_key_query_packet_4091.py',M/'TWO_KEY_QUERY_PACKET_HOST_4092.json',
        R/'resident_query_epoch_kv_3275.py',R/'peer_L1_explicit_source_3391.py',R/'peer_L1_transport_3375.py',R/'noc_topology_probe_3370.py',
        R/'compile_variant_completion_liveness_685.py',R/'plan_streamed_owner_retirement_1678.py']
    review=dict(status='CURRENT_RKV_TWO_KEY_TWO_QUERY_PACKET_MODEL_LINK_HOST_PASS;MODEL_DEVICE_UNTESTED',parent_run=pin(a.parent),
        program=pin(a.output/'PROGRAM.json'),replacement=spec,graph_proof=graph,compiled_regions=pin(export_path),source_files={str(p):sha(p) for p in files},
        changes=[dict(old=old,new=spec['candidate'])],component=dict(result=row['component'],execution=row['execution'],contract=row['source_contract']),no_model_name_dispatch=True,no_default_change=True,model_full_state_peak_and_clean_performance_acceptance=False,whole_step_HOST_autonomy='PRESERVED_DEVICE_OWNED_RAW_TOKEN_PIPELINE;NEW_ATTENTION_IMAGE_PENDING_MODEL_CHECK')
    save(a.output/'QUERY_PACKET_REVIEW.json',review);prepared.update(parent=pin(a.parent),program=pin(a.output/'PROGRAM.json'),query_packet_review=pin(a.output/'QUERY_PACKET_REVIEW.json'))
    save(a.output/'RESULT.json',prepared);print(review['status'],len(graph['changes']))
if __name__=='__main__':main()
