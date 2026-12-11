"""Replace only the tested statistics/correction module in current autonomous plans."""
import copy,json
from pathlib import Path
from qualify_reporting_followup import save,sha
from export_internal_KV_3410 import ports
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from causal_suffix_transport_4766 import CausalSuffixTransport
from coordinated_statistics_transport_5120 import transform
from compile_variant_completion_liveness_685 import compile_liveness
from prepare_decoder_retention_4075 import simulate
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def main():
 export_path=M/'score-exponential-lifetime-regions-5202/RESULT.json';export=read(export_path)
 assert export['status']=='EXACT_COMPONENT_SCORE_EXPONENTIAL_LIFETIME_EXPORTED;MODEL_PENDING'
 out=M/'score-exponential-lifetime-training-5203';out.mkdir(exist_ok=False)
 parents=(M/'coordinated-statistics-transport-training-5128/0/RESULT.json',M/'coordinated-statistics-transport-training-5128/1/RESULT.json')
 seeds=('qwen25-coordinated-statistics-transport-card0-5133','qwen3-coordinated-statistics-transport-card1-5134')
 for card,parent in enumerate(parents):
  prepared=read(parent);assert pin(prepared['program']['path'])==prepared['program']
  original=read(prepared['program']['path']);p=copy.deepcopy(original);bid=2**62+32
  old,=[m for m in p['modules']if m['image']['binary_id']==bid]
  for key in('image','metadata'):assert pin(old[key]['path'])=={k:v for k,v in old[key].items()if k!='binary_id'}
  doc=read(old['metadata']['path']);oldabi=ports(doc,4);shape=oldabi['logical_descriptors'][0]['shape']
  row,=[r for r in export['cases']if[r['geometry'][k]for k in('B','H','S','D')]==shape]
  for key in('image','metadata','proof'):assert pin(row['full_ports'][key]['path'])==row['full_ports'][key]
  for key in('component','execution','source_contract','actual_program'):assert pin(row[key]['path'])==row[key]
  spec=row['geometry'];g=UniformReferenceQueryContext(*shape,reference_query_tokens=128,query_tokens=shape[2],score_scale=shape[3]**-.5)
  expected,_=transform(CausalSuffixTransport(g).program(),g,spec['KV'],role='statistics_correction',available_l1_bytes=1395968,code_reserve_bytes=131072)
  native,=[o['type']['program']for o in doc['programs'][0]['operations']if o['type_type']=='GenericOp']
  assert[k['source']for k in native['kernels']]==[k['cpp_source']for k in expected['kernels']]
  newdoc=read(row['full_ports']['metadata']['path']);newabi=ports(newdoc,4)
  assert oldabi['logical_descriptors']==newabi['logical_descriptors']
  candidate=dict(image=dict(row['full_ports']['image'],binary_id=bid),metadata=row['full_ports']['metadata'])
  changes=[]
  for block,events in p['blocks'].items():
   for index,e in enumerate(events):
    if e.get('binary_id')!=bid:continue
    assert e['kind']=='submit';before=copy.deepcopy(e)
    logical=[e['inputs'][at]for at in oldabi['logical_inputs']];inputs=[None]*8;outputs=[None]*4
    for cell,at in zip(logical,newabi['logical_inputs'],strict=True):inputs[at]=cell
    for j,at in enumerate(newabi['logical_outputs']):outputs[at]=e['outputs'][oldabi['logical_outputs'][j]]
    assert None not in inputs+outputs and sorted(inputs)==sorted(e['inputs'])and sorted(outputs)==sorted(e['outputs'])
    e.update(inputs=inputs,outputs=outputs);changes.append(dict(block=block,event=index,original=before,candidate=copy.deepcopy(e)))
  assert changes
  p['modules']=[candidate if m['image']['binary_id']==bid else m for m in p['modules']]
  assert compile_liveness(p)==p
  restored=copy.deepcopy(p);restored['modules']=original['modules']
  for change in changes:restored['blocks'][change['block']][change['event']]=change['original']
  assert restored==original
  folder=out/str(card);folder.mkdir()
  files=[Path(__file__),R/'coordinated_statistics_reuse_5100.py',R/'coordinated_statistics_builder_5101.py',R/'check_coordinated_statistics_reuse_5104.py',
   R/'export_score_exponential_lifetime_5202.py',R/'score_exponential_lifetime_reuse_5195.py',R/'score_exponential_lifetime_builder_5196.py',M/'SCORE_EXPONENTIAL_LIFETIME_HOST_5197.json',R/'coordinated_statistics_transport_5120.py',R/'coordinated_statistics_transport_builder_5121.py',M/'COORDINATED_TRANSPORT_HOST_5124.json',M/'COORDINATED_STATISTICS_HOST_5104.json']
  review=dict(status='SCORE_EXPONENTIAL_LIFETIME_BOUND_TO_CURRENT_AUTONOMOUS_PLAN;MODEL_PENDING',parent=pin(parent),
   original=old,candidate=candidate,component=row,compiled_regions=pin(export_path),external_graph_changes=changes,
   live_graph_simulations=[simulate(p,n)for n in(4,24)],
   external_state_RNG_optimizer_completion_events_and_cells_retained=True,
   new_external_workspace_or_HOST_coordination=0,new_local_L1_tile_cache_bytes_per_core=0,
   full_state_or_actual_peak_or_clean_performance_acceptance=False,source_files={str(f):sha(f)for f in files})
  save(folder/'REVIEW.json',review);save(folder/'PROGRAM.json',p)
  prepared.update(parent=pin(parent),program=pin(folder/'PROGRAM.json'),score_exponential_lifetime_review=pin(folder/'REVIEW.json'),status=review['status'])
  save(folder/'RESULT.json',prepared)
  old_control=R/f'coordinated_statistics_transport_training_control_{5129+card}.py'
  old_allocator=f'coordinated_statistics_transport_training_allocator_{5131+card}.py'
  new_control=R/f'score_exponential_lifetime_training_control_{5204+card}.py'
  new_allocator=R/f'score_exponential_lifetime_training_allocator_{5206+card}.py'
  src=old_control.read_text()
  old_prepared=f'coordinated-statistics-transport-training-5128/{card}/RESULT.json'
  assert old_prepared in src;src=src.replace(old_prepared,f'score-exponential-lifetime-training-5203/{card}/RESULT.json')
  assert old_allocator in src;src=src.replace(old_allocator,new_allocator.name)
  # Reuse the immediate passing parent's PRIVATE same-card code cache only.
  import re
  src,n=re.subn(r"SEED=M/'[^']+'",lambda m:"SEED=M/'"+seeds[card]+"'",src);assert n==1
  marker=" v['source_files'].update({str(p):base.sha(p)for p in paths})";assert src.count(marker)==1
  extra=""" cr=prepared['score_exponential_lifetime_review'];assert base.pin(cr['path'])==cr;paths.append(Path(cr['path']))
 for path,h in base.read(cr['path'])['source_files'].items():assert base.sha(path)==h;paths.append(Path(path))
 for key in ('image','metadata'):
  pp=base.read(cr['path'])['candidate'][key];assert base.pin(pp['path'])=={k:v for k,v in pp.items()if k!='binary_id'};paths.append(Path(pp['path']))
 for key in ('component','execution','source_contract','actual_program'):
  pp=base.read(cr['path'])['component'][key];assert base.pin(pp['path'])==pp;paths.append(Path(pp['path']))
 v['experimental_score_exponential_lifetime']=dict(review=cr,final_acceptance=False)
"""
  src=src.replace(marker,extra+marker)
  compile(src,str(new_control),'exec')
  with new_control.open('x')as f:f.write(src)
  src=(R/old_allocator).read_text().replace(old_control.stem,new_control.stem)
  compile(src,str(new_allocator),'exec')
  with new_allocator.open('x')as f:f.write(src)
  print('COORDINATED_STATISTICS_AUTONOMOUS4_READY',card,len(changes),flush=True)
if __name__=='__main__':main()
