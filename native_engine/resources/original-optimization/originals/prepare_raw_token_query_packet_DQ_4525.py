"""Replace one source-identified dQ module, preserving external state edges."""
import argparse,copy,json
from pathlib import Path
from qualify_reporting_followup import save,sha
from prepare_generic_packed_window_701 import signed_json
from export_internal_KV_3410 import ports
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from query_reader_invariant_L1_3111 import ReaderTransportBackward
from distributed_KV_cache_3386 import transform
from compile_variant_completion_liveness_685 import compile_liveness
from plan_streamed_owner_retirement_1678 import simulate
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 assert not a.output.exists();prepared=read(a.parent);assert pin(prepared['program']['path'])==prepared['program']
 parent=read(prepared['program']['path']);source=read(prepared['source_run']['path'])
 old_review_pin=source['distributed_KV_review'];assert pin(old_review_pin['path'])==old_review_pin
 old_review=read(old_review_pin['path'])
 choices=[v for v in old_review['replacements'].values()if v['exported_region']['role']=='dq'];assert len(choices)==1
 old=choices[0]['candidate'];bid=old['image']['binary_id']
 assert next(m for m in parent['modules']if m['image']['binary_id']==bid)==old
 for key in ('image','metadata'):
  p=old[key];assert sha(p['path'])==p['sha256']
 olddoc=read(old['metadata']['path']);oldabi=ports(olddoc,1)
 shape=oldabi['logical_descriptors'][0]['shape'];assert len(shape)==4
 export_path=M/'query-packet-DQ-regions-4515/RESULT.json';export=read(export_path)
 assert export['status']=='EXACT_COMPONENT_DQ_PACKETS_EXPORTED;WHOLE_MODEL_PENDING'
 matches=[v for v in export['cases']if [v['geometry'][k]for k in ('batch_size','heads','tokens','dimension')]==shape];assert len(matches)==1
 row,=matches
 for key in ('image','metadata','proof'):assert pin(row['full_ports'][key]['path'])==row['full_ports'][key]
 for key in ('component','execution','source_contract','actual_program'):assert pin(row[key]['path'])==row[key]
 newdoc=read(row['full_ports']['metadata']['path']);newabi=ports(newdoc,1)
 assert oldabi['logical_descriptors']==newabi['logical_descriptors']
 g=UniformReferenceQueryContext(**row['geometry']);expected,_=transform(ReaderTransportBackward(g,'dq').program(),g,row['KVheads'],role='dq')
 native=lambda d:next(o['type']['program']for o in d['programs'][0]['operations']if o['type_type']=='GenericOp')
 assert [k['source']for k in native(olddoc)['kernels']]==[k['cpp_source']for k in expected['kernels']],'parent is not the proven source-identical dQ implementation'
 assert row['cache_proof']['new_CB_bytes_per_core']+131072<=1395968
 candidate=dict(image=dict(row['full_ports']['image'],binary_id=bid),metadata=row['full_ports']['metadata'])
 program=copy.deepcopy(parent);changes=[]
 for block,seq in program['blocks'].items():
  for index,e in enumerate(seq):
   if e['kind']!='submit'or e['binary_id']!=bid:continue
   before=copy.deepcopy(e);logical=[e['inputs'][at]for at in oldabi['logical_inputs']]
   ins=[None]*8;outs=[None]
   for cell,at in zip(logical,newabi['logical_inputs'],strict=True):ins[at]=cell
   outs[newabi['logical_outputs'][0]]=e['outputs'][oldabi['logical_outputs'][0]]
   assert None not in ins+outs and sorted(ins)==sorted(e['inputs'])and sorted(outs)==sorted(e['outputs'])
   e.update(inputs=ins,outputs=outs);changes.append(dict(block=block,event=index,original=before,candidate=copy.deepcopy(e)))
 assert changes
 program['modules']=[candidate if x['image']['binary_id']==bid else x for x in program['modules']]
 assert compile_liveness(program)==program
 simulations=[simulate(program,n)for n in (4,8)]
 program['numerical_images_modified']=True
 program['accuracy_status']='EXPERIMENTAL_COMPONENT_WORD_QUALIFIED_MODULE_SCHEDULE;FULL_MODEL_PENDING'
 program['experimental_owned_forward']['numerical_images_and_arithmetic_unchanged']=False
 program['experimental_owned_forward']['original_numerical_contract_retained_by_component_evidence']=True
 program['experimental_DQ_query_packet']=dict(contract='INDEPENDENT_QUERY_ROWS_WITH_ORIGINAL_PER_KEY_GRADIENT_MMA_AND_FP32_PACKS_V1',packet_rows=row['packet_rows'],geometry_f64_words=signed_json(row['geometry']),component=row['component'])
 json.dumps(program,allow_nan=False) # C++ runtime artifacts must be strict JSON.
 a.output.mkdir();save(a.output/'PROGRAM.json',program)
 files=[Path(__file__),R/'export_query_packet_DQ_4515.py',R/'query_packet_DQ_4509.py',R/'check_query_packet_DQ_4510.py',R/'resident_KV_qualified_query_packet_4021.py',
  R/'distributed_KV_cache_3386.py',R/'distributed_KV_internal_3402.py',R/'full_statistics_query_backward_3233.py',R/'uniform_reference_query_context_3210.py',R/'compile_variant_completion_liveness_685.py',R/'plan_streamed_owner_retirement_1678.py']
 review=dict(status='SOURCE_IDENTIFIED_CACHED_DQ_QUERY_PACKET_LINK_HOST_PASS;MODEL_PENDING',parent=pin(a.parent),
  original=old,candidate=candidate,geometry=vars(g),packet_rows=row['packet_rows'],exported_region=row,
  graph_proof=dict(changes=changes,simulations=simulations,pure_external_port_permutation=True,all_original_state_optimizer_RNG_completion_edges_retained=True),
  source_files={str(p):sha(p)for p in files},compiled_regions=pin(export_path),parent_semantic_review=old_review_pin,
  no_model_name_dispatch=True,no_default_change=True,numerical_image_modified=True,full_model_exactness_physical_peak_and_clean_performance=False)
 save(a.output/'QUERY_PACKET_DQ_REVIEW.json',review)
 prepared.update(parent=pin(a.parent),program=pin(a.output/'PROGRAM.json'),query_packet_DQ_review=pin(a.output/'QUERY_PACKET_DQ_REVIEW.json'),status=review['status'])
 save(a.output/'RESULT.json',prepared);print(review['status'],len(changes))
if __name__=='__main__':main()
