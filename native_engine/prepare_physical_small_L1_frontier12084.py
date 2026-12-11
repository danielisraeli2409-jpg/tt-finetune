"""HOST preflight against proven physical guard addresses, not pool names.

Retain the exact4096-byte private and foreign roots and all actual runtime
CB/capacity/poison checks. Allow a known CB above the normal-pool boundary only
when it is disjoint from the independently measured small-pool guard roots.
"""
import argparse,json,pathlib,hashlib
R=pathlib.Path(__file__).resolve().parent;read=lambda p:json.loads(pathlib.Path(p).read_text());pin=lambda p:dict(path=str(pathlib.Path(p).resolve()),sha256=hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest())
def main():
 ap=argparse.ArgumentParser()
 for k in('binding','resource','component','HOST-review','output'):ap.add_argument('--'+k,type=pathlib.Path,required=True)
 a=ap.parse_args();b,res,comp,host=read(a.binding),read(a.resource),read(a.component/'RESULT.json'),read(a.HOST_review);e=read(a.component/'EXECUTION.json')
 assert b['private_L1_resource']==pin(a.resource)and b['program']==pin(b['program']['path'])
 assert not res['private_L1_source_operations']and e['observed']['exit_code']==0 and e['observed']['safety_event']is None and e['source_runtime_inputs_unchanged']and comp['device_closed']
 assert comp['status']=='FULL_SIZE_SHARDED_SMALL_L1_PRIVATE_AND_FOREIGN_SIGNED_WORDS_EXACT'
 assert comp['private_root_poisoned_and_compared_bytes']==comp['foreign_holder_compared_bytes']==comp['actual_L1_banks']*4096
 intervals=comp['private_root']['physical_segments_base_and_per_core_bytes'];assert len(intervals)==1 and intervals[0][1]==4096
 own,foreign=intervals[0][0],comp['foreign_address_per_core'];end=res['physical_L1_end'];cbend=res['unreserved_CB_base']+res['largest_known_CB_bytes_per_core'];normal=res['normal_L1_top_address']
 assert 0<normal<end and own>=normal and foreign>=normal and own+4096<=end and foreign+4096<=end and abs(own-foreign)>=4096
 assert 0<cbend<=min(own,foreign),'KNOWN_CB_OVERLAPS_FULL_PHYSICAL_GUARD;NO_FIT_CLAIM'
 assert host['status']=='HOST_CB_INTERVAL_BOUNDARIES_AND_NEGATIVES_PASS'and not host['hardware_opened']
 actual=next(x for x in host['observations']if x['name']=='source_CB');assert actual['accepted']and actual['specification']['address']==res['unreserved_CB_base']and actual['specification']['bytes']==res['largest_known_CB_bytes_per_core']
 p=read(b['program']['path']);bad=[]
 def scan(v):
  if isinstance(v,dict):
   if v.get('memory_config',{}).get('buffer_type')in('L1','L1Small','L1_SMALL'):bad.append(v['memory_config'])
   for x in v.values():scan(x)
  elif isinstance(v,list):
   for x in v:scan(x)
 for module in p['modules']:assert pin(module['metadata']['path'])==module['metadata'];scan(read(module['metadata']['path']))
 assert not bad,'SOURCE_PRIVATE_L1_TENSORS_REQUIRE_DIFFERENT_POLICY'
 d=dict(contract='PHYSICAL_CB_FRONTIER_WITH_INDEPENDENT_FULL_SHARDED_GUARDS_HOST_V2',model=b['model'],geometry=b['geometry'],source_static_L1_and_small_tensor_outputs_absent=True,metadata_modules_checked=len(p['modules']),source_L1_resource=pin(a.resource),source_program=b['program'],source_binding=pin(a.binding),normal_L1_pool_top=normal,physical_L1_end=end,source_CB_end=cbend,measured_component_private_root=own,measured_component_foreign_root=foreign,component=pin(a.component/'RESULT.json'),component_execution=pin(a.component/'EXECUTION.json'),HOST_interval_review=pin(a.HOST_review),normal_top_scope='NORMAL_ALLOCATOR_POOL;NOT_AN_ADDITIONAL_ARTIFICIAL_CB_CAP',guards=dict(private_bytes_per_core=4096,foreign_bytes_per_core=4096),actual_CB_bounds_and_zero_request_runtime_checks_still_required=True,hardware_or_training_acceptance=False,producer=pin(pathlib.Path(__file__)))
 a.output.open('x').write(json.dumps(d,indent=2)+'\n');print('PHYSICAL_GUARDED_CB_FRONTIER',cbend,'measured firstguard',min(own,foreign),'NO_MODEL_FIT_CLAIM',flush=True)
if __name__=='__main__':main()
