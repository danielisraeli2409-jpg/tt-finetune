"""Export the exact component-tested dQ packets, changing only port rank views."""
import copy,ctypes,json,os,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from review_resident_cached_regions_3165 import section
from export_internal_KV_3410 import ports
from prepare_layout_only_FP32_ports_3189 import refs
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def main():
 target=M/'query-packet-DQ-regions-4515';assert not target.exists();target.mkdir()
 b=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(b['helper']['path'])==b['helper']
 lib=ctypes.CDLL(b['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
 lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
 lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
 tool=read(M/'internal-tile-port-tool-3409/BUILD.json')
 for key in ('source','helper','raw_clone','schema','header'):assert pin(tool[key]['path'])==tool[key]
 stage=M/'query-packet-DQ-long-card1-4514';result=read(stage/'RESULT.json');execution=read(stage/'EXECUTION.json');contract=read(stage/'CONTRACT.json')['inputs']
 assert result['status']=='BOUNDED_QUERY_PACKET_DQ_NATIVE_COMPONENT_SIGNED_WORD_PASS'
 assert execution['observed']['exit_code']==0 and execution['observed']['safety_event']is None and execution['source_runtime_inputs_unchanged']
 assert all(c['comparison']['bit_exact']and c['comparison']['finite']for c in result['cases'])
 for name in ('query_packet_DQ_4509.py','resident_KV_qualified_query_packet_4021.py','distributed_KV_internal_3402.py'):
  assert contract['source_files'][str(R/name)]==sha(R/name)
 rows=[]
 specs=[c['geometry']for c in result['cases']if c['generation']==0]
 for index,spec in enumerate(specs):
  b,h,s,d=(spec[k]for k in ('B','H','S','D'));source=read(stage/f'PROGRAM_{index}.json');program=source['program'];found=[]
  for cache in sorted((stage/'xla-cache').iterdir()):
   data=section(cache)
   if not all(k['cpp_source'].encode()in data for k in program['kernels']):continue
   image=target/f'H{h}-flat.ttnn'
   if found:assert image.read_bytes()==data;continue
   image.write_bytes(data);assert lib.tt_modular_program_metadata(os.fsencode(image))==0
   doc=json.loads(lib.tt_modular_program_metadata_report());ports(doc,1)
   native,=[o['type']for o in doc['programs'][0]['operations']if o['type_type']=='GenericOp']
   assert [k['source']for k in native['program']['kernels']]==[k['cpp_source']for k in program['kernels']]
   assert sum(x['total_size']for x in native['program']['cbs'])==sum(x['total_size']for x in program['cb_configs'])
   meta=image.with_suffix('.json');save(meta,doc);found.append(dict(image=pin(image),metadata=pin(meta),cache=pin(cache)))
  assert len(found)==1,(spec,len(found));flat=found[0];doc=read(flat['metadata']['path']);abi=ports(doc,1);bridge=[]
  for logical in range(4):
   port=abi['logical_inputs'][logical];ref=doc['programs'][0]['inputs'][port]
   assert ref['desc']['shape']==ref['desc']['local_shape']==[b*h*s,d]
   bridge.append(dict(port=port,logical_port=logical,global_id=ref['global_id'],old_shape=[b*h*s,d],new_shape=[b,h,s,d]))
  proof=target/f'H{h}-bridge.json';save(proof,dict(contract='CONTIGUOUS_FP32_INTERLEAVED_TILE_INPUT_RANK_COLLAPSE_V1',ports=bridge))
  image=target/f'H{h}-full-ports.ttnn'
  subprocess.run([tool['helper']['path'],flat['image']['path'],str(image),tool['schema']['path'],str(proof)],check=True,stdout=subprocess.DEVNULL)
  expected=copy.deepcopy(doc);shapes={x['global_id']:x['new_shape']for x in bridge}
  for ref in refs(expected):
   if ref['global_id']in shapes:ref['desc'].update(shape=shapes[ref['global_id']],local_shape=shapes[ref['global_id']])
  assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report())
  assert signed_json(semantics(expected))==signed_json(semantics(actual)),'RANK_VIEW_CHANGED_NON_SHAPE_FIELDS'
  meta=image.with_suffix('.json');save(meta,actual)
  rows.append(dict(geometry=source['geometry'],KVheads=spec['KV'],packet_rows=source['packet_rows'],cache_proof=source['proof'],flat=flat,
   full_ports=dict(image=pin(image),metadata=pin(meta),ports=ports(actual,1),proof=pin(proof)),
   component=pin(stage/'RESULT.json'),execution=pin(stage/'EXECUTION.json'),source_contract=pin(stage/'CONTRACT.json'),actual_program=pin(stage/f'PROGRAM_{index}.json')))
 assert len(rows)==2
 save(target/'RESULT.json',dict(status='EXACT_COMPONENT_DQ_PACKETS_EXPORTED;WHOLE_MODEL_PENDING',cases=rows,port_tool=tool,producer=pin(Path(__file__)),no_full_model_or_physical_peak_or_performance_acceptance=True))
 print('EXACT_COMPONENT_DQ_PACKETS_EXPORTED',len(rows))
if __name__=='__main__':main()
