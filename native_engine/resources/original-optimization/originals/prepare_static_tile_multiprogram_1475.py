"""HOST-only static read-only TILE port selection; never a numerical rewrite.

Use the existing TTNN layout adapter once at the producer, instead of repeatedly
retaining a RowMajor frozen tensor and allocating an additional tiled copy.
The graph proof rejects mutable, phi-reassigned, opaque or shape-changing uses.
"""
import argparse,copy,ctypes,json,os,subprocess
from pathlib import Path
from prepare_packed_window_candidate_663 import refs,semantics
from prepare_generic_packed_window_701 import signed_json
from qualify_reporting_followup import sha,save
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
CONTRACT='STATIC_READ_ONLY_INPUT_TILE_ABI;EXISTING_LAYOUT_ADAPTER_ONCE;ALL_NUMERICAL_OPS_UNCHANGED'
def port_change(doc,port):
 d=copy.deepcopy(doc);assert len(d['programs'])>=1 and all(not x['inputs'] for x in d['programs'][1:])
 p=d['programs'][0];source=p['inputs'][port];sid=source['global_id'];found=[];uses=[]
 mem=source['desc']['layout']['memory_desc']
 assert mem['tile_shape']==dict(x=1,y=1)and mem['data_type']=='BFloat16'
 assert mem['storage_type']=='Device'and mem['memory_config']==dict(buffer_type='DRAM',tensor_memory_layout='Interleaved')
 assert source['desc']['shard_status']=='Unsharded'and source['desc']['mesh_shape']==[1,1]
 assert all(v['global_id']!=sid for v in p['outputs'])
 for i,op in enumerate(p['operations']):
  hits=[v for v in refs(op['type'])if v['global_id']==sid]
  if not hits:continue
  assert len(hits)==1 and hits[0]==source,('OPAQUE_OR_MUTATING_INPUT',op['type_type'])
  kind=op['type_type'];v=op['type'];assert kind in ('ToLayoutOp','DeallocateOp')
  if kind=='ToLayoutOp':
   assert v['in']==source and v['out']['global_id']!=sid
   assert v['layout']=='Tile'and v['dtype']is None and v['memcfg']==mem['memory_config']
   new=copy.deepcopy(source['desc']);new['layout']['memory_desc']['tile_shape']=dict(x=32,y=32)
   assert v['out']['desc']==new, 'ONLY_LAYOUT_TILE_CHANGE_ALLOWED'
   found.append(v['out']['desc'])
  else:assert v==dict(force=False,**{'in':source})
  uses.append(i)
 assert len(found)==1
 tiled=copy.deepcopy(found[0]);p['inputs'][port]['desc']=tiled
 for i in uses:p['operations'][i]['type']['in']['desc']=copy.deepcopy(tiled)
 return d,uses
def main():
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--cell',type=int,required=True);a.add_argument('--output',type=Path,required=True);a=a.parse_args()
 assert not a.output.exists();run=read(a.run);assert pin(run['program']['path'])==run['program'];p=read(run['program']['path'])
 assert p['exploratory_candidate']and not p['numerical_images_modified']and not p['trace_replay']
 definitions=[];uses=[]
 for block,ops in p['blocks'].items():
  for i,op in enumerate(ops):
   if a.cell in op.get('outputs',[]):definitions.append((block,i,op))
   if a.cell in op.get('inputs',[]):uses.append((block,i,op))
 assert len(definitions)==1;block,index,producer=definitions[0]
 assert block=='first'and producer['kind']=='toLayout'and len(producer['inputs'])==len(producer['outputs'])==1
 src=producer['inputs'][0];src_defs=[(b,i,o)for b,ops in p['blocks'].items()for i,o in enumerate(ops)if src in o.get('outputs',[])]
 assert len(src_defs)==1 and src_defs[0][0]=='initialization'
 creator=src_defs[0][2];assert creator['kind']=='create_borrowed_host'and creator['inputs']==[]
 initializer=p['initializers'][creator['initializer']]
 assert initializer['kind']=='CPU_creator_segment'and initializer['bytes']==creator['bytes']
 assert initializer['origin']=='ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS'
 for row in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:
  for binding in row['bindings']+row.get('entry_bindings',[])+row.get('final_bindings',[]):
   if a.cell in (binding['destination'],binding.get('source')):
    assert binding==dict(destination=a.cell,kind='cell',source=a.cell),'STATIC_CELL_REASSIGNED'
 assert all(op['kind']=='submit'for _,_,op in uses)
 selected={(op['binary_id'],op['program'],i)for _,_,op in uses for i,v in enumerate(op['inputs'])if v==a.cell}
 assert selected
 for b,ops in p['blocks'].items():
  for op in ops:
   if op['kind']=='submit':
    for bid,pg,port in selected:
     if op['binary_id']==bid and op['program']==pg:assert op['inputs'][port]==a.cell,'SHARED_MODULE_HAS_OTHER_CALLER'
 layouts=[v for v in p['layouts']if(v['binary_id'],v['program'],v['port'])in selected]
 assert producer['layout']in {v['label']for v in layouts}
 for b,ops in p['blocks'].items():
  for i,op in enumerate(ops):
   if op['kind']=='toLayout'and op['layout']in {v['label']for v in layouts}:assert(b,i)==(block,index),'SHARED_LAYOUT_HAS_OTHER_CALLER'
 proof=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(proof['helper']['path'])==proof['helper']
 lib=ctypes.CDLL(proof['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
 a.output.mkdir();changed=[];rows={v['image']['binary_id']:v for v in p['modules']}
 for bid,pg,port in sorted(selected):
  assert pg==0
  row=rows[bid];original=copy.deepcopy(row)
  for k in ('image','metadata'):assert pin(row[k]['path'])=={k2:row[k][k2]for k2 in ('path','sha256')}
  doc=read(row['metadata']['path']);expect,indices=port_change(doc,port)
  target=a.output/f'binary-{bid}.ttnn'
  subprocess.run([str(R/'static_tile_multiprogram_1474'),row['image']['path'],str(target),str(port),str(M/'ttnn-opaque-programs-001/qualified_schema.bfbs')],check=True,stdout=subprocess.DEVNULL)
  assert lib.tt_modular_program_metadata(os.fsencode(target))==0;actual=json.loads(lib.tt_modular_program_metadata_report().decode())
  if signed_json(semantics(actual))!=signed_json(semantics(expect)):
   save(a.output/'EXPECTED_METADATA_FAILURE.json',expect);save(a.output/'ACTUAL_METADATA_FAILURE.json',actual)
   raise AssertionError('UNEXPECTED_BINARY_OR_SIGNED_ATTRIBUTE_CHANGE')
  meta=target.with_suffix('.json');save(meta,actual);row['image'].update(pin(target));row['metadata']=pin(meta)
  changed.append(dict(binary_id=bid,port=port,original=original,candidate=pin(target),layout_only_uses=indices))
 p.update(numerical_images_modified=True,experimental_layout_transport=True,layout_transport_contract=CONTRACT,
  image_replacement_scope='HOST_PROVEN_STATIC_READ_ONLY_INPUT_TILE_ABI;NUMERICAL_OPERATIONS_AND_TRAINING_SCHEDULE_UNCHANGED',layout_transport_producer=pin(Path(__file__)))
 save(a.output/'PROGRAM.json',p);run['program']=pin(a.output/'PROGRAM.json');run['transport_candidate']=pin(R/'static_tile_multiprogram_1474.cpp');save(a.output/'RUN.json',run)
 save(a.output/'TRANSPORT_REVIEW.json',dict(status='HOST_STRUCTURE_ONLY;NOT_NUMERICAL_OR_PHYSICAL_ACCEPTANCE',cell=a.cell,
  static_HOST_creator=creator,initializer=initializer,producer=producer,selected_ports=sorted(selected),changed=changed,
  all_source_uses_only_layout_or_nonforce_deallocation=True,all_numerical_operations_and_signed_attributes_unchanged=True,
  one_existing_first_step_layout_adapter_changed_by_explicit_input_ABI=True,no_new_queue_wait_or_execution_operation=True,
  no_mutation_or_alias_credit=True,program=pin(a.output/'PROGRAM.json'),run=pin(a.output/'RUN.json'),parent_run=pin(a.run),producer_script=pin(Path(__file__)),rewriter=pin(R/'static_tile_multiprogram_1474'),raw_table_copy=pin(R/'modular_flatbuffer_raw_copy_003.h'),raw_table_override=pin(R/'modular_flatbuffer_raw_override_721.h')))
 print('STATIC_READ_ONLY_TILE_ABI_READY;NOT_QUALIFIED',len(changed),flush=True)
if __name__=='__main__':main()
