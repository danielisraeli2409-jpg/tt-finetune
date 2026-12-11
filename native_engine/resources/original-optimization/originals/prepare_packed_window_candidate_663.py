"""Geometry-only experimental transport pass, preserving numerical operations.

Reuse the resident packed-reader principle with the current RowMajor ABI:
select a bank-aware word window before existing TTNN tilize. Never apply the
old TILE-page byte offset to a RowMajor port. No production source is edited.
"""
from pathlib import Path
import copy,ctypes,json,os,subprocess
from qualify_reporting_followup import sha,save
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
def refs(v):
 if isinstance(v,dict):
  if 'global_id'in v and 'desc'in v:yield v
  else:
   for x in v.values():yield from refs(x)
 elif isinstance(v,list):
  for x in v:yield from refs(x)
def window(doc):
 if len(doc['programs'])!=1:return None
 p=doc['programs'][0];o=p['operations']
 if len(p['inputs'])!=1 or len(o)<6 or [x['type_type']for x in o[:4]]!=['ToLayoutOp','DeallocateOp','SliceOp','DeallocateOp']:return None
 layout=o[0]['type'];prefix=o[2]['type'];original=p['inputs'][0]
 if layout['layout']!='Tile'or layout['dtype']is not None or layout['in']!=original:return None
 shape=original['desc']['shape'];mem=original['desc']['layout']['memory_desc']
 if len(shape)!=2 or shape[1]%32 or mem['data_type']!='BFloat16'or mem['tile_shape']!={'x':1,'y':1}:return None
 if mem['storage_type']!='Device'or mem['memory_config']!={'buffer_type':'DRAM','tensor_memory_layout':'Interleaved'}:return None
 if original['desc']['shard_status']!='Unsharded'or original['desc']['mesh_shape']!=[1,1]:return None
 if prefix['params_type']!='SliceStaticOpParams'or prefix['params']['begins']!=[0,0]or prefix['step']!=[1,1]:return None
 if prefix['params']['ends'][1]!=shape[1]or prefix['in']!=layout['out']:return None
 ids=[original['global_id'],layout['out']['global_id'],prefix['out']['global_id']]
 if o[1]['type']!={'in':original,'force':False}or o[3]['type']!={'in':layout['out'],'force':False}:return None
 if any(r['global_id']in ids for r in p['outputs']):return None
 uses=[]
 for j,x in enumerate(o[4:],4):
  hits=[r for r in refs(x['type'])if r['global_id']in ids]
  if not hits:continue
  if any(r['global_id']!=ids[2]or r!=prefix['out']for r in hits):return None
  if x['type_type']=='DeallocateOp'and len(hits)==1 and not x['type']['force']:continue
  s=x['type']
  if x['type_type']!='SliceOp'or len(hits)!=1 or s['in']!=prefix['out']or s['params_type']!='SliceStaticOpParams'or s['step']!=[1,1]:return None
  a,b=s['params']['begins'],s['params']['ends']
  if len(a)!=2 or len(b)!=2 or not(0<=a[0]<b[0]<=prefix['params']['ends'][0]and 0<=a[1]<b[1]<=shape[1]):return None
  uses.append(j)
 if not uses:return None
 start=min(o[j]['type']['params']['begins'][0]for j in uses)//32*32
 end=(max(o[j]['type']['params']['ends'][0]for j in uses)+31)//32*32
 if end>prefix['params']['ends'][0]or (end-start)*4>=shape[0]:return None
 return dict(start=start,end=end,uses=uses,shape=shape,ids=ids)
def expected(doc,w):
 d=copy.deepcopy(doc);p=d['programs'][0];o=p['operations'];layout=copy.deepcopy(o[0]['type']);prefix=copy.deepcopy(o[2]['type'])
 row=copy.deepcopy(layout['in']);row['global_id']=layout['out']['global_id'];row['desc']['shape']=[w['end']-w['start'],w['shape'][1]];row['desc']['local_shape']=row['desc']['shape']
 tiled=copy.deepcopy(prefix['out']);tiled['desc']['shape']=row['desc']['shape'];tiled['desc']['local_shape']=row['desc']['shape']
 prefix['in']=layout['in'];prefix['out']=row;prefix['params']={'begins':[w['start'],0],'ends':[w['end'],w['shape'][1]]}
 layout['in']=row;layout['out']=tiled
 o[0]['type_type']='SliceOp';o[0]['type']=prefix;o[2]['type_type']='ToLayoutOp';o[2]['type']=layout;o[3]['type']['in']=row
 for j in range(4,len(o)):
  x=o[j]
  if x['type_type']=='SliceOp'and x['type']['in']['global_id']==w['ids'][2]:
   x['type']['in']=tiled;x['type']['params']['begins'][0]-=w['start'];x['type']['params']['ends'][0]-=w['start']
  elif x['type_type']=='DeallocateOp'and x['type']['in']['global_id']==w['ids'][2]:x['type']['in']=tiled
 return d
def semantics(doc):
 d=copy.deepcopy(doc)
 for k in ['original_runtime_JSON','nonfinite_literals_tagged_for_analysis_only']:d.pop(k,None)
 for p in d['programs']:
  for o in p['operations']:o.pop('debug_info',None);o.pop('loc_info',None)
 return d
def main():
 out=M/'xglm-packed-window-exploratory-663';assert not out.exists();out.mkdir()
 program=read(M/'xglm-output-tiles-cpp-exploratory-649/PROGRAM.json')
 proof=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')
 assert pin(proof['helper']['path'])==proof['helper'];lib=ctypes.CDLL(proof['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
 lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
 lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
 changed=[]
 for module in program['modules']:
  assert pin(module['image']['path'])=={k:module['image'][k]for k in ['path','sha256']}
  doc=read(module['metadata']['path']);w=window(doc)
  if w is None:continue
  target=out/('binary-'+str(module['image']['binary_id'])+'.ttnn')
  subprocess.run([str(R/'packed_window_before_layout_662'),module['image']['path'],str(target),str(w['start']),str(w['end'])],check=True,stdout=subprocess.DEVNULL)
  assert lib.tt_modular_program_metadata(os.fsencode(target))==0
  raw=lib.tt_modular_program_metadata_report().decode();actual=json.loads(raw)
  assert semantics(actual)==semantics(expected(doc,w)),('UNEXPECTED_IMAGE_CHANGE',target)
  metadata=out/(target.stem+'.json');save(metadata,actual)
  changed.append(dict(binary_id=module['image']['binary_id'],original=copy.deepcopy(module),candidate=pin(target),window=w,
   original_layout_bytes=w['shape'][0]*w['shape'][1]*2,candidate_layout_bytes=(w['end']-w['start'])*w['shape'][1]*2,
   every_other_operation_output_port_arithmetic_attribute_and_lifetime_unchanged=True))
  module['image'].update(pin(target));module['metadata']=pin(metadata)
 assert len(changed)==144
 program.update(numerical_images_modified=True,experimental_layout_transport=True,
  layout_transport_contract='ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED',
  layout_transport_producer=pin(Path(__file__)),historical_resident_mechanism='packed mutable-state window consumed before unnecessary layout traffic')
 save(out/'PROGRAM.json',program)
 run=read(M/'xglm-output-tiles-cpp-exploratory-649/RUN.json');run['program']=pin(out/'PROGRAM.json');run['transport_candidate']=pin(R/'packed_window_before_layout_662.cpp');save(out/'RUN.json',run)
 save(out/'TRANSPORT_REVIEW.json',dict(status='HOST_STRUCTURE_ONLY;NOT_NUMERICAL_OR_PHYSICAL_ACCEPTANCE',changed=changed,
  no_numerical_kernel_rewrite=True,all_public_port_ABIs_and_training_instructions_unchanged=True,
  qualified_runtime_schema=actual['schema_hash'],rewriter=pin(R/'packed_window_before_layout_662'),rewriter_source=pin(R/'packed_window_before_layout_662.cpp'),
  producer=pin(Path(__file__)),program=pin(out/'PROGRAM.json'),run=pin(out/'RUN.json')))
 assert not any(os.readlink(p).startswith('/dev/tenstorrent/')for p in Path('/proc/self/fd').iterdir()if p.exists())
 print('HOST_ONLY_TRANSPORT_CANDIDATE',len(changed),'modules; no numerical qualification',flush=True)
if __name__=='__main__':main()
