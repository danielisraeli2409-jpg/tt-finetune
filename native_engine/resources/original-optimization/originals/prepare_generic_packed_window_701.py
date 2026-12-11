"""Reuse the checked packed-window transport pass for any eligible module geometry."""
import argparse,copy,ctypes,json,os,struct,subprocess
from pathlib import Path
from prepare_packed_window_candidate_663 import window,expected,semantics
from qualify_reporting_followup import sha,save
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
def signed_json(v):
 if isinstance(v,float):return ('f64',struct.pack('<d',v).hex())
 if isinstance(v,dict):return{k:signed_json(x)for k,x in v.items()}
 if isinstance(v,list):return[signed_json(x)for x in v]
 return v
def main():
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a=a.parse_args();assert not a.output.exists()
 run=read(a.run);assert pin(run['program']['path'])==run['program'];program=read(run['program']['path']);assert program['exploratory_candidate']and program['accuracy_status']=='NOT_QUALIFIED_EXPLORATION'
 proof=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(proof['helper']['path'])==proof['helper'];lib=ctypes.CDLL(proof['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
 lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
 a.output.mkdir();changed=[]
 movement={'ToLayoutOp','SliceOp','DeallocateOp','ReshapeOp','ConcatenateHeadsOp','TransposeOp','PermuteOp','GetDeviceOp'}
 for row in program['modules']:
  assert pin(row['image']['path'])=={k:row['image'][k]for k in ['path','sha256']};doc=read(row['metadata']['path']);w=window(doc)
  if w is None or any(op['type_type']not in movement for p in doc['programs']for op in p['operations']):continue
  original=copy.deepcopy(row);target=a.output/f"binary-{row['image']['binary_id']}.ttnn"
  subprocess.run([str(R/'packed_window_before_layout_662'),row['image']['path'],str(target),str(w['start']),str(w['end'])],stdout=subprocess.DEVNULL,check=True)
  assert lib.tt_modular_program_metadata(os.fsencode(target))==0;actual=json.loads(lib.tt_modular_program_metadata_report().decode())
  assert signed_json(semantics(actual))==signed_json(semantics(expected(doc,w))),'UNEXPECTED_BINARY_CHANGE'
  meta=target.with_suffix('.json');save(meta,actual);row['image'].update(pin(target));row['metadata']=pin(meta)
  changed.append(dict(binary_id=row['image']['binary_id'],original=original,candidate=pin(target),window=w,
   original_layout_bytes=w['shape'][0]*w['shape'][1]*2,candidate_layout_bytes=(w['end']-w['start'])*w['shape'][1]*2))
 assert changed
 program.update(numerical_images_modified=True,experimental_layout_transport=True,
  layout_transport_contract='ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED',
  image_replacement_scope='HOST_REVIEWED_TRANSPORT_REWRITES;ALL_NUMERICAL_OPERATIONS_PUBLIC_PORTS_AND_TRAINING_INSTRUCTIONS_UNCHANGED',
  layout_transport_producer=pin(Path(__file__)))
 save(a.output/'PROGRAM.json',program);run['program']=pin(a.output/'PROGRAM.json');run['transport_candidate']=pin(R/'packed_window_before_layout_662.cpp');save(a.output/'RUN.json',run)
 save(a.output/'TRANSPORT_REVIEW.json',dict(status='HOST_STRUCTURE_ONLY;NOT_NUMERICAL_OR_PHYSICAL_ACCEPTANCE',changed=changed,
  changed_modules=len(changed),no_numerical_operation_rewrite=True,signed_zero_JSON_attributes_preserved=True,
  aggregate_distinct_module_input_bytes_before=sum(v['original_layout_bytes']for v in changed),aggregate_distinct_module_input_bytes_after=sum(v['candidate_layout_bytes']for v in changed),
  program=pin(a.output/'PROGRAM.json'),run=pin(a.output/'RUN.json'),parent_run=pin(a.run),rewriter=pin(R/'packed_window_before_layout_662'),producer=pin(Path(__file__))))
 print('GENERIC_PACKED_WINDOW_READY',len(changed),'modules;NO_MODEL_NAME_DISPATCH;NOT acceptance',flush=True)
if __name__=='__main__':main()
