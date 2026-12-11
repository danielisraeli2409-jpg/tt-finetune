"""Bind the existing source-exact sparse-page transport candidate to real images."""
import argparse,copy,ctypes,hashlib,json,os,subprocess
from pathlib import Path
from reuse_attention_q_dy_braced13034 import transform
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json

R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())

def main():
 ap=argparse.ArgumentParser()
 for key in ['binding','output']:ap.add_argument('--'+key,type=Path,required=True)
 a=ap.parse_args();assert not a.output.exists()
 available=int(next(x for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')).split()[1])/1048576
 assert available>=14,'HOST RESOURCE LIMIT: preparation plus10GiB headroom'
 binding=read(a.binding);assert pin(binding['program']['path'])==binding['program']
 original=read(binding['program']['path']);program=copy.deepcopy(original)
 toolpath=M/'literal-reader-tool12935/BUILD.json';tool=read(toolpath);assert tool['exit_code']==0
 metadata_build=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')
 for k in ['helper','qualified_runtime']:assert pin(metadata_build[k]['path'])==metadata_build[k]
 lib=ctypes.CDLL(metadata_build['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
 lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
 lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
 a.output.mkdir();changes=[]
 for row in program['modules']:
  doc=read(row['metadata']['path']);selections=[]
  for pi,p in enumerate(doc['programs']):
   for oi,op in enumerate(p['operations']):
    if op['type_type']!='GenericOp':continue
    for ki,k in enumerate(op['type']['program']['kernels']):
     if k['source_type']!='SOURCE_CODE':continue
     rewritten=transform(k['source'],op['type']['program'])
     if rewritten is not None:selections.append((pi,oi,ki,rewritten))
  if not selections:continue
  assert len(selections)==1
  pi,oi,ki,(source,proof)=selections[0];before=copy.deepcopy(row);expected=copy.deepcopy(doc)
  old=expected['programs'][pi]['operations'][oi]['type']['program']['kernels'][ki]['source']
  expected['programs'][pi]['operations'][oi]['type']['program']['kernels'][ki]['source']=source
  folder=a.output/f'source-{row["image"]["binary_id"]}';folder.mkdir()
  bp=folder/'before.cpp';zp=folder/'after.cpp';bp.write_text(old);zp.write_text(source)
  image=a.output/f'module-{row["image"]["binary_id"]}.ttnn'
  assert pin(row['image']['path'])['sha256']==row['image']['sha256']
  subprocess.run([tool['helper']['path'],row['image']['path'],str(image),tool['schema']['path'],str(bp),str(zp)],check=True,stdout=subprocess.DEVNULL)
  assert lib.tt_modular_program_metadata(os.fsencode(image))==0
  actual=json.loads(lib.tt_modular_program_metadata_report())
  assert signed_json(semantics(actual))==signed_json(semantics(expected)),'NON_READER_FIELD_CHANGED'
  metadata=image.with_suffix('.json');metadata.write_text(json.dumps(actual,indent=2)+'\n')
  row['image'].update(pin(image));row['metadata']=pin(metadata)
  changes.append(dict(original=before,candidate=copy.deepcopy(row),reader_before=pin(bp),reader_after=pin(zp),geometry_proof=proof,
   all_compute_writer_CB_layout_ports_and_scalar_fields_unchanged=True))
 assert changes
 inverse=copy.deepcopy(program)
 for c in changes:inverse['modules'][inverse['modules'].index(c['candidate'])]=c['original']
 assert inverse==original
 pp=a.output/'PROGRAM.json';pp.write_text(json.dumps(program,indent=2)+'\n')
 proof=a.output/'READER_TRANSPORT_PROOF.json';proof.write_text(json.dumps(dict(parent=pin(a.binding),original_program=binding['program'],program=pin(pp),changes=changes,tool_build=pin(toolpath),producer=pin(__file__),transformer=pin(R/'reuse_attention_q_dy_braced13034.py'),inverse_original_program_exact=True,no_model_name_dispatch=True,no_new_allocation_or_FP_math_or_reduction_change=True,actual_speed_and_model_accuracy='PENDING'),indent=2)+'\n')
 binding.update(program=pin(pp),attention_channel_parent=pin(a.binding),attention_channel_proof=pin(proof))
 (a.output/'RESULT.json').write_text(json.dumps(binding,indent=2)+'\n')
 print('SPARSE_SCATTER_READER_IMAGES_READY',len(changes),'FULL_STEP_MEASUREMENT_PENDING',flush=True)

if __name__=='__main__':main()
