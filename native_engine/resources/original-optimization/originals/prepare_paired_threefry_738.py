"""Deduplicate the existing pure-integer ThreeFry pair, without changing RNG.

Even/odd physical output rows use the identical counter and opposite outputs of
one ThreeFry invocation. All coordinates, uint32 arithmetic, state advance,
uniform conversion, core placement, CBs and writer ownership are preserved.
Only the exact recognized high23 source is eligible. No model-name dispatch.
"""
import argparse,copy,ctypes,json,os,re,subprocess
from pathlib import Path
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
from qualify_reporting_followup import sha,save
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
CONTRACT='ALIGNED_PACKED_WINDOWS_AND_EXACT_PAIRED_THREEFRY_ROWS;UNCHANGED_RNG_AND_TRAINING_CONTRACT'
def paired(source):
 shape=re.search(r'constexpr uint32_t rows = (\d+), columns = (\d+), jobs = (\d+);',source)
 if not shape or 'Explicit ThreeFry2x32-20'not in source:return None
 rows,columns,jobs=map(int,shape.groups())
 assert rows%32==columns%32==0 and rows*columns<=2**20 and jobs==rows*columns//1024
 a='for (uint32_t r=0; r<32; ++r)';b='for (uint32_t r=0; r<32; r+=2)'
 old='output[physical] = uniform_f32_bits((row&1u) ? b : a);'
 new='output[physical] = uniform_f32_bits(a);\n                output[physical+16] = uniform_f32_bits(b);'
 if source.count(a)!=1 or source.count(old)!=1:return None
 assert source.count('const uint32_t row = tile_row*32 + r;')==1
 assert source.count('const uint32_t low = count0 + (row/2)*columns + column;')==1
 assert source.count('const uint32_t physical=(r/16)*512+(c/16)*256+(r%16)*16+c%16;')==1
 result=source.replace(a,b).replace(old,new)
 assert result.replace(b,a).replace(new,old)==source
 return result,dict(rows=rows,columns=columns,jobs=jobs,pair_evaluations_before=rows*columns,pair_evaluations_after=rows*columns//2)
def main():
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a=a.parse_args()
 assert not a.output.exists();run=read(a.run);assert pin(run['program']['path'])==run['program'];p=read(run['program']['path'])
 assert p['exploratory_candidate']and p['layout_transport_contract']=='ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED'
 proof=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(proof['helper']['path'])==proof['helper']
 lib=ctypes.CDLL(proof['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
 a.output.mkdir();changes=[]
 for row in p['modules']:
  for key in ('image','metadata'):assert pin(row[key]['path'])=={k:row[key][k]for k in ('path','sha256')}
  d=read(row['metadata']['path']);hits=[]
  for pi,pg in enumerate(d['programs']):
   for oi,op in enumerate(pg['operations']):
    if op['type_type']!='GenericOp':continue
    for ki,k in enumerate(op['type']['program']['kernels']):
     result=paired(k.get('source',''))
     if result:hits.append((pi,oi,ki,result))
  if not hits:continue
  expected=copy.deepcopy(d);bid=row['image']['binary_id'];original=copy.deepcopy(row);groups={};kernels=[]
  for pi,oi,ki,(source,geometry) in hits:
   original_source=expected['programs'][pi]['operations'][oi]['type']['program']['kernels'][ki]['source']
   expected['programs'][pi]['operations'][oi]['type']['program']['kernels'][ki]['source']=source
   assert original_source not in groups or groups[original_source]==source
   groups[original_source]=source;kernels.append(dict(program=pi,operation=oi,kernel=ki,geometry=geometry))
  current=row['image']['path'];source_files=[]
  for index,(before_text,after_text) in enumerate(groups.items()):
   prefix=a.output/f'binary-{bid}-source-{index}'
   before=prefix.with_suffix('.before.cpp');after=prefix.with_suffix('.paired.cpp');before.write_text(before_text);after.write_text(after_text)
   target=prefix.with_suffix('.ttnn')
   subprocess.run([str(R/'replace_kernel_source_747'),str(current),str(target),str(M/'ttnn-opaque-programs-001/qualified_schema.bfbs'),str(before),str(after)],stdout=subprocess.DEVNULL,check=True)
   current=target;source_files.append(dict(before=pin(before),after=pin(after)))
  target=Path(current)
  assert lib.tt_modular_program_metadata(os.fsencode(target))==0;actual=json.loads(lib.tt_modular_program_metadata_report().decode())
  assert signed_json(semantics(actual))==signed_json(semantics(expected)),'UNEXPECTED_IMAGE_OR_SIGNED_ATTRIBUTE_CHANGE'
  meta=target.with_suffix('.json');save(meta,actual);row['image'].update(pin(target));row['metadata']=pin(meta)
  changes.append(dict(binary_id=bid,kernels=kernels,original=original,candidate=pin(target),source_files=source_files))
 assert changes
 p.update(experimental_integer_kernel_schedule=True,layout_transport_contract=CONTRACT,
  image_replacement_scope='PACKED_WINDOW_TRANSPORT_PLUS_DEDUPLICATED_PURE_UINT32_THREEFRY_PAIR;RNG_STATE_AND_ALL_OTHER_NUMERICAL_OPERATIONS_UNCHANGED',
  integer_schedule_producer=pin(Path(__file__)))
 save(a.output/'PROGRAM.json',p);run['program']=pin(a.output/'PROGRAM.json');save(a.output/'RUN.json',run)
 save(a.output/'INTEGER_SCHEDULE_REVIEW.json',dict(status='HOST_STRUCTURE_AND_COORDINATE_PROOF;NOT_NUMERICAL_OR_PHYSICAL_ACCEPTANCE',changes=changes,
  changed_modules=len(changes),parent_run=pin(a.run),program=pin(a.output/'PROGRAM.json'),run=pin(a.output/'RUN.json'),
  no_new_seed_counter_uniform_conversion_CB_layout_port_or_queue_operation=True,pair_row_mapping='even r and r+1 share counter; TILE face offset for r+1 is exactly +16',
  runtime_RNG_owner_and_state_advance_unchanged=True,rewriter=pin(R/'replace_kernel_source_747'),raw_copier=pin(R/'modular_flatbuffer_raw_string_override_736.h'),producer=pin(Path(__file__))))
 print('PAIRED_THREEFRY_EXPLORATORY_MODULES',len(changes),'NOT_ACCEPTANCE',flush=True)
if __name__=='__main__':main()
