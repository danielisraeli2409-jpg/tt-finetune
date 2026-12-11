"""Distribute independent ordinal-attention output rows; preserve inner math.

Each reader/compute/writer uses the same logical worker index. Forward rows,
query-head groups, or KV key-row tiles have one exclusive owner. No numerical
expression, reduction order, RNG addressing, precision flag, tensor port or
DRAM allocation changes. This creates an isolated, unaccepted schedule variant.
"""
import argparse,copy,hashlib,json,re,subprocess
from pathlib import Path
from qualify_reporting_followup import sha,save
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
def once(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def grid(jobs,gx,gy):
 return max(((x,y)for x in range(1,gx+1)for y in range(1,gy+1)if x*y<=jobs),key=lambda v:(v[0]*v[1],-abs(v[0]-v[1])))
def transform(descriptor,gx,gy):
 before=copy.deepcopy(descriptor);ks=descriptor['kernels'];assert len(ks)==3 and not descriptor['semaphores']
 assert [k['config_type']for k in ks]==['ReaderKernelConfig','ComputeKernelConfig','WriterKernelConfig']
 assert all(k['source_type']=='SOURCE_CODE'and k['rt_args']==[]for k in ks)
 src=[k['source']for k in ks];reader,compute,writer=src
 assert 'prepare_ordinal_probability('in reader and 'ordinal_next_state('in reader and 'threefry('not in reader
 m=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader);assert m
 st,dt,capacity,bh=map(int,m.groups());assert st>0 and dt>0 and capacity>=dt
 if 'for (uint32_t job=0;job<bh*st;++job)'in reader:
  role='forward';axis='job';groups=bh;jobs=groups*st;per_row=dt
 else:
  m=re.search(r'#if (\d) != 0',reader);assert m and int(m[1])in(0,1,2);phase=int(m[1]);role=['row_correction','dq','dkdv'][phase]
  m=re.search(r'for \(uint32_t group=0;group<([^;]+);\+\+group\)',reader);assert m
  groups=bh if m[1]=='bh'else int(m[1].removesuffix('u'));assert groups>0
  axis='group'if groups>=st else'outer';jobs=groups if axis=='group'else st;per_row=1 if phase==0 else dt
  assert 'for (uint32_t outer=0;outer<st;++outer)'in reader and 'for (uint32_t outer=0;outer<st;++outer)'in compute
 x,y=grid(jobs,gx,gy);workers=x*y;assert workers>1
 cores=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=x-1,y=y-1))])
 original_cores=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=0,y=0))])
 assert all(k['core_ranges']==original_cores for k in ks)and all(cb['core_range']==original_cores for cb in descriptor['cbs'])
 edits=[[]for _ in src]
 def edit(i,a,b):src[i]=once(src[i],a,b);edits[i].append((a,b))
 declaration=f'\n    const uint32_t ordinal_row_worker=get_absolute_logical_y()*{x}u+get_absolute_logical_x();'
 for i in range(3):edit(i,'void kernel_main() {','void kernel_main() {'+declaration)
 if axis=='job':
  edit(0,'for (uint32_t job=0;job<bh*st;++job)',f'for (uint32_t job=ordinal_row_worker;job<bh*st;job+={workers}u)')
  edit(1,f'for (uint32_t job=0;job<{bh}u*st;++job)',f'for (uint32_t job=ordinal_row_worker;job<{bh}u*st;job+={workers}u)')
  owner=f'(tile/{dt}u)%{workers}u'
 else:
  if axis=='group':
   for i in [0,1]:
    m=re.search(r'for \(uint32_t group=0;group<([^;]+);\+\+group\)',src[i]);assert m
    edit(i,m[0],f'for (uint32_t group=ordinal_row_worker;group<{m[1]};group+={workers}u)')
   owner=f'(tile/{st*per_row}u)%{workers}u'
  else:
   for i in [0,1]:edit(i,'for (uint32_t outer=0;outer<st;++outer)',f'for (uint32_t outer=ordinal_row_worker;outer<st;outer+={workers}u)')
   owner=f'((tile/{per_row}u)%{st}u)%{workers}u'
 marker=(f'for (uint32_t tile=0;tile<{groups}u*{st}u'+(''if role=='row_correction'else f'*{dt}u')+';++tile) {')
 edit(2,marker,marker+f'\n        if({owner}!=ordinal_row_worker)continue;')
 for i in range(3):
  inverse=src[i]
  for a,b in reversed(edits[i]):inverse=once(inverse,b,a)
  assert inverse==ks[i]['source']
  ks[i]['source']=src[i];ks[i]['core_ranges']=copy.deepcopy(cores)
 for cb in descriptor['cbs']:cb['core_range']=copy.deepcopy(cores)
 inverse=copy.deepcopy(descriptor)
 for i in range(3):inverse['kernels'][i]['source']=before['kernels'][i]['source'];inverse['kernels'][i]['core_ranges']=copy.deepcopy(original_cores)
 for cb in inverse['cbs']:cb['core_range']=copy.deepcopy(original_cores)
 assert inverse==before
 # Every physical output tile is covered once, in its original per-owner order.
 pages=groups*st*per_row;owned=[[]for _ in range(workers)]
 for g in range(groups):
  for outer in range(st):
   who=(g*st+outer)%workers if axis=='job'else(g%workers if axis=='group'else outer%workers)
   for d in range(per_row):owned[who].append((g*st+outer)*per_row+d)
 assert sorted(t for v in owned for t in v)==list(range(pages))and all(v==sorted(set(v))for v in owned)
 return dict(role=role,axis=axis,st=st,dt=dt,groups=groups,workers=workers,grid=[x,y],output_tiles=pages,
  L1_CB_bytes_per_core=sum(c['total_size']for c in before['cbs']),all_output_tiles_have_one_exclusive_owner=True,
  all_inner_reduction_and_RNG_expressions_literal=True,inverse_schedule_and_core_only_rewrite_exact=True,
  edits=[[(a,b)for a,b in v]for v in edits])
def main():
 ap=argparse.ArgumentParser()
 for k in ['run','source-matches','output']:ap.add_argument('--'+k,type=Path,required=True)
 ap.add_argument('--max-grid-x',type=int,required=True);ap.add_argument('--max-grid-y',type=int,required=True);ap.add_argument('--phase',choices=['all','dkdv'],default='all');a=ap.parse_args()
 assert 0<a.max_grid_x<=11 and 0<a.max_grid_y<=10
 old=read(a.run);assert old['runtime_steps']==5 and old['program']==pin(old['program']['path'])and old['post_training_observation_tail_omitted_for_profile_only']
 p=read(old['program']['path']);before=copy.deepcopy(p);matches=read(a.source_matches)['rows'];assert len(matches)==4
 schema=read(M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json')
 for key in ['raw_BFBS','flatc']:assert schema[key]==pin(schema[key]['path'])
 assert not a.output.exists();a.output.mkdir();proofs=[]
 for match in matches:
  module,=[x for x in p['modules']if x['image']['binary_id']==match['binary_id']]
  assert module['image']==match['image']and module['metadata']==match['metadata']
  assert module['metadata']==pin(module['metadata']['path'])and module['image']['sha256']==sha(module['image']['path'])
  folder=a.output/f"module-{match['binary_id']}";folder.mkdir()
  subprocess.run([schema['flatc']['path'],'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(folder),schema['raw_BFBS']['path'],'--',module['image']['path']],check=True,capture_output=True)
  original_path=folder/(Path(module['image']['path']).stem+'.json');doc=read(original_path);op=doc['programs'][match['program']]['operations'][match['operation']]
  assert op['type_type']=='GenericOp';descriptor=op['type']['program'];assert [hashlib.sha256(k['source'].encode()).hexdigest()for k in descriptor['kernels']]==match['source_hashes']
  original_doc=copy.deepcopy(doc);proof=transform(descriptor,a.max_grid_x,a.max_grid_y)
  if a.phase!='all'and proof['role']!=a.phase:continue
  # Reversibility covers every unchanged root/program/port/operation field.
  inverse=copy.deepcopy(doc);inverse['programs'][match['program']]['operations'][match['operation']]=original_doc['programs'][match['program']]['operations'][match['operation']];assert inverse==original_doc
  path=folder/'row-parallel.json';save(path,doc)
  subprocess.run([schema['flatc']['path'],'--binary','--strict-json','--size-prefixed','-o',str(folder),schema['raw_BFBS']['path'],str(path)],check=True,capture_output=True)
  image=path.with_suffix('.ttnn');decoded=folder/'roundtrip';decoded.mkdir()
  subprocess.run([schema['flatc']['path'],'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(decoded),schema['raw_BFBS']['path'],'--',str(image)],check=True,capture_output=True)
  assert read(decoded/'row-parallel.json')==doc
  before_op=original_doc['programs'][match['program']]['operations'][match['operation']]
  assert op['type']['io_tensors']==before_op['type']['io_tensors']and op['type']['additional_args']==before_op['type']['additional_args']
  proofs.append(dict(binary_id=match['binary_id'],original_image=module['image'],original_metadata=module['metadata'],variant=pin(image),variant_metadata=pin(path),**proof))
  module.update(image=dict(binary_id=match['binary_id'],**pin(image)),metadata=pin(path))
 assert proofs and(p['blocks']==before['blocks'])and(p['initializers']==before['initializers'])
 p['numerical_images_modified']=True;p['experimental_independent_ordinal_rows']=dict(contract='INDEPENDENT_OUTPUT_ROW_OWNERS_V1',source_matches=pin(a.source_matches),producer=pin(__file__),new_acceptance=False)
 save(a.output/'PROGRAM.json',p);run=copy.deepcopy(old);run.update(program=pin(a.output/'PROGRAM.json'),parent_literal_profile5=pin(a.run),accuracy_status='UNQUALIFIED_PARALLEL_SCHEDULE_CANDIDATE;FINAL_GATES_PENDING')
 save(a.output/'SCHEDULE_PROOF.json',dict(status='HOST_SCHEDULE_AND_DISJOINT_PHYSICAL_TILE_OWNERSHIP_ONLY;DEVICE_PENDING',parent_run=pin(a.run),parent_program=old['program'],program=pin(a.output/'PROGRAM.json'),variants=proofs,
  no_model_name_selection=True,no_new_DRAM_tensor_or_alias_or_readonly_credit=True,training_blocks_ports_initializers_and_precision_unchanged=True,producer=pin(__file__),schema_binding=pin(M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json')))
 run['row_schedule_proof']=pin(a.output/'SCHEDULE_PROOF.json');save(a.output/'RUN.json',run)
 print('INDEPENDENT_ORDINAL_OUTPUT_ROWS_COMPILED',[(p['role'],p['axis'],p['workers'])for p in proofs],'DEVICE_PENDING',flush=True)
if __name__=='__main__':main()
