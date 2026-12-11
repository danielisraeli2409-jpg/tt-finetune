"""Keep measured bias/mask reuse while removing the ineffective full K cache."""
import copy,ctypes,hashlib,json,os,re,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
parent=M/'case03-backward-reader-reuse12871/RESULT.json';binding=read(parent);original=read(binding['program']['path']);p=copy.deepcopy(original)
out=M/'case03-compact-bias-cache12875';out.mkdir();toolpath=M/'score-port-tool12861/BUILD.json';tool=read(toolpath);assert tool['exit_code']==0
mb=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');lib=ctypes.CDLL(mb['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
changes=[]
for row in p['modules']:
 doc=read(row['metadata']['path']);selected=[]
 for pi,pr in enumerate(doc['programs']):
  for oi,op in enumerate(pr['operations']):
   if op['type_type']!='GenericOp':continue
   ks=op['type']['program']['kernels']
   if len(ks)!=3 or 'cached_pages=st*dt+st+3'not in ks[0].get('source',''):continue
   reader=ks[0]['source'];match=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader);assert match;st,dt,capacity,bh=map(int,match.groups())
   expected=copy.deepcopy(doc);target=expected['programs'][pi]['operations'][oi]['type']['program'];rr=reader
   old='''        for(uint32_t cached=0;cached<st*dt;++cached)
            noc.async_read(key,CoreLocalMem<uint32_t>(exact_key_cache.get_write_ptr()+cached*4096u),4096,{.page_id=group*st*dt+cached},{});
''';assert rr.count(old)==1;rr=rr.replace(old,'')
   old='noc_async_read(get_noc_addr(exact_key_cache.get_read_ptr()+(ki*dt+d)*4096u),target.get_address(),4096);';assert rr.count(old)==1;rr=rr.replace(old,'noc.async_read(key,target,4096,{.page_id=(group*st+ki)*dt+d},{});')
   for old,new in [('cached_pages=st*dt+st+3','cached_pages=st+3'),('(st*dt+cached)*4096u','cached*4096u'),('(st*dt+st)*4096u','st*4096u'),('(st*dt+ki)*4096u','ki*4096u'),('(st*dt+st+template_id)*4096u','(st+template_id)*4096u')]:
    assert old in rr,old;rr=rr.replace(old,new)
   cache_id=len(target['cbs'])-1;assert cache_id==21
   oldbytes=target['cbs'][cache_id]['total_size'];newbytes=(st+3)*4096;assert oldbytes-newbytes==st*dt*4096
   target['kernels'][0]['source']=rr;target['cbs'][cache_id]['total_size']=newbytes
   selected.append((pi,oi,expected,cache_id,oldbytes,newbytes))
 if not selected:continue
 assert len(selected)==1;pi,oi,expected,cache_id,oldbytes,newbytes=selected[0];before=copy.deepcopy(row);folder=out/f'source-{row["image"]["binary_id"]}';folder.mkdir()
 for i,(a,b)in enumerate(zip(doc['programs'][pi]['operations'][oi]['type']['program']['kernels'],expected['programs'][pi]['operations'][oi]['type']['program']['kernels'],strict=True)):
  (folder/f'{i}-before.cpp').open('x').write(a['source']);(folder/f'{i}-after.cpp').open('x').write(b['source'])
 image=out/f'module-{row["image"]["binary_id"]}.ttnn';subprocess.run([tool['helper']['path'],row['image']['path'],str(image),tool['schema']['path'],str(folder),str(newbytes),str(cache_id)],check=True)
 assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report());assert signed_json(semantics(actual))==signed_json(semantics(expected))
 metadata=image.with_suffix('.json');metadata.open('x').write(json.dumps(actual,indent=2)+'\n');row['image'].update(pin(image));row['metadata']=pin(metadata)
 changes.append(dict(original=before,candidate=copy.deepcopy(row),source_compute_writer_and_all_precision_verbatim=True,only_ineffective_key_retention_removed_and_original_key_reader_restored=True,cache_bytes_before=oldbytes,cache_bytes_after=newbytes,L1_CB_bytes_saved_per_core=oldbytes-newbytes))
assert changes;inverse=copy.deepcopy(p)
for c in changes:inverse['modules'][inverse['modules'].index(c['candidate'])]=c['original']
assert inverse==original
pp=out/'PROGRAM.json';pp.open('x').write(json.dumps(p,indent=2)+'\n');proof=out/'COMPACT_BIAS_CACHE_PROOF.json';proof.open('x').write(json.dumps(dict(parent=pin(parent),original_program=binding['program'],program=pin(pp),changes=changes,tool_build=pin(toolpath),producer=pin(__file__),inverse_original_program_exact=True,status='EXPERIMENTAL;MODEL_AND_PHYSICAL_ACCEPTANCE_PENDING'),indent=2)+'\n')
binding.update(program=pin(pp),compact_bias_cache_parent=pin(parent),compact_bias_cache_proof=pin(proof));(out/'RESULT.json').open('x').write(json.dumps(binding,indent=2)+'\n');print('COMPACT_BIAS_CACHE_READY',len(changes),'MODEL_UNTESTED')
