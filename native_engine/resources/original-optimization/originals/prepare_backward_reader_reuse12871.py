"""Reuse exact mask templates and expand bias by local NoC byte copies."""
import copy,ctypes,hashlib,json,os,re,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def active_source(text):
 out=[];stack=[];active=True
 for line in text.splitlines():
  st=line.strip()
  if st.startswith(('#if ','#elif ')):
   x=re.fullmatch(r'#(if|elif)\s+(\d+)\s*(==|!=)\s*(\d+)',st);assert x,st;test=(int(x[2])==int(x[4]))==(x[3]=='==')
   if x[1]=='if':stack.append((active,test));active=active and test
   else:parent,taken=stack[-1];active=parent and not taken and test;stack[-1]=(parent,taken or test)
  elif st=='#else':parent,taken=stack[-1];active=parent and not taken;stack[-1]=(parent,True)
  elif st=='#endif':parent,_=stack.pop();active=parent
  elif active:out.append(line)
 assert not stack
 return re.sub(r'//[^\n]*|/\*.*?\*/','','\n'.join(out),flags=re.S)
parent=M/'case03-cached-attention-transport12859/RESULT.json';binding=read(parent);original=read(binding['program']['path']);p=copy.deepcopy(original)
out=M/'case03-backward-reader-reuse12871';out.mkdir();toolpath=M/'score-port-tool12861/BUILD.json';tool=read(toolpath);assert tool['exit_code']==0
mb=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');lib=ctypes.CDLL(mb['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
# Independent byte-copy oracle, including every BF16 high-word encoding and
# arbitrary low mantissa bits, validates the overlapping final-row schedule.
import numpy as np
indices=np.arange(1024);columns=((indices//256)%2)*16+indices%16
allwords=np.arange(65536,dtype=np.uint32)<<np.uint32(16)
allwords=np.concatenate([allwords,np.random.default_rng(12871).integers(0,2**32,1024,dtype=np.uint32)])
for at in range(0,len(allwords),32):
 keys=allwords[at:at+32];assert len(keys)==32
 data=np.zeros(1024,dtype=np.uint32);data[992:1024]=keys
 for face in range(4):
  for rowid in range(16):
   if face==3 and rowid>=14:continue
   start=face*256+rowid*16;source=992+(face%2)*16;data[start:start+16]=data[source:source+16].copy()
 data[992:1008]=data[1008:1024].copy()
 assert np.array_equal(data,keys[columns])
host=dict(all_65536_BF16_high_word_patterns_and1024_arbitrary_F32_words_exact=True,local_NoC_copy_order_preserves_source_until_real_read_barrier=True,source_words=len(allwords))
changes=[]
for row in p['modules']:
 doc=read(row['metadata']['path']);selected=[]
 for pi,pr in enumerate(doc['programs']):
  for oi,op in enumerate(pr['operations']):
   if op['type_type']!='GenericOp':continue
   ks=op['type']['program']['kernels']
   if len(ks)!=3 or not all(k['source_type']=='SOURCE_CODE'for k in ks):continue
   reader,compute,writer=[k['source']for k in ks]
   if 'void score_tile()'not in compute or 'const uint32_t qi=('not in reader or 'retained_mask(23),retained_key(22)'not in reader:continue
   if 'constexpr uint32_t window=0;'not in reader:continue
   cbs=op['type']['program']['cbs'];available=[]
   for index in [30,22]:
    text='\n'.join(active_source(s.replace(',retained_key(22)','')if index==22 else s)for s in [reader,compute,writer])
    if not re.search(r'\b'+str(index)+r'\b',text):available.append(index)
   assert available,'NO_PROVEN_UNUSED_CB';cache_id=available[0]
   assert cbs[cache_id]['formats']==[dict(buffer_index=cache_id,dtype='Float32',page_size=4096)]
   expected=copy.deepcopy(doc);target=expected['programs'][pi]['operations'][oi]['type']['program'];rr=reader
   if cache_id==22:rr=rr.replace(',retained_key(22)','')
   anchor='    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<18,ckernel::PoolType::SUM,ckernel::ReduceDim::REDUCE_ROW>();';assert rr.count(anchor)==1
   rr=rr.replace(anchor,anchor+'''
    CircularBuffer immutable_mask_templates(@ID@);
    immutable_mask_templates.reserve_back(3);
    volatile tt_l1_ptr uint32_t* templates=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(immutable_mask_templates.get_write_ptr());
    for(uint32_t i=0;i<1024;++i){
        const uint32_t face=i/256;
        const uint32_t row=(face/2)*16+(i%256)/16;
        const uint32_t col=(face%2)*16+i%16;
        templates[i]=0u;templates[1024+i]=0xff7f0000u;
        templates[2048+i]=(col<=row)?0u:0xff7f0000u;
    }
    immutable_mask_templates.push_back(3);immutable_mask_templates.wait_front(3);
'''.replace('@ID@',str(cache_id)))
   old='''                    for(uint32_t i=0;i<1024;++i){
                        const uint32_t col=((i/256)%2)*16+i%16;data[i]=keys[col];
                    }''';assert rr.count(old)==1
   rr=rr.replace(old,'''                    // Same page, byte transport only. Stage32 captured keys
                    // in its final128bytes. All62 nonoverlapping row copies
                    // complete before overwriting the first source half.
                    for(uint32_t j=0;j<32;++j)data[992+j]=keys[j];
                    const uint32_t page=mask.get_write_ptr();
                    for(uint32_t face=0;face<4;++face)for(uint32_t r=0;r<16;++r){
                        if(face==3&&r>=14)continue;
                        noc_async_read(get_noc_addr(page+(992+(face%2)*16)*4u),page+(face*256+r*16)*4u,64);
                    }
                    noc.async_read_barrier();
                    noc_async_read(get_noc_addr(page+1008*4u),page+992*4u,64);
                    noc.async_read_barrier();''')
   a=rr.index('                volatile tt_l1_ptr uint32_t* first=');b=rr.index('                mask.push_back(1);',a)
   kind=re.search(r'#if (\d+) != 0',reader);assert kind
   rr=rr[:a]+'''                const uint32_t template_id=(!causal||ki<qi)?0u:((ki>qi)?1u:2u);
                const uint64_t template_source=get_noc_addr(immutable_mask_templates.get_read_ptr()+template_id*4096u);
                noc_async_read(template_source,mask.get_write_ptr(),4096);
#if @KIND@ != 0
                noc_async_read(template_source,retained_mask.get_write_ptr(),4096);
#endif
                noc.async_read_barrier();
'''.replace('@KIND@',kind[1])+rr[b:]
   at=rr.rfind('}');rr=rr[:at]+'    immutable_mask_templates.pop_front(3);\n'+rr[at:]
   target['kernels'][0]['source']=rr;target['cbs'][cache_id]['total_size']=12288
   assert sum(cb['total_size']for cb in target['cbs'])+128*1024<=1395968
   selected.append((pi,oi,expected,cache_id))
 if not selected:continue
 assert len(selected)==1;pi,oi,expected,cache_id=selected[0];before=copy.deepcopy(row);folder=out/f'source-{row["image"]["binary_id"]}';folder.mkdir()
 for i,(a,b)in enumerate(zip(doc['programs'][pi]['operations'][oi]['type']['program']['kernels'],expected['programs'][pi]['operations'][oi]['type']['program']['kernels'],strict=True)):
  (folder/f'{i}-before.cpp').open('x').write(a['source']);(folder/f'{i}-after.cpp').open('x').write(b['source'])
 image=out/f'module-{row["image"]["binary_id"]}.ttnn';subprocess.run([tool['helper']['path'],row['image']['path'],str(image),tool['schema']['path'],str(folder),'12288',str(cache_id)],check=True)
 assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report());assert signed_json(semantics(actual))==signed_json(semantics(expected))
 metadata=image.with_suffix('.json');metadata.open('x').write(json.dumps(actual,indent=2)+'\n');row['image'].update(pin(image));row['metadata']=pin(metadata)
 changes.append(dict(original=before,candidate=copy.deepcopy(row),reused_CB_index=cache_id,original_active_source_proves_CB_unused=True,original_compute_writer_and_FP_boundaries_verbatim=True,only_Reader_byte_transport_and_unused_CB_extent_changed=True))
assert changes;inverse=copy.deepcopy(p)
for c in changes:inverse['modules'][inverse['modules'].index(c['candidate'])]=c['original']
assert inverse==original
pp=out/'PROGRAM.json';pp.open('x').write(json.dumps(p,indent=2)+'\n');proof=out/'READER_REUSE_PROOF.json';proof.open('x').write(json.dumps(dict(parent=pin(parent),original_program=binding['program'],program=pin(pp),changes=changes,tool_build=pin(toolpath),producer=pin(__file__),HOST_byte_copy_oracle=host,inverse_original_program_exact=True,status='EXPERIMENTAL;MODEL_AND_PHYSICAL_QUALIFICATION_PENDING'),indent=2)+'\n')
binding.update(program=pin(pp),reader_reuse_parent=pin(parent),reader_reuse_proof=pin(proof));(out/'RESULT.json').open('x').write(json.dumps(binding,indent=2)+'\n');print('BACKWARD_READER_REUSE_READY',len(changes),'MODEL_UNTESTED')
