"""Private L1 input caching and byte-exact causal-mask templates; no compute edits."""
import copy, ctypes, hashlib, json, os, re, subprocess
from pathlib import Path
R=Path(__file__).resolve().parent; M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
parent=M/'morning-case03-bounded-physical-phi12841/RESULT.json'
binding=read(parent); original=read(binding['program']['path']); p=copy.deepcopy(original)
out=M/'case03-cached-attention-transport12859'; out.mkdir()
tool=read(M/'local-key-cache-image-tool12853/BUILD.json'); assert tool['exit_code']==0
mb=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')
lib=ctypes.CDLL(mb['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p]
lib.tt_modular_program_metadata.restype=ctypes.c_int
lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
changes=[]
for row in p['modules']:
    doc=read(row['metadata']['path']); selected=[]
    for pi, program in enumerate(doc['programs']):
        for oi, op in enumerate(program['operations']):
            if op['type_type']!='GenericOp':continue
            ks=op['type']['program']['kernels']
            if len(ks)!=3 or not all(k['source_type']=='SOURCE_CODE' for k in ks):continue
            reader,compute,writer=[k['source'] for k in ks]
            if 'void score_tile()' not in compute or 'void value_tile(uint32_t key_tile)' not in compute or 'for (uint32_t pass=0;pass<3;++pass)' not in reader:continue
            if 'constexpr uint32_t window=0;' not in reader:continue
            match=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader)
            assert match; st,dt,capacity,bh=map(int,match.groups())
            total_pages=st*dt+st+3; cache_bytes=total_pages*4096
            cbs=op['type']['program']['cbs']; old_count=len(cbs)
            assert [f['buffer_index'] for cb in cbs for f in cb['formats']]==list(range(old_count))
            old_bytes=sum(cb['total_size'] for cb in cbs)
            if old_bytes+cache_bytes+128*1024>1395968:continue
            expected=copy.deepcopy(doc); target=expected['programs'][pi]['operations'][oi]['type']['program']
            for k in target['kernels']:k['source']=k['source'].replace(','+str(old_count)+'>()',','+str(old_count+1)+'>()')
            rr=target['kernels'][0]['source']; edits=[]
            def replace(before,after):
                global rr
                assert rr.count(before)==1,before[:100]
                rr=rr.replace(before,after);edits.append(dict(before=before,after=after))
            replace('    CircularBuffer q(0),k(1),mask(5),v(14),ready(20);',f'    CircularBuffer q(0),k(1),mask(5),v(14),ready(20);CircularBuffer exact_key_cache({old_count});')
            replace('        const uint32_t group=job/st,qi=job%st;', '''        const uint32_t group=job/st,qi=job%st;
        constexpr uint32_t cached_pages=st*dt+st+3;
        exact_key_cache.reserve_back(cached_pages);
        for(uint32_t cached=0;cached<st*dt;++cached)
            noc.async_read(key,CoreLocalMem<uint32_t>(exact_key_cache.get_write_ptr()+cached*4096u),4096,{.page_id=group*st*dt+cached},{});
        for(uint32_t cached=0;cached<st;++cached)
            noc.async_read(frozen_bias,CoreLocalMem<uint32_t>(exact_key_cache.get_write_ptr()+(st*dt+cached)*4096u),4096,{.page_id=group*st+cached},{});
        noc.async_read_barrier();
        for(uint32_t cached=0;cached<st;++cached){
            volatile tt_l1_ptr uint32_t* data=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(exact_key_cache.get_write_ptr()+(st*dt+cached)*4096u);
            uint32_t keys[32];
            for(uint32_t j=0;j<32;++j)keys[j]=data[(j/16)*512+(j%16)*16];
            for(uint32_t i=0;i<1024;++i){
                const uint32_t col=((i/256)%2)*16+i%16;data[i]=keys[col];
            }
        }
        volatile tt_l1_ptr uint32_t* templates=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(exact_key_cache.get_write_ptr()+(st*dt+st)*4096u);
        for(uint32_t i=0;i<1024;++i){
            const uint32_t face=i/256;
            const uint32_t row=(face/2)*16+(i%256)/16;
            const uint32_t col=(face%2)*16+i%16;
            templates[i]=0u;templates[1024+i]=0xff7f0000u;
            templates[2048+i]=(col<=row)?0u:0xff7f0000u;
        }
        exact_key_cache.push_back(cached_pages);exact_key_cache.wait_front(cached_pages);''')
            match=re.search(r'noc\.async_read\(key,target,4096,\{\.page_id=\(group\*st\+ki\)\*dt\+d\},\{\}\);',rr); assert match
            replace(match[0],'noc_async_read(get_noc_addr(exact_key_cache.get_read_ptr()+(ki*dt+d)*4096u),target.get_address(),4096);')
            begin=rr.index('                mask.reserve_back(1);'); end=rr.index('                if (pass==2) {',begin)
            replace(rr[begin:end],'''                mask.reserve_back(1);
                noc_async_read(get_noc_addr(exact_key_cache.get_read_ptr()+(st*dt+ki)*4096u),mask.get_write_ptr(),4096);
                noc.async_read_barrier();mask.push_back(1);
                mask.reserve_back(1);
                const uint32_t template_id=(!causal||ki<qi)?0u:((ki>qi)?1u:2u);
                noc_async_read(get_noc_addr(exact_key_cache.get_read_ptr()+(st*dt+st+template_id)*4096u),mask.get_write_ptr(),4096);
                noc.async_read_barrier();mask.push_back(1);
''')
            at=rr.rfind('    }\n}'); assert at>=0
            rr=rr[:at]+'        exact_key_cache.pop_front(cached_pages);\n'+rr[at:]
            target['kernels'][0]['source']=rr
            cb=copy.deepcopy(cbs[0]);cb['total_size']=cache_bytes;cb['formats']=[dict(buffer_index=old_count,dtype='Float32',page_size=4096)]
            target['cbs'].append(cb)
            for k in target['kernels']:k['ct_args']['args'].insert(old_count,dict(arg=dict(buffer_index=old_count),arg_type='KernelArgCBBufferIndex'))
            selected.append((pi,oi,expected,st,dt,bh,cache_bytes,old_bytes,edits))
    if not selected:continue
    assert len(selected)==1
    pi,oi,expected,st,dt,bh,cache_bytes,old_bytes,edits=selected[0]
    # Independent integer comparison of every physical word of every causal
    # tile at the actual geometry, including both sides of the diagonal.
    import numpy as np
    i=np.arange(1024,dtype=np.uint32);face=i//256
    row_in=(face//2)*16+(i%256)//16; col_in=(face%2)*16+i%16
    templates=[np.zeros(1024,dtype=np.uint32),np.full(1024,0xff7f0000,dtype=np.uint32),np.where(col_in<=row_in,np.uint32(0),np.uint32(0xff7f0000))]
    for causal in [False,True]:
        for qi in range(st):
            for ki in range(st):
                direct=np.where((not causal)|((ki*32+col_in)<=(qi*32+row_in)),np.uint32(0),np.uint32(0xff7f0000))
                index=0 if not causal or ki<qi else (1 if ki>qi else 2)
                assert np.array_equal(direct,templates[index])
    before=copy.deepcopy(row);folder=out/f'source-{row["image"]["binary_id"]}';folder.mkdir()
    for k,(a,b) in enumerate(zip(doc['programs'][pi]['operations'][oi]['type']['program']['kernels'],expected['programs'][pi]['operations'][oi]['type']['program']['kernels'],strict=True)):
        (folder/f'{k}-before.cpp').open('x').write(a['source']);(folder/f'{k}-after.cpp').open('x').write(b['source'])
    image=out/f'module-{row["image"]["binary_id"]}.ttnn'
    subprocess.run([tool['helper']['path'],row['image']['path'],str(image),tool['schema']['path'],str(folder),str(cache_bytes),str(old_count)],check=True)
    assert lib.tt_modular_program_metadata(os.fsencode(image))==0
    actual=json.loads(lib.tt_modular_program_metadata_report())
    assert signed_json(semantics(actual))==signed_json(semantics(expected)),'NON_CACHE_FIELD_CHANGED'
    metadata=image.with_suffix('.json');metadata.open('x').write(json.dumps(actual,indent=2)+'\n')
    row['image'].update(pin(image));row['metadata']=pin(metadata)
    changes.append(dict(original=before,candidate=copy.deepcopy(row),sequence_tiles=st,dimension_tiles=dt,batch_heads=bh,cache_bytes_per_core=cache_bytes,original_CB_bytes_per_core=old_bytes,reader_edits=edits,compute_arithmetic_source_verbatim=True,public_tensor_ports_and_all_reduction_orders_unchanged=True,all_physical_causal_and_noncausal_mask_words_HOST_exact=True))
assert changes
inverse=copy.deepcopy(p)
for c in changes:inverse['modules'][inverse['modules'].index(c['candidate'])]=c['original']
assert inverse==original
pp=out/'PROGRAM.json';pp.open('x').write(json.dumps(p,indent=2)+'\n')
proof=out/'LOCAL_KEY_CACHE_PROOF.json';proof.open('x').write(json.dumps(dict(parent=pin(parent),original_program=binding['program'],program=pin(pp),changes=changes,tool_build=pin(M/'local-key-cache-image-tool12853/BUILD.json'),producer=pin(__file__),no_model_name_dispatch=True,only_transport_and_private_linear_input_storage_changed=True,no_score_matrix_or_query_times_sequence_workspace=True,no_FP_arithmetic_or_reduction_or_dtype_change=True,inverse_original_program_exact=True,actual_L1_and_full_step_performance_acceptance='PENDING'),indent=2)+'\n')
binding.update(program=pin(pp),local_key_cache_parent=pin(parent),local_key_cache_proof=pin(proof))
(out/'RESULT.json').open('x').write(json.dumps(binding,indent=2)+'\n')
print('CACHED_ATTENTION_TRANSPORT_AND_EXACT_MASK_TEMPLATES_READY',len(changes),'MODEL_UNTESTED')
