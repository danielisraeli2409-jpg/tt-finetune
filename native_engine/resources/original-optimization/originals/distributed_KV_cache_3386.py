"""Invocation-local compact K/V cache for existing whole-query owners.

Only reader transport changes. Real existing expanded F32 inputs are preloaded
into distributed private L1, with actual producer addresses and device epochs.
Compression is permitted only by an external typed Repeat/Typecast proof.
The first implementation has an explicit 4KiB opaque directory output port.
"""
import copy,hashlib,json,math,re
from pathlib import Path
from functools import lru_cache
from peer_L1_explicit_source_3391 import MAP,program as transport_program
SOURCE=Path(__file__).resolve()
ttl=None
tt_lang_operation=None


def transform(original,geometry,kv_heads,*,role):
    g=geometry
    assert role in ('statistics_correction','dq')
    assert g.query_start==0 and g.query_tokens==g.tokens and g.dimension%32==g.tokens%32==0
    assert type(kv_heads)is int and kv_heads>0 and g.heads%kv_heads==0
    assert original['num_tensors']==8 and original['num_pipe_sync_semaphores']==0
    region=original['core_range'];assert region['start']==[0,0]
    width,height=(v+1 for v in region['end']);assert 0<width<=11 and 0<height<=10
    p=copy.deepcopy(original);old_count=len(p['cb_configs']);first=max(c['buffer_index'] for c in p['cb_configs'])+1
    assert first+2<64,'CACHE_CB_ID_CAPABILITY_GAP'
    workers=width*height;dt=g.dimension//32;st=g.tokens//32
    compact_pages=g.batch_size*kv_heads*st*dt;pages=math.ceil(compact_pages/workers)
    seed=copy.deepcopy(p['cb_configs'][0])
    for offset,num in ((0,pages),(1,pages),(2,1)):
        cb=dict(seed,buffer_index=first+offset,data_format='Float32',page_size=4096,
                total_size=num*4096,num_tiles=num,block_count=1)
        p['cb_configs'].append(cb)
    count=len(p['cb_configs']);assert count==old_count+3
    reader=p['kernels'][0];old_common=len(reader['tensor_indices'])
    assert 8 not in reader['tensor_indices'];reader['tensor_indices'].append(8)
    # Preserve old numerical and communication bodies modulo the mandatory
    # serialized-CB-count offset used by all TensorAccessor descriptors.
    offset_pattern=rf'(get_tensor_accessor_args_cta_offset<\d+,\s*){old_count}(>)'
    for k in p['kernels']:
        k['cpp_source']=re.sub(offset_pattern,lambda m:m[1]+str(count)+m[2],k['cpp_source'])
    before=reader['cpp_source'];replacements=[]
    pattern=r'noc\.async_read\((key|value),([^\n]+?),4096,\{\.page_id=([^\n]+?)\},\{\}\);'
    def replace(m):
        value=f'distributed_kv_cache::read({0 if m[1]=="key" else 1}u,{m[3]},{m[2]});'
        replacements.append((m[0],value));return value
    body=re.sub(pattern,replace,before)
    expected_reads=4 if role=='statistics_correction' else 3
    assert len(replacements)==expected_reads,(role,len(replacements))
    replaced_read_count=len(replacements)
    # Literal reverse projection catches accidentally altered FIFO operations,
    # masks, reductions, source-row reuse guards, or ordinary NoC barriers.
    projected=body
    for old,new in replacements:projected=projected.replace(new,old,1)
    assert projected==before
    helper=transport_program()['kernels'][0]['cpp_source']
    helper=helper[helper.index('constexpr uint32_t kWorkers'):helper.index('void kernel_main()')]
    topology=json.loads(MAP.read_text())['workers']
    selected=[w for w in topology if w['logical'][0]<width and w['logical'][1]<height]
    assert len(selected)==workers
    helper=helper.replace('kWorkers=110','kWorkers='+str(workers)).replace('*11u','*'+str(width)+'u')
    for axis,at in (('X',0),('Y',1)):
        helper=re.sub(rf'(constexpr uint8_t k{axis}\[kWorkers\]=)\{{[^}}]*\}};',
            lambda m:m[1]+'{'+','.join(str(w['NoC0'][at]) for w in selected)+'};',helper)
    source=r'''
namespace distributed_kv_cache {
@TRANSPORT_HELPERS@
constexpr uint32_t kK=@K@,kV=@V@,kDirectory=@DIR@,kPages=@PAGES@;
constexpr uint32_t kH=@HEADS@,kKV=@KVHEADS@,kST=@ST@,kDT=@DT@,kTotal=@TOTAL@;
void initialize() {
    const uint32_t worker=get_absolute_logical_y()*@WIDTH@u+get_absolute_logical_x();
    CircularBuffer key_cache(kK),value_cache(kV),directory(kDirectory);
    key_cache.reserve_back(kPages);value_cache.reserve_back(kPages);directory.reserve_back(1);
    const auto key=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,@COUNT@>(),@KEY_COMMON@>(),get_common_arg_val<uint32_t>(@KEY_COMMON@),4096);
    const auto value=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,@COUNT@>(),@VALUE_COMMON@>(),get_common_arg_val<uint32_t>(@VALUE_COMMON@),4096);
    const auto address_directory=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<8,@COUNT@>(),@DIRECTORY_COMMON@>(),get_common_arg_val<uint32_t>(@DIRECTORY_COMMON@),4096);
    Noc noc(0);
    for(uint32_t page=worker;page<kTotal;page+=kWorkers) {
        const uint32_t compact_group=page/(kST*kDT),within=page%(kST*kDT);
        const uint32_t expanded_group=(compact_group/kKV)*kH+(compact_group%kKV)*(kH/kKV);
        const uint32_t source_page=expanded_group*kST*kDT+within;
        const uint32_t local_slot=page/kWorkers;
        noc.async_read(key,CoreLocalMem<uint32_t>(key_cache.get_write_ptr()+local_slot*4096u),4096,{.page_id=source_page},{});
        noc.async_read(value,CoreLocalMem<uint32_t>(value_cache.get_write_ptr()+local_slot*4096u),4096,{.page_id=source_page},{});
    }
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* entry=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(directory.get_write_ptr());
    entry[0]=key_cache.get_write_ptr();entry[1]=value_cache.get_write_ptr();entry[2]=worker;entry[3]=3386001u;
    noc.async_write(CoreLocalMem<uint32_t>(directory.get_write_ptr()),address_directory,16,{}, {.page_id=0,.offset_bytes=worker*16u});
    noc.async_write_barrier();arrive_wait(0,1);
    noc.async_read(address_directory,CoreLocalMem<uint32_t>(directory.get_write_ptr()),4096,{.page_id=0},{});
    noc.async_read_barrier();
}
void read(uint32_t role,uint32_t expanded_page,CoreLocalMem<uint32_t> target) {
    const uint32_t group=expanded_page/(kST*kDT),within=expanded_page%(kST*kDT);
    const uint32_t compact_group=(group/kH)*kKV+(group%kH)/(kH/kKV);
    const uint32_t page=compact_group*kST*kDT+within,owner=page%kWorkers,slot=page/kWorkers;
    CircularBuffer directory(kDirectory);
    volatile tt_l1_ptr uint32_t* addresses=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(directory.get_write_ptr());
    const uint32_t address=addresses[owner*4u+role]+slot*4096u;
    noc_async_read(get_noc_addr(kX[owner],kY[owner],address),target.get_address(),4096);
}
void retire() {arrive_wait(2,3);}
} // namespace distributed_kv_cache
'''
    replacements=dict(TRANSPORT_HELPERS=helper,K=first,V=first+1,DIR=first+2,PAGES=pages,
        HEADS=g.heads,KVHEADS=kv_heads,ST=st,DT=dt,TOTAL=compact_pages,COUNT=count,
        KEY_COMMON=reader['tensor_indices'].index(1),VALUE_COMMON=reader['tensor_indices'].index(2),DIRECTORY_COMMON=old_common,WIDTH=width)
    for k,v in replacements.items():source=source.replace('@'+k+'@',str(v))
    assert '@' not in source
    # Includes must precede helper declarations. Preserve the original source
    # verbatim after its header section and introduce exactly two phase calls.
    last_include=max(i for i,s in enumerate(body.splitlines()) if s.startswith('#include'))
    lines=body.splitlines();body='\n'.join(lines[:last_include+1])+'\n'+source+'\n'+'\n'.join(lines[last_include+1:])+'\n'
    main='void kernel_main() {';assert body.count(main)==1
    body=body.replace(main,main+'\n    distributed_kv_cache::initialize();')
    end=body.rfind('}');body=body[:end]+'    distributed_kv_cache::retire();\n'+body[end:]
    reader['cpp_source']=body
    p.update(format_version=2,num_tensors=9,num_pipe_sync_semaphores=4)
    p['semaphores']=[dict(id=i,core_type='worker',core_range=copy.deepcopy(p['core_range']),initial_value=0) for i in range(4)]
    for kernel in p['kernels']:kernel['core_range']=copy.deepcopy(p['core_range'])
    proof=dict(role=role,geometry=vars(g),grid=[width,height],workers=workers,KVheads=kv_heads,head_repeats=g.heads//kv_heads,
        only_already_expanded_F32_representative_heads_loaded=True,typed_repeat_proof_required_for_compression=kv_heads!=g.heads,
        compact_payload_bytes=2*compact_pages*4096,padded_private_cache_bytes_per_core=2*pages*4096,
        directory_CB_bytes_per_core=4096,original_CB_bytes_per_core=sum(c['total_size'] for c in original['cb_configs']),
        new_CB_bytes_per_core=sum(c['total_size'] for c in p['cb_configs']),actual_L1_peak='UNKNOWN;descriptor sum is not total L1 peak',
        added_CB_ids=list(range(first,first+3)),opaque_directory_bytes=4096,
        unchanged_compute_and_writer_except_CB_descriptor_count=True,reader_literal_reverse_projection_pass=True,
        transport_replacements=replaced_read_count,
        all_original_FIFO_operations_and_NoC_read_completion_boundaries_preserved=True,
        per_invocation_refill_and_all_consumers_retired=True,whole_step_HOST_autonomy=False)
    return p,proof


@lru_cache(maxsize=8)
def build(plan,kv_heads,role):
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=plan.core_grid)
    def probe(q,k,v,dy,a,b,c,d,directory):
        src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
        sa=ttl.make_dataflow_buffer_like(a,shape=(1,1));sb=ttl.make_dataflow_buffer_like(b,shape=(1,1))
        sc=ttl.make_dataflow_buffer_like(c,shape=(1,1));sd=ttl.make_dataflow_buffer_like(d,shape=(1,1))
        se=ttl.make_dataflow_buffer_like(directory,shape=(1,1))
        @ttl.datamovement()
        def read():
            with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
        @ttl.compute()
        def compute():
            with src.wait() as x:
                with sa.reserve() as z:z.store(x)
                with sb.reserve() as z:z.store(x)
                with sc.reserve() as z:z.store(x)
                with sd.reserve() as z:z.store(x)
                with se.reserve() as z:z.store(x)
        @ttl.datamovement()
        def write():
            with sa.wait() as z:tx=ttl.copy(z,a[0:1,0:1]);tx.wait()
            with sb.wait() as z:tx=ttl.copy(z,b[0:1,0:1]);tx.wait()
            with sc.wait() as z:tx=ttl.copy(z,c[0:1,0:1]);tx.wait()
            with sd.wait() as z:tx=ttl.copy(z,d[0:1,0:1]);tx.wait()
            with se.wait() as z:tx=ttl.copy(z,directory[0:1,0:1]);tx.wait()
    if role=='dq':
        # Maxima/inverse/correction are real inputs here. The bootstrap must
        # not describe stores to those read-only logical ports.
        @ttl.operation(grid=plan.core_grid)
        def probe(q,k,v,dy,a,b,c,d,directory):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            sd=ttl.make_dataflow_buffer_like(d,shape=(1,1));se=ttl.make_dataflow_buffer_like(directory,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with sd.reserve() as z:z.store(x)
                    with se.reserve() as z:z.store(x)
            @ttl.datamovement()
            def write():
                with sd.wait() as z:tx=ttl.copy(z,d[0:1,0:1]);tx.wait()
                with se.wait() as z:tx=ttl.copy(z,directory[0:1,0:1]);tx.wait()
    actual,proof=transform(plan.program(),plan.geometry,kv_heads,role=role)
    identity=hashlib.sha256(SOURCE.read_bytes()+MAP.read_bytes()+json.dumps(proof,sort_keys=True).encode()+plan.identity().encode()).hexdigest()
    def entry(q,k,v,dy,a,b,c,d,directory):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(q,k,v,dy,a,b,c,d,directory)
        compiled=compiled_ttl_program(probe);compiled.num_tensors=9;compiled.program_sequence=[actual];compiled.internal_tensors=[]
        return result
    roles=plan.arg_roles+('out',)
    op=tt_lang_operation(operation_id='tt_finetune.experimental.distributed_compact_KV_cache.'+identity,
        arg_roles=roles,version_tag=identity)(entry)
    op.programs=[actual];op._ttl_program=probe;op.physical_programs=1;op.cache_proof=proof
    return op
