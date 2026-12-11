"""Experimental, invocation-local L1 ownership and actual peer NoC transport.

Real input -> local private cache -> explicit address directory -> peer cache
read -> real output. Four device semaphores order readiness and retirement.
No arithmetic, persistent private storage, trace replay, or HOST phase boundary.
"""
import copy
import hashlib
import json
from pathlib import Path

SOURCE = Path(__file__).resolve()
MAP = SOURCE.parent/'modular-compiled-training-20261028-001/noc-topology-card0-3373/RESULT.json'
ttl = None
tt_lang_operation = None


def program(shift=1,verify_only=False):
    from noc_topology_probe_3370 import program as seed_program
    observed = json.loads(MAP.read_text())
    assert observed['status'] == 'ACTUAL110_LOGICAL_WORKER_VIRTUAL_NOC_MAP_PASS'
    workers = observed['workers']
    assert len(workers) == 110 and 0 < shift < len(workers)
    assert all(w['worker'] == i and w['logical'] == [i % 11, i // 11]
               and w['NoC0'] == w['NoC1'] for i, w in enumerate(workers))
    p = seed_program()
    p.update(format_version=2,num_tensors=4,num_pipe_sync_semaphores=4)
    p['semaphores']=[dict(id=i,core_type='worker',core_range=copy.deepcopy(p['core_range']),initial_value=0) for i in range(4)]
    for kernel in p['kernels']:kernel['core_range']=copy.deepcopy(p['core_range'])
    cb = p['cb_configs'][0]
    p['cb_configs'] = [dict(copy.deepcopy(cb), buffer_index=i) for i in range(4)]
    headers = '\n'.join(s for s in p['kernels'][0]['cpp_source'].splitlines() if s.startswith('#include'))
    body = r'''
constexpr uint32_t kWorkers=110, kTileBytes=4096, kShift=@SHIFT@;
constexpr uint8_t kX[kWorkers]={@X@};
constexpr uint8_t kY[kWorkers]={@Y@};
void broadcast_generation(uint32_t sem, uint32_t generation) {
    volatile tt_l1_ptr uint32_t* local=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem));
    noc_semaphore_set(local,generation);
    for(uint32_t t=1;t<kWorkers;++t)
        noc_async_write(get_semaphore(sem),get_noc_addr(kX[t],kY[t],get_semaphore(sem)),sizeof(uint32_t));
    noc_async_write_barrier();
}
void arrive_wait(uint32_t count_sem,uint32_t go_sem) {
    const uint32_t worker=get_absolute_logical_y()*11u+get_absolute_logical_x();
    noc_semaphore_inc(get_noc_addr(kX[0],kY[0],get_semaphore(count_sem)),1);
    noc_async_atomic_barrier();
    if(worker==0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(count_sem)),kWorkers);
        broadcast_generation(go_sem,1);
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(go_sem)),1);
}
void kernel_main() {
    const uint32_t worker=get_absolute_logical_y()*11u+get_absolute_logical_x();
    const uint32_t peer=(worker+kShift)%kWorkers;
    const auto frame=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,4>(),0>(),get_common_arg_val<uint32_t>(0),kTileBytes);
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,4>(),1>(),get_common_arg_val<uint32_t>(1),kTileBytes);
    const auto address_directory=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,4>(),2>(),get_common_arg_val<uint32_t>(2),kTileBytes);
    const auto metadata=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<3,4>(),3>(),get_common_arg_val<uint32_t>(3),kTileBytes);
    CircularBuffer cache(0),receive(1),directory(2),meta(3);
    cache.reserve_back(1);receive.reserve_back(1);directory.reserve_back(1);meta.reserve_back(1);
    const uint32_t cache_address=cache.get_write_ptr();
    const uint32_t receive_address=receive.get_write_ptr();
    const uint32_t directory_address=directory.get_write_ptr();
    const uint32_t meta_address=meta.get_write_ptr();
    volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_address);
    for(uint32_t i=0;i<1024u;++i)words[i]=0;
    words[0]=cache_address;words[1]=worker;words[2]=kX[worker];words[3]=kY[worker];
    Noc noc(0);
    noc.async_read(frame,CoreLocalMem<uint32_t>(cache_address),kTileBytes,{.page_id=worker},{});
    noc.async_read_barrier();
    // The directory is raw control words. No SFPU, typecast or FP operation.
    noc.async_write(CoreLocalMem<uint32_t>(meta_address),address_directory,16,{}, {.page_id=0,.offset_bytes=worker*16u});
    noc.async_write_barrier();
    // Ordinary dispatch initializes the semaphore epoch. Never locally reset
    // a counter that a different worker may already have incremented.
    arrive_wait(0,1);
    noc.async_read(address_directory,CoreLocalMem<uint32_t>(directory_address),kTileBytes,{.page_id=0},{});
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* addresses=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(directory_address);
    const uint32_t peer_address=addresses[peer*4u];
    constexpr bool kPeerEnabled=@PEER_ENABLED@;
    const bool valid_peer=peer_address>=65536u && peer_address<=0x180000u-kTileBytes && peer_address%16u==0;
    if(kPeerEnabled && valid_peer)
        noc_async_read(get_noc_addr(kX[peer],kY[peer],peer_address),receive_address,kTileBytes);
    else
        noc_async_read(get_noc_addr(kX[worker],kY[worker],cache_address),receive_address,kTileBytes);
    noc_async_read_barrier();
    words[4]=peer;words[5]=peer_address;words[6]=receive_address;words[7]=directory_address;
    words[8]=noc.is_local_bank(kX[worker],kY[worker])?1u:0u;words[9]=3375001u;
    words[10]=addresses[peer*4u+1];words[11]=addresses[peer*4u+2];words[12]=addresses[peer*4u+3];
    noc.async_write(CoreLocalMem<uint32_t>(receive_address),output,kTileBytes,{}, {.page_id=worker});
    noc.async_write(CoreLocalMem<uint32_t>(meta_address),metadata,kTileBytes,{}, {.page_id=worker});
    noc.async_write_barrier();
    // Both peer reads and real output writes have completed. Every producer
    // stays alive until all readers acknowledge; no private storage escapes.
    arrive_wait(2,3);
}
'''
    body = body.replace('@PEER_ENABLED@','false' if verify_only else 'true').replace('@SHIFT@',str(shift)).replace('@X@',','.join(str(w['NoC0'][0]) for w in workers)).replace('@Y@',','.join(str(w['NoC0'][1]) for w in workers))
    p['kernels'][0].update(tensor_indices=list(range(4)),cpp_source=headers+'\n'+body)
    return p


def build(shift=1,verify_only=False):
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(11,10))
    def transport(frame,output,directory,metadata):
        source=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        dest=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with source.reserve() as x:tx=ttl.copy(frame[0:1,0:1],x);tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as x:
                with dest.reserve() as z:z.store(x)
        @ttl.datamovement()
        def write():
            with dest.wait() as z:
                tx=ttl.copy(z,output[0:1,0:1]);tx.wait()
                tx=ttl.copy(z,directory[0:1,0:1]);tx.wait()
                tx=ttl.copy(z,metadata[0:1,0:1]);tx.wait()
    actual=program(shift,verify_only)
    identity=hashlib.sha256(SOURCE.read_bytes()+MAP.read_bytes()+str((shift,verify_only)).encode()).hexdigest()
    def entry(frame,output,directory,metadata):
        _clear_ttl_compile_wrapper_cache(transport)
        value=transport(frame,output,directory,metadata)
        compiled=compiled_ttl_program(transport)
        compiled.num_tensors=4;compiled.program_sequence=[actual];compiled.internal_tensors=[]
        return value
    op=tt_lang_operation(operation_id='tt_finetune.experimental.peer_L1_transport.'+identity,
        arg_roles=('in','out','out','out'),version_tag=identity)(entry)
    op.programs=[actual];op.physical_programs=1
    return op
