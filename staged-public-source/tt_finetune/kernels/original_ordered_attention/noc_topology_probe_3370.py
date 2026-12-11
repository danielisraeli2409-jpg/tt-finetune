"""Read actual virtual NoC coordinates on every leased logical worker.

One tiny program; no guessed physical coordinates, private runtime casts,
device reset, training, or numerical reference. Dedicated scratch lives until
the reader's NoC write barrier and actual program/CQ completion.
"""
import copy,hashlib
from pathlib import Path
SOURCE=Path(__file__).resolve()
ttl=None
tt_lang_operation=None
def program():
    from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
    from .query_reader_invariant_L1_3111 import ReaderTransportBackward
    seed=ReaderTransportBackward(QueryChunkGeometry(1,4,128,64,query_tokens=128),'dq').program();p=copy.deepcopy(seed)
    p.update(num_tensors=2,core_range=dict(x=0,y=0,width=11,height=10),num_pipe_sync_semaphores=0)
    # Keep the same descriptor syntax as the accepted actual generator.
    p['core_range']=copy.deepcopy(ReaderTransportBackward(QueryChunkGeometry(1,32,4096,128,query_tokens=4096),'dq').program()['core_range'])
    cb=copy.deepcopy(seed['cb_configs'][0]);cb.update(buffer_index=0,data_format='Float32',page_size=4096,total_size=4096,num_tiles=1,block_count=1);p['cb_configs']=[cb]
    read=r'''#include "api/dataflow/dataflow_api.h"
#include <cstdint>
uint32_t exact_small_float(uint32_t x) {
    if(!x)return 0u;
    const uint32_t high=31u-__builtin_clz(x);
    return ((127u+high)<<23)|((x^(1u<<high))<<(23u-high));
}
void kernel_main() {
    const uint32_t x=get_absolute_logical_x(),y=get_absolute_logical_y(),worker=y*11u+x;
    CircularBuffer scratch(0);scratch.reserve_back(1);
    volatile tt_l1_ptr uint32_t*words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch.get_write_ptr());
    const auto frame=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,1>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    Noc incoming(0);incoming.async_read(frame,CoreLocalMem<uint32_t>(scratch.get_write_ptr()),4096,{.page_id=0},{});
    incoming.async_read_barrier();const uint32_t frame_stamp=words[0];
    for(uint32_t i=0;i<1024u;++i)words[i]=0u;
    Noc first(0),second(1);uint32_t x0=1000u,y0=1000u,x1=1000u,y1=1000u,n0=0u,n1=0u;
    for(uint32_t xx=0;xx<32u;++xx)for(uint32_t yy=0;yy<32u;++yy) {
        if(first.is_local_bank(xx,yy)){x0=xx;y0=yy;++n0;}
        if(second.is_local_bank(xx,yy)){x1=xx;y1=yy;++n1;}
    }
    const uint32_t payload[10]={3341000u,worker,x,y,x0,y0,x1,y1,n0,n1};
    for(uint32_t i=0;i<10u;++i)words[i]=exact_small_float(payload[i]);
    words[10]=frame_stamp;
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),1>(),
        get_common_arg_val<uint32_t>(1),4096);
    first.async_write(CoreLocalMem<uint32_t>(scratch.get_write_ptr()),output,4096,{}, {.page_id=worker});
    first.async_write_barrier();
}
'''
    headers='\n'.join(line for line in seed['kernels'][0]['cpp_source'].splitlines() if line.startswith('#include'))
    p['kernels'][0].update(tensor_indices=[0,1],cpp_source=headers+'\n'+read)
    for k in p['kernels'][1:]:k.update(tensor_indices=[],cpp_source='void kernel_main() {}\n')
    p['kernels'][1]['kernel_config']['unpack_to_dest_modes']=['Fp32']
    return p
def build():
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(11,10))
    def probe(frame,output):
        source=ttl.make_dataflow_buffer_like(output,shape=(1,1));dest=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with source.reserve() as x:tx=ttl.copy(frame[0:1,0:1],x);tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as x:
                with dest.reserve() as z:z.store(x)
        @ttl.datamovement()
        def write():
            with dest.wait() as z:tx=ttl.copy(z,output[0:1,0:1]);tx.wait()
    actual=program();identity=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    def entry(frame,output):
        _clear_ttl_compile_wrapper_cache(probe);value=probe(frame,output);compiled=compiled_ttl_program(probe)
        compiled.num_tensors=2;compiled.program_sequence=[actual];compiled.internal_tensors=[];return value
    op=tt_lang_operation(operation_id='tt_finetune.experimental.actual_virtual_NoC_topology.'+identity,
        arg_roles=('in','out'),version_tag=identity)(entry)
    op.programs=[actual];op.physical_programs=1;return op
