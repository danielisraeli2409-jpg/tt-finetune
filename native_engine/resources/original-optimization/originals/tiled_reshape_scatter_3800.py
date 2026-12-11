"""Raw-word tiled reshape without a DRAM segment map or input-page rereads.

Geometry-only experimental primitive. Four input tiles per core; Writer sends
disjoint aligned face-row fragments and completes real NoC writes before reuse.
No floating-point arithmetic,FP32/BF16 unpack,HOST tensor transition or Trace.
"""
import hashlib,json,math
from functools import lru_cache
from pathlib import Path
SOURCE=Path(__file__).resolve();ttl=None;tt_lang_operation=None

def validate(a,b,kind):
    if kind not in('BFloat16','Float32')or len(a)!=2 or len(b)!=2:
        raise ValueError('EXPERIMENTAL_ALIGNED_2D_BF16_OR_FP32_RESHAPE_REQUIRED')
    if any(type(x)is not int or x<=0 or x%32 for x in a+b)or math.prod(a)!=math.prod(b)or math.prod(a)>2**32:
        raise ValueError('POSITIVE_ALIGNED_EQUAL_VOLUME_U32_GEOMETRY_REQUIRED')
    return 2 if kind=='BFloat16'else 4

def segment(a,b,tile,segment):
    """Logical source tile/face-row to destination tile/byte-independent word."""
    face,row=divmod(segment,16);r=(tile//(a[1]//32))*32+(face//2)*16+row
    c=(tile%(a[1]//32))*32+(face%2)*16
    dstrow,dstcol=divmod(r*a[1]+c,b[1]);page=(dstrow//32)*(b[1]//32)+dstcol//32
    offset=((dstrow%32//16)*2+dstcol%32//16)*256+(dstrow%16)*16+dstcol%16
    return page,offset

HEAD='''#include "api/dataflow/dataflow_api.h"
#include "api/compile_time_args.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include <cstdint>
'''
READER='''void kernel_main() {
    constexpr uint32_t page_bytes=@PAGE@u,tiles=@TILES@u;
    const auto input=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,1>(),0>(),get_common_arg_val<uint32_t>(0),page_bytes);
    CircularBuffer ready(0);const uint32_t worker=get_absolute_logical_y()*11u+get_absolute_logical_x();
    for(uint32_t tile=worker;tile<tiles;tile+=110u) {
        ready.reserve_back(1);noc_async_read(input.get_noc_addr(tile),ready.get_write_ptr(),page_bytes);
        noc_async_read_barrier();ready.push_back(1);
    }
}
'''
WRITER='''void kernel_main() {
    constexpr uint32_t page_bytes=@PAGE@u,element_bytes=@BYTES@u,tiles=@TILES@u;
    constexpr uint32_t source_columns=@IC@u,destination_columns=@OC@u;
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),0>(),get_common_arg_val<uint32_t>(0),page_bytes);
    CircularBuffer ready(0);const uint32_t worker=get_absolute_logical_y()*11u+get_absolute_logical_x();
    for(uint32_t tile=worker;tile<tiles;tile+=110u) {
        ready.wait_front(1);const uint32_t source=ready.get_read_ptr();
        for(uint32_t face=0;face<4u;++face)for(uint32_t row=0;row<16u;++row) {
            const uint32_t r=(tile/(source_columns/32u))*32u+(face/2u)*16u+row;
            const uint32_t c=(tile%(source_columns/32u))*32u+(face%2u)*16u;
            const uint32_t linear=r*source_columns+c,dr=linear/destination_columns,dc=linear%destination_columns;
            const uint32_t page=(dr/32u)*(destination_columns/32u)+dc/32u;
            const uint32_t offset=(((dr%32u)/16u)*2u+(dc%32u)/16u)*256u+(dr%16u)*16u+dc%16u;
            noc_async_write(source+(face*256u+row*16u)*element_bytes,
                output.get_noc_addr(page)+offset*element_bytes,16u*element_bytes);
        }
        // All fragment writes retire before the producer may overwrite CB0.
        noc_async_write_barrier();ready.pop_front(1);
    }
}
'''

def program(a,b,kind):
    size=validate(a,b,kind);page=1024*size;grid=dict(start=[0,0],end=[10,9])
    values=dict(PAGE=page,BYTES=size,TILES=math.prod(a)//1024,IC=a[1],OC=b[1])
    def render(s):
        for k,v in values.items():s=s.replace('@'+k+'@',str(v))
        return HEAD+s
    p=dict(format_version=2,num_tensors=2,num_pipe_sync_semaphores=0,core_range=grid,
        cb_configs=[dict(buffer_index=0,data_format=kind,page_size=page,total_size=4*page,num_tiles=1,block_count=4)],
        kernels=[dict(thread_type='noc',kernel_config=dict(type='ReaderKernelConfig'),core_range=grid,tensor_indices=[0],cpp_source=render(READER)),
            dict(thread_type='compute',kernel_config=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',math_approx_mode=False,
                fp32_dest_acc_en=True,packer_l1_acc=False,dst_full_sync_en=False,unpack_to_dest_modes=['Default']),core_range=grid,tensor_indices=[],cpp_source='#include <cstdint>\nvoid kernel_main(){return;}\n'),
            dict(thread_type='noc',kernel_config=dict(type='WriterKernelConfig'),core_range=grid,tensor_indices=[1],cpp_source=render(WRITER))])
    return p,dict(input_shape=a,output_shape=b,kind=kind,raw_word_transport=True,compute_arithmetic=False,
        physical_programs=1,CB_bytes_per_core=4*page,private_DRAM_mapping_bytes=0,
        source_page_reads=math.prod(a)//1024,destination_fragment_writes=math.prod(a)//16,
        total_read_bytes=math.prod(a)*size,total_write_bytes=math.prod(a)*size,
        write_alignment_bytes=16,fragment_bytes=16*size,actual_peak_memory='UNKNOWN',
        hardware_numerical_memory_and_performance_acceptance=False,whole_step_HOST_autonomy=False)

@lru_cache(maxsize=32)
def build(a,b,kind):
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(11,10))
    def probe(source,output):
        incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1));outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve()as x:tx=ttl.copy(source[0:1,0:1],x);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait()as x:
                with outgoing.reserve()as y:y.store(x)
        @ttl.datamovement()
        def write():
            with outgoing.wait()as y:tx=ttl.copy(y,output[0:1,0:1]);tx.wait()
    actual,proof=program(a,b,kind);tag=hashlib.sha256(SOURCE.read_bytes()+json.dumps(actual,sort_keys=True).encode()).hexdigest()
    def entry(source,output):
        _clear_ttl_compile_wrapper_cache(probe);value=probe(source,output)
        compiled=compiled_ttl_program(probe);compiled.num_tensors=2;compiled.program_sequence=[actual];compiled.internal_tensors=[]
        return value
    op=tt_lang_operation(operation_id='tt_finetune.experimental.tiled_reshape_scatter.'+tag,arg_roles=('in','out'),version_tag=tag)(entry)
    op.programs=[actual];op.proof=proof;op.physical_programs=1
    return op
