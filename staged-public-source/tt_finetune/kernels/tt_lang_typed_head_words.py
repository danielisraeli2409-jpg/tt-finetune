"""Raw logical-head <-> physical-head storage bridge.

Actual source/target layouts are explicit. No Python reinterpretation of
implicit TTNN padding as model channels, FP arithmetic, or head-axis transpose.
BF16 or FP32 active words are copied unchanged; non-model tails are cleared.
External unqualified extension: existing production BF16 transport is unedited.
This is word transport, NOT attention/model or physical-peak acceptance. No public production selection.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path
import torch

ttl=None;tt_lang_operation=None
GRID=(11,10)


@dataclass(frozen=True)
class TypedHeadWordsPlan:
    batch:int
    heads:int
    tokens:int
    dimension:int
    to_physical:bool
    dtype_name:str='bfloat16'

    def __post_init__(self):
        if (any(type(n) is not int or n<=0 for n in (self.batch,self.heads,self.tokens,self.dimension))
                or self.tokens%32 or type(self.to_physical) is not bool or self.jobs>=2**32
                or self.dtype_name not in ('bfloat16','float32')):
            raise ValueError('raw logical-head words require actual positive tiled sequence and explicit direction')

    @property
    def dtype(self):return getattr(torch,self.dtype_name)
    @property
    def physical_dimension(self):return (self.dimension+31)//32*32
    @property
    def logical_shape(self):return self.batch,self.heads,self.tokens,self.dimension
    @property
    def physical_shape(self):return self.batch*self.heads*self.tokens,self.physical_dimension
    @property
    def source_shape(self):return self.logical_shape if self.to_physical else self.physical_shape
    @property
    def output_shape(self):return self.physical_shape if self.to_physical else self.logical_shape
    @property
    def jobs(self):return self.batch*self.heads*(self.tokens//32)*(self.physical_dimension//32)

    def program(self):
        per_node=(self.jobs+109)//110;dt=self.physical_dimension//32
        reader='''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {
    Noc noc(0);
    const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
    const auto source=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),get_common_arg_val<uint32_t>(0),2048);
    CircularBuffer words(0);
    for(uint32_t local=0;local<@PER_NODE@u;++local){
        const uint32_t job=node*@PER_NODE@u+local;
        if(job>=@JOBS@u)continue;
        words.reserve_back(1);
        noc.async_read(source,CoreLocalMem<uint32_t>(words.get_write_ptr()),2048,{.page_id=job},{});
        noc.async_read_barrier();
        // Source and target have the same explicit physical page grid.
        // Clear ONLY non-model channels. Preserve active phase word sign bits.
        if(job%@DT@u+1==@DT@u && @D@u%32u){
            volatile tt_l1_ptr uint16_t* bits=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(words.get_write_ptr());
            for(uint32_t i=0;i<1024;++i){
                const uint32_t col=((i/256)%2)*16+i%16;
                if(col>=@D@u%32u)bits[i]=0u;
            }
        }
        words.push_back(1);
    }
}
'''
        for a,b in {'@PER_NODE@':per_node,'@JOBS@':self.jobs,'@DT@':dt,'@D@':self.dimension}.items():reader=reader.replace(a,str(b))
        from tt_finetune.kernels import tt_lang_dense_head_rows as dependency
        writer=(Path(dependency.__file__).parent/'cpp/dense_column_permutation_writer.cpp').read_text()
        writer=writer.replace('@PUBLISH_BITS@','0').replace('@JOBS@',str(self.jobs)).replace('@JOBS_PER_NODE@',str(per_node))
        program=dict(format_version=1,num_tensors=2,num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[10,9]),
            cb_configs=[dict(buffer_index=i,data_format='BFloat16',page_size=2048,
                total_size=2048*(2 if i<2 else 1),num_tiles=1,block_count=2 if i<2 else 1) for i in range(3)],
            kernels=[dict(thread_type='noc',cpp_source=reader,tensor_indices=[0],kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute',cpp_source='#include "api/compute/compute_kernel_api.h"\nvoid kernel_main() { return; }',tensor_indices=[],
                    kernel_config=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',fp32_dest_acc_en=True,
                        math_approx_mode=True,packer_l1_acc=False,dst_full_sync_en=False,unpack_to_dest_modes=['Default']*32)),
                dict(thread_type='noc',cpp_source=writer,tensor_indices=[1],kernel_config=dict(type='WriterKernelConfig'))])
        if self.dtype_name=='float32':
            for cb in program['cb_configs']:
                cb.update(data_format='Float32',page_size=4096,total_size=cb['block_count']*4096)
            for role in (0,2):
                code=program['kernels'][role]['cpp_source'].replace('2048','4096')
                code=code.replace('uint16_t*','uint32_t*')
                program['kernels'][role]['cpp_source']=code
        return program

    def identity(self):
        return hashlib.sha256(json.dumps(dict(plan=vars(self),program=self.program(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_typed_head_words(plan):
    if not isinstance(plan,TypedHeadWordsPlan):raise ValueError('head words require an explicit typed physical plan')
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if plan.to_physical:
        @ttl.operation(grid=GRID)
        def probe(source,output):
            incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1));outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as x:tx=ttl.copy(source[0,0,0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as x:
                    with outgoing.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with outgoing.wait() as x:tx=ttl.copy(x,output[0:1,0:1]);tx.wait()
    else:
        @ttl.operation(grid=GRID)
        def probe(source,output):
            incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1));outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as x:tx=ttl.copy(source[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as x:
                    with outgoing.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with outgoing.wait() as x:tx=ttl.copy(x,output[0,0,0:1,0:1]);tx.wait()
    identity=plan.identity();program=plan.program()
    def invoke(source,output):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(source,output)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=2;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.typed_head_word_view.'+identity,
        arg_roles=('in','out'),version_tag=identity)(invoke)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.physical_programs=operation.public_custom_calls=1;operation.safe_default=False
    @wraps(operation)
    def checked(source,output):
        if (tuple(source.shape)!=plan.source_shape or tuple(output.shape)!=plan.output_shape
                or source.dtype!=plan.dtype or output.dtype!=source.dtype
                or source.device.type!='xla' or output.device!=source.device):
            raise ValueError('logical head word transport changed its actual 4D/2D phase/device ABI')
        return operation(source,output)
    return checked
