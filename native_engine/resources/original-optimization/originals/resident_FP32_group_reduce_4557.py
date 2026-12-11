"""Direct tiled GQA handoff using the existing exact SDK H-reduction.

Recreate the literal transpose(group,H) in bounded per-core L1, use the
resident owner's FPU REDUCE_COL contract, and assemble output rows locally.
No full permuted DRAM tensor or new arithmetic/rounding contract.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib,json
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
R=Path(__file__).resolve().parent
CPP=R/'source560-phased-head-schedule-001/source-qualified-001/tt_finetune/kernels/cpp'
SOURCE=Path(__file__).resolve()
ttl=None

@dataclass(frozen=True)
class FP32GroupReduce:
 batch:int
 heads:int
 kv_heads:int
 tokens:int
 dimension:int
 def __post_init__(self):
  if any(type(n)is not int or n<=0 for n in vars(self).values())or self.heads%self.kv_heads or self.tokens%32 or self.dimension%32:
   raise ValueError('EXACT_FP32_GROUP_REDUCE_REQUIRES_PHYSICAL_TILED_B_H_KV_S_D')
  if self.group==1:raise ValueError('MHA_IDENTITY_MUST_NOT_INTRODUCE_A_TF32_H_REDUCTION')
  if self.cb_bytes+131072>1395968 or self.batch*self.heads*self.tokens*self.dimension*4>=2**32:
   raise ValueError('EXACT_FP32_GROUP_REDUCE_L1_OR_ADDRESS_CAPACITY')
 @property
 def group(self):return self.heads//self.kv_heads
 @property
 def group_tiles(self):return(self.group+31)//32
 @property
 def shape(self):return(self.batch*self.heads*self.tokens,self.dimension)
 @property
 def output_shape(self):return(self.batch*self.kv_heads*self.tokens,self.dimension)
 @property
 def jobs(self):return self.batch*self.kv_heads*(self.tokens//32)*(self.dimension//32)
 @property
 def cb_bytes(self):return(self.group+6)*4096
 def program(self):
  values={'@G@':self.group,'@GT@':self.group_tiles,'@H@':self.heads,'@KV@':self.kv_heads,'@S@':self.tokens,'@D@':self.dimension,'@JOBS@':self.jobs}
  expand=lambda s:replace_all(s,values)
  # Same face packing and reduction helper as the historical raw-FP32 owner.
  original=(CPP/'attention_resident_backward_compute.cpp').read_text()
  start=original.index('template <uint32_t packed_rows_id, uint32_t scaler_id, uint32_t reduced_rows_id>\nFORCE_INLINE void exact_gqa_h_reduce')
  end=block_end(original,original.index('{',start))
  helper=original[start:end]
  if self.group_tiles>1:helper=helper.replace('ReduceInputBlockShape::single()','ReduceInputBlockShape::of('+str(self.group_tiles)+',1,1)')
  reader=expand(r'''
#include <cstdint>
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
namespace {constexpr uint32_t face_offset(uint32_t row,uint32_t right){return ((row/16)*2+right)*1024+(row%16)*64;}}
void kernel_main(){
 Noc noc0(0);const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
 constexpr uint32_t st=@S@u/32,dt=@D@u/32;
 const auto input=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,5>(),0>(),get_common_arg_val<uint32_t>(0),4096);
 CircularBuffer packed(0),scaler(1),stage(4);
 dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<1,ckernel::PoolType::SUM,ckernel::ReduceDim::REDUCE_COL>();
 for(uint32_t job=node;job<@JOBS@u;job+=110u){
  const uint32_t d=job%dt,row=(job/dt)%st,kv=job/(dt*st),batch=kv/@KV@u,head=(kv%@KV@u)*@G@u;
  stage.reserve_back(@G@u);
  const uint32_t stage_base=stage.get_write_ptr();
  for(uint32_t member=0;member<@G@u;++member){
   const uint32_t page=((batch*@H@u+head+member)*st+row)*dt+d;
   noc0.async_read(input,CoreLocalMem<uint32_t>(stage_base+member*4096u),4096,{.page_id=page},{});
  }
  noc0.async_read_barrier();stage.push_back(@G@u);stage.wait_front(@G@u);
  for(uint32_t logical_row=0;logical_row<32;++logical_row)for(uint32_t group_tile=0;group_tile<@GT@u;++group_tile){
   packed.reserve_back(1);noc0.async_write_zeros(packed,4096);noc0.write_zeros_l1_barrier();
   const uint32_t destination=packed.get_write_ptr();
   for(uint32_t member=group_tile*32;member<@G@u&&member<(group_tile+1)*32;++member)for(uint32_t right=0;right<2;++right){
    noc_async_write(stage_base+member*4096u+face_offset(logical_row,right),get_noc_addr(destination+face_offset(member%32,right)),64);
   }
   noc_async_write_barrier();packed.push_back(1);
  }
  // All NoC reads of private staged tiles completed before the final push.
  stage.pop_front(@G@u);
 }
}
''')
  compute='''#define FP32_DEST_ACC_EN 1
#include <cstdint>
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
'''+helper+expand(r'''
void kernel_main(){
 const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
 compute_kernel_hw_startup(0,1,2);
 for(uint32_t job=node;job<@JOBS@u;job+=110u)exact_gqa_h_reduce<0,1,2>(32);
 CircularBuffer scaler(1);scaler.pop_front(1);
}
''')
  writer=expand(r'''
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
namespace {constexpr uint32_t face_offset(uint32_t row,uint32_t right){return ((row/16)*2+right)*1024+(row%16)*64;}}
void kernel_main(){
 Noc noc1(1);const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
 const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,5>(),0>(),get_common_arg_val<uint32_t>(0),4096);
 CircularBuffer reduced(2),assembled(3);
 for(uint32_t job=node;job<@JOBS@u;job+=110u){
  assembled.reserve_back(1);const uint32_t destination=assembled.get_write_ptr();
  for(uint32_t row=0;row<32;++row){
   reduced.wait_front(1);const uint32_t source=reduced.get_read_ptr();
   for(uint32_t right=0;right<2;++right)noc_async_write(source+face_offset(0,right),get_noc_addr(destination+face_offset(row,right)),64);
   noc_async_write_barrier();reduced.pop_front(1);
  }
  assembled.push_back(1);assembled.wait_front(1);
  noc1.async_write(CoreLocalMem<uint32_t>(assembled.get_read_ptr()),output,4096,{},{.page_id=job});
  noc1.async_write_barrier();assembled.pop_front(1);
 }
}
''')
  cbs=[dict(buffer_index=i,data_format='Float32',page_size=4096,total_size=n*4096,num_tiles=1,block_count=n)for i,n in enumerate((2,1,2,1,self.group))]
  return dict(format_version=1,num_tensors=2,num_pipe_sync_semaphores=0,core_range=dict(start=[0,0],end=[10,9]),cb_configs=cbs,kernels=[
   dict(thread_type='noc',cpp_source=reader,tensor_indices=[0],kernel_config=dict(type='ReaderKernelConfig')),
   dict(thread_type='compute',cpp_source=compute,tensor_indices=[],kernel_config=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',fp32_dest_acc_en=True,math_approx_mode=True,packer_l1_acc=False,dst_full_sync_en=False,unpack_to_dest_modes=['Default']*32)),
   dict(thread_type='noc',cpp_source=writer,tensor_indices=[1],kernel_config=dict(type='WriterKernelConfig'))])
 def identity(self):
  return hashlib.sha256(SOURCE.read_bytes()+json.dumps(dict(geometry=vars(self),program=self.program()),sort_keys=True).encode()).hexdigest()

def replace_all(s,values):
 for k,v in values.items():s=s.replace(k,str(v))
 return s

@lru_cache(maxsize=16)
def build(plan):
 global ttl
 if ttl is None:
  import ttl as ttl_module
  ttl=ttl_module
 from tt_torch.tt_lang import tt_lang_operation
 from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
 from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
 @ttl.operation(grid=(1,1))
 def probe(source,out):
  incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1));outgoing=ttl.make_dataflow_buffer_like(out,shape=(1,1))
  @ttl.datamovement()
  def read():
   with incoming.reserve()as x:tx=ttl.copy(source[0:1,0:1],x);tx.wait()
  @ttl.compute()
  def compute():
   with incoming.wait()as x:
    with outgoing.reserve()as y:y.store(x)
  @ttl.datamovement()
  def write():
   with outgoing.wait()as y:tx=ttl.copy(y,out[0:1,0:1]);tx.wait()
 identity=plan.identity();program=plan.program()
 @tt_lang_operation(operation_id='tt_finetune.experimental.direct_FP32_group_H_reduce.'+identity,arg_roles=('in','out'),version_tag=identity)
 def operation(source,out):
  _clear_ttl_compile_wrapper_cache(probe);result=probe(source,out);compiled=compiled_ttl_program(probe)
  compiled.num_tensors=2;compiled.program_sequence=[program];compiled.internal_tensors=[]
  return result
 operation.programs=[program];return operation
