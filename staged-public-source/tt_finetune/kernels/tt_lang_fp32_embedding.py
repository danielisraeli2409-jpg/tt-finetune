"""Generic Float32 embedding gather/VJP through existing raw-word TT-Lang ABI.

The SDK's BF16/BF8 embedding algorithms are left unchanged. This new finite
FP32 semantic contract uses true IEEE-RNE accumulation in flattened source
index order; it is not OriginalTT numerical acceptance. Scratch is three
4096-byte tiles/core, no one-hot matrix, atomic scatter or CPU execution.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path
import torch
from .tt_lang_typed_head_words import TypedHeadWordsPlan

CONTRACT='NATIVE_FP32_EMBEDDING_ORDERED_WORDS_V1'
ttl = tt_lang_operation = None

@dataclass(frozen=True)
class FP32EmbeddingPlan:
    tokens:int
    rows:int
    columns:int
    direction:str
    padding_idx:int=-1
    scale_grad_by_freq:bool=False

    def __post_init__(self):
        if (any(type(n)is not int or not 0<n<2**31 for n in(self.tokens,self.rows,self.columns))
                or self.direction not in('gather','vjp')or type(self.padding_idx)is not int
                or not -1<=self.padding_idx<self.rows or type(self.scale_grad_by_freq)is not bool
                or self.pages>=2**32 or self.source_pages>=2**32):
            raise ValueError('FP32 embedding needs positive actual I32-index geometry and explicit semantics')

    @property
    def output_rows(self):return self.tokens if self.direction=='gather'else self.rows
    @property
    def output_buffer_shape(self):
        # Identity markers use an existing complete physical tile backing for
        # tiny logical outputs; actual mathematical vocab/geometry is unedited.
        if self.output_rows*self.columns<12:
            return ((self.output_rows+31)//32*32,(self.columns+31)//32*32)
        return self.output_rows,self.columns
    @property
    def source_rows(self):return self.rows if self.direction=='gather'else self.tokens
    @property
    def column_tiles(self):return (self.columns+31)//32
    @property
    def pages(self):return (self.output_rows+31)//32*self.column_tiles
    @property
    def source_pages(self):return (self.source_rows+31)//32*self.column_tiles
    @property
    def scratch_bytes_per_core(self):return 3*4096

    def program(self):
        # Reuse accepted raw Float32 head-word tensor/CB descriptors; all
        # numerical/dataflow work is explicit below, with no compute unpack.
        program=TypedHeadWordsPlan(1,1,32,32,True,'float32').program()
        for cb in program['cb_configs']:cb.update(total_size=4096,block_count=1)
        arithmetic=(Path(__file__).with_name('cpp')/'embedding_fp32_rne.hpp').read_text().replace('#pragma once','')
        common='''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
@ARITHMETIC@
inline uint32_t fp32_tile_word(uint32_t r,uint32_t c){return ((r/16u)*2u+c/16u)*256u+(r%16u)*16u+c%16u;}
void kernel_main(){
 constexpr uint32_t tokens=@TOKENS@u,rows=@ROWS@u,columns=@COLS@u,ct=@CT@u,pages=@PAGES@u,per_core=@PER_CORE@u;
 const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
 const auto ids=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),get_common_arg_val<uint32_t>(0),4096);
 const auto source=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),0>(),get_common_arg_val<uint32_t>(1),4096);
 const auto destination=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,3>(),0>(),get_common_arg_val<uint32_t>(2),4096);
 CircularBuffer output(0),scratch(1),index_scratch(2);Noc noc(0);
 const uint32_t oa=output.get_write_ptr(),sa=scratch.get_write_ptr(),ia=index_scratch.get_write_ptr();
 volatile tt_l1_ptr uint32_t*out=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(oa);
 volatile tt_l1_ptr uint32_t*in=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sa);
 volatile tt_l1_ptr uint32_t*ix=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ia);
 for(uint32_t local=0;local<per_core;++local){
  const uint32_t page=node*per_core+local;if(page>=pages)continue;
  for(uint32_t w=0;w<1024u;++w)out[w]=0u;
  uint32_t cached_ids=0xffffffffu,cached_source=0xffffffffu;
  @BODY@
  noc.async_write(CoreLocalMem<uint32_t>(oa),destination,4096,{}, {.page_id=page});noc.async_write_barrier();
 }
}
'''
        read_id='''const uint32_t ip=token/32u;
 if(ip!=cached_ids){noc.async_read(ids,CoreLocalMem<uint32_t>(ia),4096,{.page_id=ip},{});noc.async_read_barrier();cached_ids=ip;}
 const uint32_t id=ix[fp32_tile_word(token%32u,0)];'''
        read_source='''if(sp!=cached_source){noc.async_read(source,CoreLocalMem<uint32_t>(sa),4096,{.page_id=sp},{});noc.async_read_barrier();cached_source=sp;}'''
        if self.direction=='gather':
            body='''for(uint32_t r=0;r<32u;++r){
 const uint32_t token=(page/ct)*32u+r;if(token>=tokens)continue;
 @READ_ID@
 // Invalid indices never issue an out-of-range NoC read. NaN is an explicit
 // invalid-input signal; valid input range is also bound by the data contract.
 if(id>=rows){for(uint32_t c=0;c<32u;++c)if((page%ct)*32u+c<columns)out[fp32_tile_word(r,c)]=0x7fc00000u;continue;}
 const uint32_t sp=(id/32u)*ct+page%ct;@READ_SOURCE@
 for(uint32_t c=0;c<32u;++c)if((page%ct)*32u+c<columns)out[fp32_tile_word(r,c)]=in[fp32_tile_word(id%32u,c)];
}'''
        else:
            counts='''uint32_t frequencies[32];for(uint32_t r=0;r<32u;++r)frequencies[r]=0;
for(uint32_t token=0;token<tokens;++token){@READ_ID@
 if(id<rows&&id/32u==page/ct)++frequencies[id%32u];}
'''if self.scale_grad_by_freq else''
            scale='''value=native_embedding_fp32::multiply_rne(value,native_embedding_fp32::reciprocal_count_rne(frequencies[id%32u]));'''if self.scale_grad_by_freq else''
            body=counts+'''for(uint32_t token=0;token<tokens;++token){@READ_ID@
 if(id>=rows||id/32u!=page/ct||id==@PADDING@u)continue;
 const uint32_t sp=(token/32u)*ct+page%ct;@READ_SOURCE@
 for(uint32_t c=0;c<32u;++c){if((page%ct)*32u+c>=columns)continue;
  uint32_t value=in[fp32_tile_word(token%32u,c)];@SCALE@
  const uint32_t at=fp32_tile_word(id%32u,c);out[at]=native_embedding_fp32::add_rne(out[at],value);
 }
}'''
            body=body.replace('@SCALE@',scale).replace('@PADDING@',str(self.padding_idx if self.padding_idx>=0 else 0xffffffff))
        body=body.replace('@READ_ID@',read_id).replace('@READ_SOURCE@',read_source)
        values=dict(ARITHMETIC=arithmetic if self.direction=='vjp'else'',TOKENS=self.tokens,ROWS=self.rows,COLS=self.columns,
            CT=self.column_tiles,PAGES=self.pages,PER_CORE=(self.pages+109)//110,BODY=body)
        for key,value in values.items():common=common.replace('@'+key+'@',str(value))
        if '@'in common:raise RuntimeError('Unexpanded FP32 embedding kernel marker')
        kernel=dict(program['kernels'][0],cpp_source=common,tensor_indices=[0,1,2])
        program.update(num_tensors=3,kernels=[kernel])
        return program

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract=CONTRACT,geometry=vars(self),program=self.program(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=64)
def build_fp32_embedding(plan):
    if type(plan)is not FP32EmbeddingPlan:raise ValueError('Embedding needs its actual typed plan')
    # TTL recognizes its module through function globals. A local module
    # capture is rejected by the compiler before this raw-word program binds.
    # Reuse the established lazy-global convention of typed head-word kernels.
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = ttl_module, decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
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
            with outgoing.wait()as x:tx=ttl.copy(x,output[0:1,0:1]);tx.wait()
    identity=plan.identity();program=plan.program()
    def invoke(indices,source,output):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(source,output)
        compiled=compiled_ttl_program(probe);compiled.num_tensors=3;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.native.fp32_embedding.'+identity,
        version_tag=identity,arg_roles=('in','in','out'))(invoke)
    @wraps(operation)
    def checked(indices,source,output):
        if (any(not isinstance(x,torch.Tensor)for x in(indices,source,output))or source.device.type!='xla'
                or any(x.device!=source.device for x in(indices,output))or indices.dtype!=torch.int32
                or source.dtype!=torch.float32 or output.dtype!=torch.float32
                or tuple(indices.shape)!=(plan.tokens,1)or tuple(source.shape)!=(plan.source_rows,plan.columns)
                or tuple(output.shape)!=plan.output_buffer_shape or source is output or indices is output):
            raise ValueError('FP32 embedding lost exact typed device input/output ownership')
        return operation(indices,source,output)
    checked.plan=plan;checked.programs=[program];checked.safe_default=False
    checked.contract=CONTRACT;checked.public_custom_calls=checked.physical_programs=1
    return checked
