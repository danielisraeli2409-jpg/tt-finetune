"""Opt-in raw FP32 row publication into one preplanned full logical plane.

No concatenation, floating-point compute, reduction or implicit alias credit.
Different output storage gets the full previous plane; identical addresses
skip only unchanged pages. Logical and physical tail words are explicit zero.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch
from tt_finetune.kernels.tt_lang_typed_head_words import TypedHeadWordsPlan

ttl = None
tt_lang_operation = None


@dataclass(frozen=True)
class FP32RowAssemblyPlan:
    total_rows: int
    vocabulary: int
    begin: int
    rows: int

    def __post_init__(self):
        if (any(type(v) is not int for v in vars(self).values())
                or min(self.total_rows, self.vocabulary, self.rows) <= 0
                or self.begin < 0 or self.begin % 32
                or self.begin+self.rows > self.total_rows
                or self.rows % 32 and self.begin+self.rows != self.total_rows
                or self.pages >= 2**32):
            raise ValueError('raw FP32 assembly requires exact aligned row origin and final tail')

    @property
    def first(self): return self.begin == 0
    @property
    def columns(self): return (self.vocabulary+31)//32
    @property
    def pages(self): return (self.total_rows+31)//32*self.columns
    @property
    def output_shape(self): return self.total_rows, self.vocabulary
    @property
    def source_shape(self): return self.rows, self.vocabulary
    @property
    def arg_roles(self): return ('in', 'out') if self.first else ('in', 'in', 'out')

    def program(self):
        value = TypedHeadWordsPlan(1, 1, 32, 32, True, 'float32').program()
        output_index = len(self.arg_roles)-1
        code = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main(){
 constexpr uint32_t kPages=@PAGES@u,kPerCore=@PERCORE@u,kColumns=@COLUMNS@u;
 constexpr uint32_t kRows=@TOTAL@u,kVocabulary=@VOCAB@u,kBegin=@BEGIN@u,kChunk=@ROWS@u;
 const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
 const auto source=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,1>(),0>(),get_common_arg_val<uint32_t>(0),4096);
 const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<@OUT@,1>(),0>(),get_common_arg_val<uint32_t>(@OUT@),4096);
 @PREVIOUS@
 CircularBuffer scratch(get_compile_time_arg_val(0));
 const uint32_t tile=scratch.get_write_ptr();
 auto* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
 Noc noc(0);
 for(uint32_t local=0;local<kPerCore;++local){
  const uint32_t page=node*kPerCore+local;
  if(page>=kPages)continue;
  const uint32_t row_tile=page/kColumns,column_tile=page%kColumns;
  const bool incoming=row_tile>=kBegin/32u && row_tile<(kBegin+kChunk+31u)/32u;
  const bool tail_rows=(kRows%32u) && row_tile+1u==(kRows+31u)/32u;
  const bool tail_columns=(kVocabulary%32u) && column_tile+1u==kColumns;
  @SKIP@
  if(incoming){
   noc.async_read(source,CoreLocalMem<uint32_t>(tile),4096,{.page_id=page-(kBegin/32u)*kColumns},{});
   noc.async_read_barrier();
  }else{
   @PRESERVE@
  }
  if(tail_rows || tail_columns){
   for(uint32_t i=0;i<1024u;++i){
    const uint32_t face=i/256u,within=i%256u;
    const uint32_t row=row_tile*32u+(face/2u)*16u+within/16u;
    const uint32_t column=column_tile*32u+(face%2u)*16u+within%16u;
    if(row>=kRows || column>=kVocabulary)words[i]=0u;
   }
  }
  noc.async_write(CoreLocalMem<uint32_t>(tile),output,4096,{}, {.page_id=page});
  noc.async_write_barrier();
 }
}
'''
        previous = '' if self.first else (
            'const auto previous=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),0>(),get_common_arg_val<uint32_t>(1),4096);')
        skip = '' if self.first else (
            'if(get_common_arg_val<uint32_t>(1)==get_common_arg_val<uint32_t>(2) && !incoming && !tail_rows && !tail_columns)continue;')
        preserve = ('for(uint32_t i=0;i<1024u;++i)words[i]=0u;' if self.first else
            'noc.async_read(previous,CoreLocalMem<uint32_t>(tile),4096,{.page_id=page},{});noc.async_read_barrier();')
        values = dict(PAGES=self.pages, PERCORE=(self.pages+109)//110, COLUMNS=self.columns,
                      TOTAL=self.total_rows, VOCAB=self.vocabulary, BEGIN=self.begin,
                      ROWS=self.rows, OUT=output_index, PREVIOUS=previous, SKIP=skip, PRESERVE=preserve)
        for key, item in values.items(): code = code.replace('@'+key+'@', str(item))
        assert '@' not in code
        value['num_tensors'] = len(self.arg_roles)
        value['kernels'] = [dict(value['kernels'][0], cpp_source=code,
                                 tensor_indices=list(range(len(self.arg_roles))))]
        value['cb_configs'] = [value['cb_configs'][0]]
        assert value['cb_configs'][0]['data_format'] == 'Float32'
        assert value['cb_configs'][0]['total_size'] == 8192
        return value

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='raw_FP32_aligned_row_assembly_v1',
            geometry=vars(self), program=self.program(),
            implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=256)
def build_row_assembly(plan):
    if type(plan) is not FP32RowAssemblyPlan:
        raise ValueError('raw FP32 assembly requires its exact physical plan')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(11, 10))
    def probe(source, output):
        incoming = ttl.make_dataflow_buffer_like(source, shape=(1, 1))
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as tile:
                tx = ttl.copy(source[0:1, 0:1], tile)
                tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as tile:
                with outgoing.reserve() as target: target.store(tile)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as tile:
                tx = ttl.copy(tile, output[0:1, 0:1])
                tx.wait()

    def install(source, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(source, output)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = len(plan.arg_roles)
        compiled.program_sequence = [plan.program()]
        compiled.internal_tensors = []
        return result
    if plan.first:
        def invoke(source, output): return install(source, output)
    else:
        def invoke(source, previous, output): return install(source, output)
    identity = plan.identity()
    operation = tt_lang_operation(operation_id='tt_finetune.experimental.FP32_row_assembly.'+identity,
        version_tag=identity, arg_roles=plan.arg_roles)(invoke)

    def checked(*args):
        if (len(args) != len(plan.arg_roles) or args[0].device.type != 'xla'
                or any(t.dtype != torch.float32 or t.device != args[0].device for t in args)
                or tuple(args[0].shape) != plan.source_shape
                or any(tuple(t.shape) != plan.output_shape for t in args[1:])):
            raise ValueError('raw FP32 assembly changed its exact geometry/device/precision ABI')
        return operation(*args)
    checked.plan = plan
    checked.safe_default = False
    return checked
