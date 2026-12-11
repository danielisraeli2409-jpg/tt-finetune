"""Raw compact FP32 gradient to B/S/V, with exact positive-zero causal tails."""
import ast
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path
import torch
from tt_finetune.kernels.tt_lang_typed_head_words import TypedHeadWordsPlan

ttl = None
tt_lang_operation = None


@dataclass(frozen=True)
class CausalGradientWordsPlan:
    batch: int
    sequence: int
    vocabulary: int

    def __post_init__(self):
        if (any(type(v) is not int for v in vars(self).values())
                or self.batch <= 0 or self.sequence < 2 or self.vocabulary <= 0
                or self.pages >= 2**32):
            raise ValueError('causal gradient words require exact positive B/S/V')

    @property
    def columns(self): return (self.vocabulary+31)//32
    @property
    def row_tiles(self): return (self.sequence+31)//32
    @property
    def pages(self): return self.batch*self.row_tiles*self.columns
    @property
    def source_shape(self): return self.batch*(self.sequence-1), self.vocabulary
    @property
    def output_shape(self): return self.batch, self.sequence, self.vocabulary

    def program(self):
        value = TypedHeadWordsPlan(1, 1, 32, 32, True, 'float32').program()
        code = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
namespace {
FORCE_INLINE uint32_t face_offset(uint32_t row,uint32_t column){
 return (((row>>4u)<<1u)|(column>>4u))*256u+(row&15u)*16u+(column&15u);
}
}
void kernel_main(){
 constexpr uint32_t kPages=@PAGES@u,kPerCore=@PERCORE@u,kColumns=@COLUMNS@u;
 constexpr uint32_t kSequence=@SEQUENCE@u,kRowTiles=@ROW_TILES@u,kVocabulary=@VOCAB@u;
 const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
 const auto source=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,1>(),0>(),get_common_arg_val<uint32_t>(0),4096);
 const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),0>(),get_common_arg_val<uint32_t>(1),4096);
 CircularBuffer scratch(get_compile_time_arg_val(0));
 const uint32_t incoming=scratch.get_write_ptr(),outgoing=incoming+4096u;
 const auto* input_words=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(incoming);
 auto* output_words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(outgoing);
 Noc noc(0);
 for(uint32_t local=0;local<kPerCore;++local){
  const uint32_t page=node*kPerCore+local;
  if(page>=kPages)continue;
  const uint32_t physical_row_tile=page/kColumns,column_tile=page%kColumns;
  const uint32_t batch=physical_row_tile/kRowTiles,row_tile=physical_row_tile%kRowTiles;
  uint32_t retained_page=0xffffffffu;
  for(uint32_t row=0;row<32u;++row){
   const uint32_t token=row_tile*32u+row;
   const bool active=token+1u<kSequence;
   uint32_t compact=0;
   if(active){
    compact=batch*(kSequence-1u)+token;
    const uint32_t source_page=(compact/32u)*kColumns+column_tile;
    if(source_page!=retained_page){
     noc.async_read(source,CoreLocalMem<uint32_t>(incoming),4096,{.page_id=source_page},{});
     noc.async_read_barrier();retained_page=source_page;
    }
   }
   for(uint32_t column=0;column<32u;++column){
    const uint32_t word=active && column_tile*32u+column<kVocabulary?input_words[face_offset(compact%32u,column)]:0u;
    output_words[face_offset(row,column)]=word;
   }
  }
  noc.async_write(CoreLocalMem<uint32_t>(outgoing),output,4096,{}, {.page_id=page});
  noc.async_write_barrier();
 }
}
'''
        for key, item in dict(PAGES=self.pages, PERCORE=(self.pages+109)//110,
                              COLUMNS=self.columns, SEQUENCE=self.sequence,
                              ROW_TILES=self.row_tiles, VOCAB=self.vocabulary).items():
            code = code.replace('@'+key+'@', str(item))
        assert '@' not in code
        value['kernels'] = [dict(value['kernels'][0], cpp_source=code, tensor_indices=[0, 1])]
        value['cb_configs'] = [value['cb_configs'][0]]
        assert value['cb_configs'][0]['data_format'] == 'Float32'
        assert value['cb_configs'][0]['total_size'] == 8192
        return value

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='raw_FP32_causal_gradient_words_v1',
            geometry=vars(self), program=self.program(),
            implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=128)
def build_causal_gradient_words(plan):
    if type(plan) is not CausalGradientWordsPlan:
        raise ValueError('raw causal rows need their exact physical plan')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = ttl_module, decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(11, 10))
    def probe(source, output):
        incoming = ttl.make_dataflow_buffer_like(source, shape=(1, 1))
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1))

        @ttl.datamovement()
        def read():
            with incoming.reserve() as item:
                tx = ttl.copy(source[0:1, 0:1], item)
                tx.wait()

        @ttl.compute()
        def compute():
            with incoming.wait() as item:
                with outgoing.reserve() as target:
                    target.store(item)

        @ttl.datamovement()
        def write():
            with outgoing.wait() as item:
                tx = ttl.copy(item, output[0, 0:1, 0:1])
                tx.wait()

    identity, program = plan.identity(), plan.program()

    def invoke(source, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(source, output)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = 2
        compiled.program_sequence = [program]
        compiled.internal_tensors = []
        return result

    operation = tt_lang_operation(
        operation_id='tt_finetune.experimental.causal_FP32_row_words.'+identity,
        version_tag=identity, arg_roles=('in', 'out'))(invoke)

    @wraps(operation)
    def checked(source, output):
        if (source is output or source.device.type != 'xla'
                or source.dtype != torch.float32 or output.dtype != torch.float32
                or source.device != output.device or tuple(source.shape) != plan.source_shape
                or tuple(output.shape) != plan.output_shape):
            raise ValueError('raw causal rows changed their actual FP32/XLA rank3/rank2 ABI')
        return operation(source, output)

    checked.plan = plan
    checked.safe_default = False
    checked.no_floating_point_compute_or_repacking = True
    return checked
