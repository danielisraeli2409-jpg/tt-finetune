"""Opt-in rank3 BF16 loss transport; no default selection or memory credit.

Compact the actual B*(S-1) rows without tiled reshape maps, or publish an
ordered completed-gradient chunk to B/S/V state. No floating-point operations.
The caller must separately qualify the loss contract and physical allocations.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import torch
from tt_finetune.kernels.tt_lang_typed_head_words import TypedHeadWordsPlan

ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class BatchedNLLWordsPlan:
    batch_size: int
    sequence_length: int
    vocabulary_size: int
    direction: str
    begin: int = 0
    rows: int = 0

    def __post_init__(self):
        if (any(type(n) is not int for n in (self.batch_size, self.sequence_length,
                self.vocabulary_size, self.begin, self.rows))
                or self.batch_size <= 0 or self.sequence_length <= 0 or self.sequence_length % 32
                or not 0 < self.vocabulary_size < 2**31
                or self.batch_size*self.sequence_length >= 2**31
                or self.direction not in ('compact', 'publish')):
            raise ValueError('batched NLL words need actual tiled B/S/V and an explicit direction')
        if self.direction == 'compact':
            if self.begin != 0 or self.rows != 0:
                raise ValueError('compact logits transport owns the entire original reduction domain')
        elif (not 0 <= self.begin < self.compact_rows or self.begin % 32
                or not 0 < self.rows <= self.compact_rows-self.begin
                or self.rows % 32 and self.begin+self.rows != self.compact_rows):
            raise ValueError('gradient publication needs ordered aligned chunks with an actual final tail')
        if self.total_pages >= 2**32 or self.pages_per_core*110 >= 2**32:
            raise ValueError('batched NLL words exceed the physical UINT32 page domain')

    @property
    def compact_rows(self): return self.batch_size*(self.sequence_length-1)
    @property
    def physical_shape(self): return self.batch_size, self.sequence_length, self.vocabulary_size
    @property
    def compact_shape(self): return self.compact_rows, self.vocabulary_size
    @property
    def source_shape(self):
        return self.physical_shape if self.direction == 'compact' else (self.rows, self.vocabulary_size)
    @property
    def output_shape(self): return self.compact_shape if self.direction == 'compact' else self.physical_shape
    @property
    def output_rows(self):
        return self.compact_rows if self.direction == 'compact' else self.batch_size*self.sequence_length
    @property
    def first(self): return self.direction == 'compact' or self.begin == 0
    @property
    def arg_roles(self): return ('in', 'out') if self.first else ('in', 'in', 'out')
    @property
    def column_tiles(self): return (self.vocabulary_size+31)//32
    @property
    def total_pages(self): return (self.output_rows+31)//32*self.column_tiles
    @property
    def pages_per_core(self): return (self.total_pages+109)//110

    def row_source(self, row):
        """HOST addressing descriptor, not a floating-point reference."""
        if type(row) is not int or not 0 <= row < (self.output_rows+31)//32*32:
            raise ValueError('word transport row is outside its physical output')
        if row >= self.output_rows:
            return 'zero', None
        if self.direction == 'compact':
            batch, token = divmod(row, self.sequence_length-1)
            return 'source', batch*self.sequence_length+token
        batch, token = divmod(row, self.sequence_length)
        if token == self.sequence_length-1:
            return 'zero', None
        compact = batch*(self.sequence_length-1)+token
        if self.begin <= compact < self.begin+self.rows:
            return 'source', compact-self.begin
        return ('zero', None) if self.first else ('previous', row)

    def program(self):
        # Reuse the existing explicit three-CB raw-head transport layout.
        # No generated compute, scalar conversion, row map tensor or alias CB.
        program = TypedHeadWordsPlan(1, 1, 32, 32, True).program()
        out_index = len(self.arg_roles)-1
        cpp = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main(){
    constexpr uint32_t kColumns=@COLS@u,kPages=@PAGES@u,kPerCore=@PER_CORE@u;
    constexpr uint32_t kS=@SEQUENCE@u,kOutputRows=@OUTPUT_ROWS@u,kVocabulary=@VOCAB@u;
    const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
    const auto source=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),get_common_arg_val<uint32_t>(0),2048);
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<@OUT@,3>(),0>(),get_common_arg_val<uint32_t>(@OUT@),2048);
    @PREVIOUS_ACCESSOR@
    CircularBuffer destination(0),incoming0(1),incoming1(2);
    Noc noc(0);
    const uint32_t output_l1=destination.get_write_ptr();
    const uint32_t input_l1[2]={incoming0.get_write_ptr(),incoming1.get_write_ptr()};
    auto* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output_l1);
    for(uint32_t local=0;local<kPerCore;++local){
        const uint32_t page=node*kPerCore+local;
        if(page>=kPages)continue;
        @INITIALIZE@
        uint32_t cached_page[2]={0xffffffffu,0xffffffffu};
        for(uint32_t row=0;row<32u;++row){
            const uint32_t output_row=(page/kColumns)*32u+row;
            uint32_t source_row=0u;
            bool transfer=false,clear=false;
            @ROW_MAPPING@
            uint32_t input_address=0u;
            if(transfer){
                const uint32_t source_page=(source_row/32u)*kColumns+page%kColumns;
                uint32_t slot=0u;
                if(cached_page[1]==source_page)slot=1u;
                else if(cached_page[0]!=source_page){
                    slot=cached_page[0]==0xffffffffu?0u:(cached_page[1]==0xffffffffu?1u:0u);
                    noc.async_read(source,CoreLocalMem<uint32_t>(input_l1[slot]),2048,{.page_id=source_page},{});
                    noc.async_read_barrier();
                    cached_page[slot]=source_page;
                }
                input_address=input_l1[slot];
            }
            auto* input=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input_address);
            for(uint32_t pair=0;pair<16u;++pair){
                const uint32_t index=((row/16u)*2u+pair/8u)*128u+(row%16u)*8u+pair%8u;
                uint32_t word=clear?0u:words[index];
                if(transfer){
                    const uint32_t r=source_row%32u;
                    const uint32_t at=((r/16u)*2u+pair/8u)*128u+(r%16u)*8u+pair%8u;
                    word=input[at];
                }
                const uint32_t column=(page%kColumns)*32u+2u*pair;
                const uint32_t mask=(column<kVocabulary?0x0000ffffu:0u)|(column+1u<kVocabulary?0xffff0000u:0u);
                words[index]=word&mask;
            }
        }
        noc.async_write(CoreLocalMem<uint32_t>(output_l1),output,2048,{}, {.page_id=page});
        noc.async_write_barrier();
    }
}
'''
        previous = ('' if self.first else
            'const auto previous=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),0>(),get_common_arg_val<uint32_t>(1),2048);')
        initialize = ('for(uint32_t i=0;i<512u;++i)words[i]=0u;' if self.first else
            'noc.async_read(previous,CoreLocalMem<uint32_t>(output_l1),2048,{.page_id=page},{});\n        noc.async_read_barrier();')
        if self.direction == 'compact':
            mapping = '''if(output_row<kOutputRows){
                source_row=(output_row/(kS-1u))*kS+output_row%(kS-1u);transfer=true;
            }else clear=true;'''
        else:
            mapping = '''const uint32_t token=output_row%kS;
            if(output_row>=kOutputRows || token==kS-1u)clear=true;
            else{
                const uint32_t compact=(output_row/kS)*(kS-1u)+token;
                if(compact>=@BEGIN@u && compact<@END@u){source_row=compact-@BEGIN@u;transfer=true;}
            }'''.replace('@BEGIN@', str(self.begin)).replace('@END@', str(self.begin+self.rows))
        values = dict(COLS=self.column_tiles, PAGES=self.total_pages, PER_CORE=self.pages_per_core,
            SEQUENCE=self.sequence_length, OUTPUT_ROWS=self.output_rows, VOCAB=self.vocabulary_size,
            OUT=out_index, PREVIOUS_ACCESSOR=previous, INITIALIZE=initialize, ROW_MAPPING=mapping)
        for key, value in values.items(): cpp = cpp.replace('@'+key+'@', str(value))
        assert '@' not in cpp
        kernel = dict(program['kernels'][0], cpp_source=cpp, tensor_indices=list(range(len(self.arg_roles))))
        program.update(num_tensors=len(self.arg_roles), kernels=[kernel])
        return program

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='experimental_rank3_compact_NLL_rows_raw_words_v1',
            geometry=vars(self), program=self.program(),
            existing_raw_head_transport=TypedHeadWordsPlan(1, 1, 32, 32, True).identity(),
            implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=128)
def build_batched_nll_words(plan):
    if type(plan) is not BatchedNLLWordsPlan:
        raise ValueError('batched NLL words require their actual typed physical plan')
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if plan.direction == 'compact':
        @ttl.operation(grid=(11, 10))
        def probe(source, output):
            incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1));outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:tx=ttl.copy(source[0,0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with outgoing.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with outgoing.wait() as item:tx=ttl.copy(item,output[0:1,0:1]);tx.wait()
    else:
        @ttl.operation(grid=(11, 10))
        def probe(source, output):
            incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1));outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:tx=ttl.copy(source[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with outgoing.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with outgoing.wait() as item:tx=ttl.copy(item,output[0,0:1,0:1]);tx.wait()

    def install(source, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(source,output)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(plan.arg_roles)
        compiled.program_sequence=[plan.program()]
        compiled.internal_tensors=[]
        return result
    if plan.first:
        def invoke(source, output): return install(source, output)
    else:
        def invoke(source, previous, output): return install(source, output)
    identity=plan.identity()
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.batched_nll_words.'+identity,
        version_tag=identity,arg_roles=plan.arg_roles)(invoke)

    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(plan.arg_roles) or not all(isinstance(t,torch.Tensor) for t in args)
                or args[0].device.type!='xla' or any(t.device!=args[0].device or t.dtype!=torch.bfloat16 for t in args)
                or tuple(args[0].shape)!=plan.source_shape
                or any(tuple(t.shape)!=plan.output_shape for t in args[1:])
                or any(args[0] is t for t in args[1:])):
            raise ValueError('batched NLL words lost actual BF16/XLA rank3 transport or ordered state ABI')
        return operation(*args)
    checked.plan=plan
    checked.safe_default=False
    checked.production_routing=False
    checked.no_compute_unpack_pack_or_floating_point_arithmetic=True
    checked.physical_programs=checked.public_custom_calls=1
    return checked
