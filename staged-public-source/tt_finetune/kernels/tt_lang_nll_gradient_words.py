"""Opt-in raw BF16 gradient publication; no arithmetic, concat or unpack/pack.

One completed row tile updates sequence-linear output state. Untouched pages
are explicitly preserved, even if runtime output storage differs from input.
The first update initializes every other word to +0. Current owner is B1 only;
this primitive neither asserts batching support nor changes a loss contract.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import inspect
import json
from pathlib import Path

import torch

from .tt_lang_program_composition import make_serialized_page_copy_bitwise


@dataclass(frozen=True)
class NLLGradientWordsPlan:
    sequence_length: int
    vocabulary_size: int
    begin: int
    rows: int

    def __post_init__(self):
        if (any(type(n) is not int for n in vars(self).values())
                or not 2 <= self.sequence_length < 2**31
                or not 0 < self.vocabulary_size < 2**31
                or not 0 <= self.begin < self.sequence_length-1 or self.begin%32
                or not 0 < self.rows <= self.sequence_length-1-self.begin
                or (self.rows%32 and self.begin+self.rows != self.sequence_length-1)
                or self.total_pages >= 2**32 or self.pages_per_core*110 >= 2**32):
            raise ValueError('gradient words require bounded tile-aligned row updates and an actual final tail')

    @property
    def first(self): return self.begin == 0
    @property
    def chunk_shape(self): return self.rows, self.vocabulary_size
    @property
    def state_shape(self): return self.sequence_length, self.vocabulary_size
    @property
    def column_tiles(self): return (self.vocabulary_size+31)//32
    @property
    def total_pages(self): return (self.sequence_length+31)//32*self.column_tiles
    @property
    def pages_per_core(self): return (self.total_pages+109)//110
    @property
    def begin_page(self): return self.begin//32*self.column_tiles
    @property
    def end_page(self): return (self.begin+self.rows+31)//32*self.column_tiles
    @property
    def arg_roles(self): return ('in','out') if self.first else ('in','in','out')

    def page_action(self,page):
        """HOST descriptor only, not an alternative training implementation."""
        if type(page) is not int or not 0 <= page < self.total_pages:
            raise ValueError('gradient word page is outside actual physical geometry')
        if self.begin_page <= page < self.end_page: return 'chunk',page-self.begin_page
        return ('zero',None) if self.first else ('previous',page)

    def word_mask(self,page,word):
        self.page_action(page)
        if type(word) is not int or not 0 <= word < 512:
            raise ValueError('gradient word offset is outside one BF16 physical tile')
        face,within=divmod(word,128)
        row=page//self.column_tiles*32+(face//2)*16+within//8
        column=page%self.column_tiles*32+(face%2)*16+2*(within%8)
        if row>=self.sequence_length-1:return 0
        return (0xffff if column<self.vocabulary_size else 0)|(0xffff0000 if column+1<self.vocabulary_size else 0)

    def program(self,template):
        result=make_serialized_page_copy_bitwise(template,total_pages=self.total_pages,
            column_tiles=self.pages_per_core,source_page_offset=0,tile_bytes=2048)
        count=len(self.arg_roles);out_index=count-1
        previous=('const uint32_t previous_address=get_common_arg_val<uint32_t>(1);\n'
            '    const auto previous=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),0>(),previous_address,2048);'
            if not self.first else '')
        untouched=('if(previous_address==output_address)continue;\n'
            '            noc.async_read(previous,CoreLocalMem<uint32_t>(address),2048,{.page_id=page},{});\n'
            '            noc.async_read_barrier();' if not self.first else
            'for(uint32_t i=0;i<512u;++i)words[i]=0u;')
        cpp='''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main(){
    constexpr uint32_t kPages=@PAGES@u,kPerCore=@PER_CORE@u,kColumns=@COLUMNS@u;
    constexpr uint32_t kBegin=@BEGIN_PAGE@u,kEnd=@END_PAGE@u;
    constexpr uint32_t kRows=@ROWS@u,kVocabulary=@VOCAB@u;
    const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
    const uint32_t output_address=get_common_arg_val<uint32_t>(@OUT_INDEX@);
    const auto source=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,1>(),0>(),get_common_arg_val<uint32_t>(0),2048);
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<@OUT_INDEX@,1>(),0>(),output_address,2048);
    @PREVIOUS@
    CircularBuffer scratch(get_compile_time_arg_val(0));
    Noc noc(0);
    for(uint32_t local=0;local<kPerCore;++local){
        const uint32_t page=node*kPerCore+local;
        if(page>=kPages)continue;
        const uint32_t address=scratch.get_write_ptr();
        auto* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        if(page>=kBegin && page<kEnd){
            noc.async_read(source,CoreLocalMem<uint32_t>(address),2048,{.page_id=page-kBegin},{});
            noc.async_read_barrier();
        }else{
            @UNTOUCHED@
        }
        const uint32_t row_tile=page/kColumns,column_tile=page%kColumns;
        if((row_tile+1u)*32u>kRows || (column_tile+1u)*32u>kVocabulary){
            for(uint32_t i=0;i<512u;++i){
                const uint32_t face=i/128u,within=i%128u;
                const uint32_t row=row_tile*32u+(face/2u)*16u+within/8u;
                const uint32_t column=column_tile*32u+(face%2u)*16u+2u*(within%8u);
                uint32_t mask=0u;
                if(row<kRows){
                    if(column<kVocabulary)mask|=0x0000ffffu;
                    if(column+1u<kVocabulary)mask|=0xffff0000u;
                }
                words[i]=words[i]&mask;
            }
        }
        noc.async_write(CoreLocalMem<uint32_t>(address),output,2048,{}, {.page_id=page});
        noc.async_write_barrier();
    }
}
'''
        for key,value in dict(PAGES=self.total_pages,PER_CORE=self.pages_per_core,COLUMNS=self.column_tiles,
                BEGIN_PAGE=self.begin_page,END_PAGE=self.end_page,ROWS=self.sequence_length-1,
                VOCAB=self.vocabulary_size,OUT_INDEX=out_index,PREVIOUS=previous,UNTOUCHED=untouched).items():
            cpp=cpp.replace('@'+key+'@',str(value))
        assert '@' not in cpp
        result['num_tensors']=count
        result['kernels'][0].update(tensor_indices=list(range(count)),cpp_source=cpp)
        return result

    def identity(self):
        from .tt_lang_owner_aligned_copy import build_tt_lang_owner_aligned_copy
        return hashlib.sha256(json.dumps(dict(contract='completed_BF16_row_tile_full_state_raw_words_v1',
            geometry=vars(self),implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            page_copy=hashlib.sha256(Path(inspect.getfile(make_serialized_page_copy_bitwise)).read_bytes()).hexdigest(),
            template=hashlib.sha256(Path(inspect.getfile(inspect.unwrap(build_tt_lang_owner_aligned_copy))).read_bytes()).hexdigest()),
            sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=128)
def build_nll_gradient_words(plan):
    if type(plan) is not NLLGradientWordsPlan:
        raise ValueError('gradient words require their explicit physical row plan')
    from tt_torch.tt_lang import tt_lang_operation,_serialize_compiled_operation
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_owner_aligned_copy import build_tt_lang_owner_aligned_copy
    from .tt_lang_program_composition import compiled_ttl_program
    probe=build_tt_lang_owner_aligned_copy(rows=(plan.rows+31)//32*32,
        columns=(plan.vocabulary_size+31)//32*32)._ttl_program

    def install(source,output):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(source,output)
        compiled=compiled_ttl_program(probe)
        template=json.loads(_serialize_compiled_operation(compiled).decode())
        compiled.num_tensors=len(plan.arg_roles)
        compiled.program_sequence=[plan.program(template)]
        compiled.internal_tensors=[]
        return result
    if plan.first:
        def invoke(source,output):return install(source,output)
    else:
        def invoke(source,previous,output):return install(source,output)
    identity=plan.identity()
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.nll_gradient_words.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(invoke)

    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(plan.arg_roles) or not all(isinstance(t,torch.Tensor) for t in args)
                or args[0].device.type!='xla' or any(t.device!=args[0].device or t.dtype!=torch.bfloat16 for t in args)
                or tuple(args[0].shape)!=plan.chunk_shape
                or any(tuple(t.shape)!=plan.state_shape for t in args[1:])
                or any(args[0] is t for t in args[1:])):
            raise ValueError('gradient words require matching BF16/XLA completed chunk and explicit full state')
        return operation(*args)
    checked.plan=plan;checked.safe_default=False
    checked.no_compute_unpack_pack_or_arithmetic=True
    checked.physical_programs=checked.public_custom_calls=1
    return checked
