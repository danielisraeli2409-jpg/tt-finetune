"""Tile-aligned row windows and ordered state publication, raw BF16 words.

No floating-point compute/unpack/pack, reshape map, implicit donation or
in-place assumption. The full physical B/S state includes every row.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import torch
from tt_finetune.kernels.tt_lang_typed_head_words import TypedHeadWordsPlan

ttl = tt_lang_operation = None


@dataclass(frozen=True)
class MatrixRowWordsPlan:
    batch_size: int
    sequence_length: int
    columns: int
    begin: int
    rows: int
    direction: str

    def __post_init__(self):
        if (any(type(n) is not int for n in (self.batch_size, self.sequence_length,
                self.columns, self.begin, self.rows))
                or self.batch_size <= 0 or self.sequence_length <= 0 or self.sequence_length % 32
                or self.columns <= 0 or self.columns % 32 or self.columns >= 2**31
                or self.batch_size*self.sequence_length >= 2**31
                or self.begin < 0 or self.begin % 32 or self.rows <= 0 or self.rows % 32
                or self.begin+self.rows > self.batch_size*self.sequence_length
                or self.direction not in ('gather', 'publish')
                or self.total_pages >= 2**32 or self.pages_per_core*110 >= 2**32):
            raise ValueError('row words require actual positive tiled B/S/columns and aligned bounded rows')

    @property
    def state_shape(self): return self.batch_size, self.sequence_length, self.columns
    @property
    def chunk_shape(self): return self.rows, self.columns
    @property
    def source_shape(self): return self.state_shape if self.direction == 'gather' else self.chunk_shape
    @property
    def output_shape(self): return self.chunk_shape if self.direction == 'gather' else self.state_shape
    @property
    def column_tiles(self): return self.columns//32
    @property
    def first_page(self): return self.begin//32*self.column_tiles
    @property
    def end_page(self): return (self.begin+self.rows)//32*self.column_tiles
    @property
    def total_pages(self):
        return (self.rows if self.direction == 'gather' else self.batch_size*self.sequence_length)//32*self.column_tiles
    @property
    def pages_per_core(self): return (self.total_pages+109)//110
    @property
    def first(self): return self.direction == 'gather' or self.begin == 0
    @property
    def arg_roles(self): return ('in', 'out') if self.first else ('in', 'in', 'out')

    def page_source(self, page):
        if type(page) is not int or not 0 <= page < self.total_pages:
            raise ValueError('row words page outside physical output')
        if self.direction == 'gather': return 'source', self.first_page+page
        if self.first_page <= page < self.end_page: return 'source', page-self.first_page
        return ('zero', None) if self.first else ('previous', page)

    def program(self):
        result = TypedHeadWordsPlan(1, 1, 32, 32, True).program()
        out = len(self.arg_roles)-1
        previous = '' if self.first else (
            'const uint32_t previous_address=get_common_arg_val<uint32_t>(1);\n'
            '    const auto previous=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),0>(),previous_address,2048);')
        if self.direction == 'gather':
            transfer = '''noc.async_read(source,CoreLocalMem<uint32_t>(address),2048,{.page_id=page+@FIRST@u},{});
        noc.async_read_barrier();'''
        else:
            untouched = ('for(uint32_t i=0;i<512u;++i)words[i]=0u;' if self.first else
                '''if(previous_address==output_address)continue;
            noc.async_read(previous,CoreLocalMem<uint32_t>(address),2048,{.page_id=page},{});
            noc.async_read_barrier();''')
            transfer = '''if(page>=@FIRST@u && page<@END@u){
            noc.async_read(source,CoreLocalMem<uint32_t>(address),2048,{.page_id=page-@FIRST@u},{});
            noc.async_read_barrier();
        }else{
            @UNTOUCHED@
        }'''.replace('@UNTOUCHED@', untouched)
        cpp = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main(){
    constexpr uint32_t kPages=@PAGES@u,kPerCore=@PER_CORE@u;
    const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
    const uint32_t output_address=get_common_arg_val<uint32_t>(@OUT@);
    const auto source=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),get_common_arg_val<uint32_t>(0),2048);
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<@OUT@,3>(),0>(),output_address,2048);
    @PREVIOUS@
    CircularBuffer scratch(0);
    Noc noc(0);
    const uint32_t address=scratch.get_write_ptr();
    auto* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    for(uint32_t local=0;local<kPerCore;++local){
        const uint32_t page=node*kPerCore+local;
        if(page>=kPages)continue;
        @TRANSFER@
        noc.async_write(CoreLocalMem<uint32_t>(address),output,2048,{}, {.page_id=page});
        noc.async_write_barrier();
    }
}
'''
        cpp = cpp.replace('@TRANSFER@', transfer)
        for key, value in dict(PAGES=self.total_pages, PER_CORE=self.pages_per_core, OUT=out,
                               PREVIOUS=previous, FIRST=self.first_page, END=self.end_page).items():
            cpp = cpp.replace('@'+key+'@', str(value))
        assert '@' not in cpp
        result.update(num_tensors=len(self.arg_roles), kernels=[dict(result['kernels'][0],
            cpp_source=cpp, tensor_indices=list(range(len(self.arg_roles))))])
        return result

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='aligned_full_rows_raw_BF16_words_v1',
            geometry=vars(self), program=self.program(),
            template=TypedHeadWordsPlan(1, 1, 32, 32, True).identity(),
            implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=128)
def build_matrix_row_words(plan):
    if type(plan) is not MatrixRowWordsPlan:
        raise ValueError('row transport needs its exact physical plan')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if plan.direction == 'gather':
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
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.matrix_row_words.'+identity,
        version_tag=identity,arg_roles=plan.arg_roles)(invoke)

    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(plan.arg_roles) or not all(isinstance(t,torch.Tensor) for t in args)
                or args[0].device.type!='xla' or any(t.device!=args[0].device or t.dtype!=torch.bfloat16 for t in args)
                or tuple(args[0].shape)!=plan.source_shape
                or any(tuple(t.shape)!=plan.output_shape for t in args[1:])
                or any(args[0] is t for t in args[1:])):
            raise ValueError('row words changed their actual BF16/XLA source/previous/output shapes')
        return operation(*args)
    checked.plan=plan
    checked.safe_default=False
    checked.no_compute_unpack_pack_or_floating_point_arithmetic=True
    checked.physical_programs=checked.public_custom_calls=1
    return checked
