"""Bitwise physical-state publication: logical updates plus original padding.

Reuses the existing raw page-copy construction. Integer NoC-side selection
preserves untouched signed zeros without changing any floating-point update.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib,json
from pathlib import Path

import torch


@dataclass(frozen=True)
class PhysicalStateMergePlan:
    rows: int
    # start page, physical rows/columns, logical rows/columns. Sorted,
    # disjoint physical regions; absence means preserve original raw words.
    regions: tuple[tuple[int,int,int,int,int],...]

    def __post_init__(self):
        if type(self.rows)is not int or self.rows<=0 or self.rows%32 or self.rows//32>=2**32:
            raise ValueError('physical state merge requires a tiled one-column arena')
        end=0
        for start,pr,pc,lr,lc in self.regions:
            if (any(type(v)is not int for v in(start,pr,pc,lr,lc))or start<end
                    or min(pr,pc,lr,lc)<=0 or pr%32 or pc%32 or lr>pr or lc>pc):
                raise ValueError('physical merge regions must be disjoint represented logical matrices')
            end=start+pr*pc//1024
            if end>self.rows//32:raise ValueError('physical merge region exceeds its owning arena')

    def mask(self,page,word):
        if type(page)is not int or not 0<=page<self.rows//32 or type(word)is not int or not 0<=word<512:
            raise ValueError('physical merge word outside actual tiled storage')
        for start,pr,pc,lr,lc in self.regions:
            if start<=page<start+pr*pc//1024:
                local=page-start;face,within=divmod(word,128)
                row=local//(pc//32)*32+face//2*16+within//8
                column=local%(pc//32)*32+face%2*16+2*(within%8)
                return (0xffff if row<lr and column<lc else 0)|(0xffff0000 if row<lr and column+1<lc else 0)
        return 0

    def program(self,template):
        from .tt_lang_program_composition import make_serialized_page_copy_bitwise
        pages=self.rows//32;per_core=(pages+109)//110
        result=make_serialized_page_copy_bitwise(template,total_pages=pages,
            column_tiles=per_core,source_page_offset=0,tile_bytes=2048)
        result['num_tensors']=3
        result['kernels'][0].update(tensor_indices=[0,1,2],cpp_source=self.kernel_source())
        # Two raw pages in the existing private CB; retain its one-entry
        # compile-time CB table and TensorAccessor offset contract.
        result['cb_configs'][0].update(page_size=2048,total_size=4096,block_count=2,num_tiles=1)
        return result

    def kernel_source(self):
        """Exact NoC source, also used to prove compiled state-input ownership."""
        pages=self.rows//32;per_core=(pages+109)//110
        # Select once per page. Put region constants in the instructions.
        # Blackhole's NCRISC local data region cannot hold a large table.
        helpers = page_region = ''
        # The FP32 publisher also uses the empty plan as a raw copy template.
        word_mask = 'const uint32_t face=word/128u,within=word%128u;uint32_t mask=0u;\n            '
        if self.regions:
            def select_region(regions):
                if len(regions) == 1:
                    (start, pr, pc, lr, lc), = regions
                    return f'return region_mask(page,{start}u,{start+pr*pc//1024}u,{pc//32}u,{lr}u,{lc}u);'
                middle = len(regions) // 2
                return (f'if (page < {regions[middle][0]}u) {{\n{select_region(regions[:middle])}\n}}'
                        f' else {{\n{select_region(regions[middle:])}\n}}')

            helpers = '''
struct StateRegion {
    uint32_t row_base, column_base, logical_rows, logical_columns;
};

__attribute__((noinline, noclone))
static StateRegion region_mask(uint32_t page, uint32_t start, uint32_t end,
                               uint32_t tile_columns, uint32_t logical_rows, uint32_t logical_columns) {
    if (page < start || page >= end) return {0u, 0u, 0u, 0u};
    const uint32_t offset = page - start;
    return {offset / tile_columns * 32u, offset % tile_columns * 32u, logical_rows, logical_columns};
}

static StateRegion region_for_page(uint32_t page) {
@REGION_SELECTION@
}

static inline uint32_t updated_word_mask(const StateRegion& region, uint32_t word) {
    const uint32_t face = word / 128u, within = word % 128u;
    const uint32_t row = region.row_base + face / 2u * 16u + within / 8u;
    const uint32_t column = region.column_base + face % 2u * 16u + 2u * (within % 8u);
    if (row >= region.logical_rows || column >= region.logical_columns) return 0u;
    return column + 1u < region.logical_columns ? 0xffffffffu : 0x0000ffffu;
}
'''.replace('@REGION_SELECTION@', select_region(self.regions))
            page_region = '        const StateRegion region = region_for_page(page);\n'
            word_mask = 'const uint32_t mask = updated_word_mask(region, word);'
        cpp='''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
@HELPERS@void kernel_main(){
    const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
    const auto original=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,1>(),0>(),get_common_arg_val<uint32_t>(0),2048);
    const auto changed=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),0>(),get_common_arg_val<uint32_t>(1),2048);
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,1>(),0>(),get_common_arg_val<uint32_t>(2),2048);
    CircularBuffer scratch(get_compile_time_arg_val(0));Noc noc(0);
    for(uint32_t local=0;local<@PERCORE@u;++local){
        const uint32_t page=node*@PERCORE@u+local;if(page>=@PAGES@u)continue;
        const uint32_t a=scratch.get_write_ptr(),b=a+2048u;
        noc.async_read(original,CoreLocalMem<uint32_t>(a),2048,{.page_id=page},{});
        noc.async_read(changed,CoreLocalMem<uint32_t>(b),2048,{.page_id=page},{});noc.async_read_barrier();
        auto* old_words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
        const auto* new_words=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(b);
@PAGE_REGION@        for(uint32_t word=0;word<512u;++word){
            @WORD_MASK@
            old_words[word]=(old_words[word]&~mask)|(new_words[word]&mask);
        }
        noc.async_write(CoreLocalMem<uint32_t>(a),output,2048,{}, {.page_id=page});noc.async_write_barrier();
    }
}
'''.replace('@PERCORE@',str(per_core)).replace('@PAGES@',str(pages)).replace(
            '@HELPERS@',helpers).replace('@PAGE_REGION@',page_region).replace('@WORD_MASK@',word_mask)
        return cpp

    def identity(self):
        from . import tt_lang_program_composition as composition
        return hashlib.sha256(json.dumps(dict(contract='PHYSICAL_BF16_LOGICAL_MERGE_RAW_WORDS_V1',
            plan=vars(self),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            page_copy=hashlib.sha256(Path(composition.__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_physical_state_merge(plan):
    if type(plan)is not PhysicalStateMergePlan:raise ValueError('physical merge requires an explicit ownership plan')
    from tt_torch.tt_lang import tt_lang_operation,_serialize_compiled_operation
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_owner_aligned_copy import build_tt_lang_owner_aligned_copy
    from .tt_lang_program_composition import compiled_ttl_program
    probe=build_tt_lang_owner_aligned_copy(rows=plan.rows,columns=32)._ttl_program
    def invoke(original,changed,output):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(original,output);compiled=compiled_ttl_program(probe)
        template=json.loads(_serialize_compiled_operation(compiled).decode())
        compiled.num_tensors=3;compiled.program_sequence=[plan.program(template)];compiled.internal_tensors=[]
        return result
    identity=plan.identity()
    operation=tt_lang_operation(operation_id='tt_finetune.physical_state_merge.'+identity,
        arg_roles=('in','in','out'),version_tag=identity)(invoke)
    @wraps(operation)
    def checked(*args):
        if (len(args)!=3 or any(not isinstance(t,torch.Tensor)or t.dtype!=torch.bfloat16
                or t.device.type!='xla'or t.device!=args[0].device or tuple(t.shape)!=(plan.rows,32)for t in args)
                or args[2]is args[0]or args[2]is args[1]):
            raise ValueError('physical merge requires independent BF16 tiled owners')
        return operation(*args)
    checked.safe_default=False;checked.no_floating_point_arithmetic=True;checked.plan=plan
    return checked
