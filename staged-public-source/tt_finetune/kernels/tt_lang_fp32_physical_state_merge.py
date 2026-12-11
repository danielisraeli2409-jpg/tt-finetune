"""FP32 raw-word state publication with exact preservation of physical padding.

The existing BF16 publisher and its source bytes remain unchanged. This is the
same bounded NoC page-copy construction with one IEEE32 element per word.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib,json

import torch

from .tt_lang_physical_state_merge import PhysicalStateMergePlan


@dataclass(frozen=True)
class FP32PhysicalStateMergePlan:
    rows:int
    regions:tuple[tuple[int,int,int,int,int],...]

    def __post_init__(self):
        PhysicalStateMergePlan(self.rows,self.regions)

    def mask(self,page,word):
        if type(page)is not int or not 0<=page<self.rows//32 or type(word)is not int or not 0<=word<1024:
            raise ValueError('FP32 merge word outside actual tiled storage')
        for start,pr,pc,lr,lc in self.regions:
            if start<=page<start+pr*pc//1024:
                local=page-start;face,within=divmod(word,256)
                row=local//(pc//32)*32+face//2*16+within//16
                column=local%(pc//32)*32+face%2*16+within%16
                return 0xffffffff if row<lr and column<lc else 0
        return 0

    def kernel_source(self):
        source=PhysicalStateMergePlan(self.rows,()).kernel_source()
        replacements=(('2048','4096',7),('word<512u','word<1024u',1),
            ('face=word/128u,within=word%128u','face=word/256u,within=word%256u',1))
        for before,after,count in replacements:
            if source.count(before)!=count:raise ValueError('Qualified raw page-copy template changed')
            source=source.replace(before,after)
        branches=[]
        for start,pr,pc,lr,lc in self.regions:
            branches.append(f'''if(page>={start}u && page<{start+pr*pc//1024}u){{
                const uint32_t local=page-{start}u;
                const uint32_t row=local/{pc//32}u*32u+face/2u*16u+within/16u;
                const uint32_t column=local%{pc//32}u*32u+face%2u*16u+within%16u;
                if(row<{lr}u && column<{lc}u)mask=0xffffffffu;
            }}''')
        assignment='old_words[word]=(old_words[word]&~mask)|(new_words[word]&mask);'
        if source.count(assignment)!=1:raise ValueError('Qualified raw merge assignment changed')
        return source.replace(assignment,'\n'.join(branches)+'\n'+assignment)

    def program(self,template):
        from .tt_lang_program_composition import make_serialized_page_copy_bitwise
        pages=self.rows//32
        result=make_serialized_page_copy_bitwise(template,total_pages=pages,
            column_tiles=(pages+109)//110,source_page_offset=0,tile_bytes=4096)
        result['num_tensors']=3
        result['kernels'][0].update(tensor_indices=[0,1,2],cpp_source=self.kernel_source())
        result['cb_configs'][0].update(page_size=4096,total_size=8192,block_count=2,num_tiles=1)
        return result

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='PHYSICAL_FP32_LOGICAL_MERGE_RAW_WORDS_V1',
            rows=self.rows,regions=self.regions,kernel_source=self.kernel_source()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_fp32_physical_state_merge(plan):
    if type(plan)is not FP32PhysicalStateMergePlan:raise ValueError('FP32 publication needs its actual physical plan')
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
    operation=tt_lang_operation(operation_id='tt_finetune.physical_fp32_state_merge.'+identity,
        arg_roles=('in','in','out'),version_tag=identity)(invoke)
    @wraps(operation)
    def checked(*args):
        if (len(args)!=3 or any(not isinstance(value,torch.Tensor)or value.dtype!=torch.float32
                or value.device.type!='xla'or value.device!=args[0].device
                or tuple(value.shape)!=(plan.rows,32)for value in args)
                or args[2]is args[0]or args[2]is args[1]):
            raise ValueError('FP32 publication requires independent exact tiled state owners')
        return operation(*args)
    checked.safe_default=False;checked.no_floating_point_arithmetic=True;checked.plan=plan
    return checked
