"""Lossless device KV-head repeat: raw NoC pages, no floating-point copy.

Ordinary compiled FP32 repeat can introduce a BF16 round-trip. That behavior
belongs to some qualified Original profiles, but not canonical compact-K eager
attention. This explicit transport preserves every source word and head order.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path

import torch
from .tt_lang_typed_head_words import TypedHeadWordsPlan

ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class KVRepeatWordsPlan:
    batch:int
    query_heads:int
    kv_heads:int
    tokens:int
    dimension:int
    dtype_name:str

    def __post_init__(self):
        if (any(type(x) is not int or x<=0 for x in (self.batch,self.query_heads,self.kv_heads,self.tokens,self.dimension))
                or self.tokens%32 or self.dimension%32 or self.query_heads%self.kv_heads
                or self.dtype_name not in ('bfloat16','float32') or self.jobs>=2**32):
            raise ValueError('raw KV repeat requires actual tiled integral head geometry and explicit word dtype')

    @property
    def dtype(self):return getattr(torch,self.dtype_name)
    @property
    def source_shape(self):return self.batch,self.kv_heads,self.tokens,self.dimension
    @property
    def output_shape(self):return self.batch,self.query_heads,self.tokens,self.dimension
    @property
    def jobs(self):return self.batch*self.query_heads*(self.tokens//32)*(self.dimension//32)
    @property
    def transport(self):return TypedHeadWordsPlan(self.batch,self.query_heads,self.tokens,self.dimension,False,self.dtype_name)

    def source_page(self,job):
        if type(job) is not int or not 0<=job<self.jobs:raise ValueError('KV repeat page outside actual output')
        dt,st=self.dimension//32,self.tokens//32
        head,row=divmod(job//dt,st);batch,head=divmod(head,self.query_heads)
        return ((batch*self.kv_heads+head//(self.query_heads//self.kv_heads))*st+row)*dt+job%dt

    def program(self):
        program=self.transport.program();reader=program['kernels'][0]
        marker='        words.reserve_back(1);'
        body=reader['cpp_source']
        if body.count(marker)!=1 or body.count('{.page_id=job}')!=1:
            raise ValueError('raw head-word transport dependency boundary changed')
        dt,st=self.dimension//32,self.tokens//32
        mapping=f'''        const uint32_t column=job%{dt}u;
        const uint32_t sequence_tile=(job/{dt}u)%{st}u;
        const uint32_t query_head=(job/({dt}u*{st}u))%{self.query_heads}u;
        const uint32_t batch=job/({dt}u*{st}u*{self.query_heads}u);
        const uint32_t source_page=((batch*{self.kv_heads}u+query_head/{self.query_heads//self.kv_heads}u)*{st}u+sequence_tile)*{dt}u+column;
'''
        body=body.replace(marker,mapping+marker,1).replace('{.page_id=job}','{.page_id=source_page}',1)
        reader['cpp_source']=body
        return program

    def identity(self):
        value=dict(contract='raw_NoC_KV_repeat_words_v1',geometry=vars(self),program=self.program(),
            original_word_transport_identity=self.transport.identity(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_kv_repeat_words(plan):
    if type(plan) is not KVRepeatWordsPlan:raise ValueError('raw KV repeat needs its explicit physical plan')
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(11,10))
    def probe(source,output):
        incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1));outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as item:transaction=ttl.copy(source[0,0,0:1,0:1],item);transaction.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as item:
                with outgoing.reserve() as target:target.store(item)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as item:transaction=ttl.copy(item,output[0,0,0:1,0:1]);transaction.wait()
    identity=plan.identity();program=plan.program()
    @tt_lang_operation(operation_id='tt_finetune.experimental.kv_repeat_words.'+identity,arg_roles=('in','out'),version_tag=identity)
    def operation(source,output):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(source,output)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=2;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.physical_programs=operation.public_custom_calls=1;operation.artifact_format=4;operation.safe_default=False
    @wraps(operation)
    def checked(source,output):
        if (source.device.type!='xla' or output.device!=source.device or source.dtype!=plan.dtype or output.dtype!=plan.dtype
                or tuple(source.shape)!=plan.source_shape or tuple(output.shape)!=plan.output_shape):
            raise ValueError('raw KV repeat changed actual compact/expanded word ABI')
        return operation(source,output)
    return checked
