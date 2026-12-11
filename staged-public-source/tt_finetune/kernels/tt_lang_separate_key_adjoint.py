"""Distinct actual score-K versus dQ-K roles; no arithmetic rewrite.

The existing FP32-repeat producer can round score K through BF16. The qualified
module adjoint consumes the original unexpanded FP32 K. Preserve BOTH roles:
only the dQ retained-key NoC read changes, with original compact KV geometry.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import copy
import hashlib
import json
from pathlib import Path

ttl=None
tt_lang_operation=None


def once(text,old,new):
    if text.count(old)!=1:raise ValueError('separate-key reader ABI changed: '+old)
    return text.replace(old,new,1)


@dataclass(frozen=True)
class SeparateKeyDQPlan:
    source: object
    kv_heads: int

    def __post_init__(self):
        g=self.source.geometry
        if (self.source.phase!='dq' or type(self.kv_heads) is not int or self.kv_heads<=0
                or g.heads%self.kv_heads or self.kv_heads>g.heads):
            raise ValueError('separate original-key role needs an actual grouped dq plan')

    @property
    def arg_roles(self):return ('in',)*8+('out',)

    @property
    def original_key_shape(self):
        g=self.source.geometry
        return g.batch_size*self.kv_heads*g.tokens,g.dimension

    def program(self):
        result=copy.deepcopy(self.source.program())
        reader,compute,writer=result['kernels']
        original_compute=copy.deepcopy(compute)
        text=reader['cpp_source']
        marker='    const auto value=TensorAccessor'
        declaration='    const auto original_key=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<7,32>(),7>(),get_common_arg_val<uint32_t>(7),4096);\n'
        text=once(text,marker,declaration+marker)
        old='noc.async_read(key,CoreLocalMem<uint32_t>(retained_key.get_write_ptr()+d*4096),4096,{.page_id=krow*dt+d},{});'
        group=self.source.geometry.heads//self.kv_heads
        new='noc.async_read(original_key,CoreLocalMem<uint32_t>(retained_key.get_write_ptr()+d*4096),4096,{.page_id=((group/'+str(group)+'u)*st+ki)*dt+d},{});'
        reader['cpp_source']=once(text,old,new)
        assert reader['tensor_indices']==list(range(7)) and writer['tensor_indices']==[7]
        reader['tensor_indices'].append(7)
        writer['cpp_source']=once(writer['cpp_source'],
            'get_tensor_accessor_args_cta_offset<7,32>()','get_tensor_accessor_args_cta_offset<8,32>()')
        writer['tensor_indices']=[8]
        result['num_tensors']=9
        assert compute==original_compute
        return result

    def identity(self):
        value=dict(contract='actual_separate_score_K_original_FP32_dQ_K_NoC_role_v1',
            parent=self.source.identity(),kv_heads=self.kv_heads,program=self.program(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=16)
def build_separate_key_dq(plan):
    if not isinstance(plan,SeparateKeyDQPlan):raise ValueError('typed separate original-key role required')
    import torch
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    identity,program=plan.identity(),plan.program()
    first,last=program['core_range']['start'],program['core_range']['end']
    grid=(last[0]-first[0]+1,last[1]-first[1]+1)
    @ttl.operation(grid=grid)
    def probe(q,k,v,dy,mx,iv,c,original_key,out):
        incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
        outgoing=ttl.make_dataflow_buffer_like(out,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:tx=ttl.copy(q[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with outgoing.reserve() as target:target.store(value)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as value:tx=ttl.copy(value,out[0:1,0:1]);tx.wait()
    @tt_lang_operation(operation_id='tt_finetune.experimental.finite_separate_key_dq.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)
    def operation(q,k,v,dy,mx,iv,c,original_key,out):
        _clear_ttl_compile_wrapper_cache(probe)
        value=probe(q,k,v,dy,mx,iv,c,original_key,out)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=9;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return value
    source=plan.source
    shapes=[source.vector_shape]*4+[source.statistics_shape]*3+[plan.original_key_shape,source.vector_shape]
    @wraps(operation)
    def checked(*args):
        if (len(args)!=9 or args[0].device.type!='xla' or any(value.device!=args[0].device
                or value.dtype!=torch.float32 or tuple(value.shape)!=shape
                for value,shape in zip(args,shapes,strict=True))):
            raise ValueError('separate-key adjoint changed its actual FP32 grouped ABI')
        return operation(*args)
    checked.programs=[program];checked.source_geometry_identity=identity
    checked.public_custom_calls=checked.physical_programs=1;checked.artifact_format=4
    checked.safe_default=False;checked._ttl_program=probe
    return checked
