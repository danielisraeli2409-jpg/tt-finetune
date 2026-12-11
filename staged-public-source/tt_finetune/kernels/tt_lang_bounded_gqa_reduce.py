"""Existing exact BF16 GQA tile math with generic repeated-row scheduling.

No model/S lookup, FP32 head-axis sum, or new arithmetic. Each row executes the
unchanged original one-pack member reduction. Sequence/batch jobs reuse the
same three bounded CBs on each core. External candidate, not production routing.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path
import re

CPP=Path(__file__).resolve().parent/'cpp'
ttl=None
tt_lang_operation=None


def once(text,old,new):
    if text.count(old)!=1:raise ValueError('GQA source ABI changed: '+old)
    return text.replace(old,new,1)


@dataclass(frozen=True)
class BoundedGQAReducePlan:
    batch:int
    query_heads:int
    kv_heads:int
    tokens:int
    dimension:int

    def __post_init__(self):
        if (any(type(n) is not int or n<=0 for n in
                (self.batch,self.query_heads,self.kv_heads,self.tokens,self.dimension))
                or self.tokens%32 or self.dimension%32 or self.query_heads%self.kv_heads):
            raise ValueError('bounded GQA needs actual tiled B/H/S/D and integral groups')
        if self.cb_bytes>1408*1024 or self.batch*self.query_heads*(self.tokens//32)*(self.dimension//32)>=2**32:
            raise ValueError('bounded GQA exceeds actual L1 or tile-address resource admission')

    @property
    def group(self):return self.query_heads//self.kv_heads
    @property
    def input_shape(self):return self.batch*self.query_heads*self.tokens,self.dimension
    @property
    def output_shape(self):return self.batch*self.kv_heads*self.tokens,self.dimension
    @property
    def jobs(self):return self.batch*self.kv_heads*(self.tokens//32)
    @property
    def arg_roles(self):return ('in','out')

    def cbs(self):
        d=self.dimension//32
        return [dict(buffer_index=i,data_format='BFloat16',page_size=2048,
            total_size=count*2048,num_tiles=1,block_count=count)
            for i,count in enumerate((d*self.group,1,d))]

    @property
    def cb_bytes(self):return sum(cb['total_size'] for cb in self.cbs())

    def source(self,role):
        name=dict(reader='reader',compute='compute',writer='writer')[role]
        text=(CPP/f'gqa_reduce_{name}.cpp').read_text()
        values={'@SEQ_TILES@':self.tokens//32,'@DIM_TILES@':self.dimension//32,
            '@KV_HEADS@':self.kv_heads,'@GROUP@':self.group}
        for old,new in values.items():text=text.replace(old,str(new))
        # CB IDs remain identical to the accepted implementation; literalize
        # only its descriptor slots, without changing compute instructions.
        text=re.sub(r'get_compile_time_arg_val\((\d+)\)',lambda m:m[1]+'u',text)
        text=once(text,'constexpr uint32_t jobs = kv_heads * seq_tiles;',
            f'constexpr uint32_t jobs = {self.batch}u * kv_heads * seq_tiles;')
        text=once(text,'    if (node >= jobs) return;',
            '    for (uint32_t job=node;job<jobs;job+=110u) {')
        end=text.rfind('}')
        assert end>0 and not text[end+1:].strip()
        text=text[:end]+'    } // Same one-pack arithmetic for each independent row.\n'+text[end:]
        if role=='reader':
            text=once(text,'const uint32_t kv_head = node / seq_tiles;',
                'const uint32_t kv_head = job / seq_tiles;')
            text=once(text,'const uint32_t row = node - kv_head * seq_tiles;',
                'const uint32_t row = job - kv_head * seq_tiles;')
            text=once(text,'const uint32_t head = kv_head * group + member;',
                f'const uint32_t head = (kv_head/{self.kv_heads}u)*{self.query_heads}u + (kv_head%{self.kv_heads}u)*group + member;')
        if role=='writer':
            text=once(text,'.page_id = node * dim_tiles + tile', '.page_id = job * dim_tiles + tile')
        if re.search(r'@[A-Z_]+@|get_compile_time_arg_val\(',text):
            raise ValueError('unlowered bounded GQA metadata')
        return text

    def program(self):
        return dict(format_version=1,num_tensors=2,num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[10,9]),cb_configs=self.cbs(),kernels=[
                dict(thread_type='noc',cpp_source=self.source('reader'),tensor_indices=[0],
                    kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute',cpp_source=self.source('compute'),tensor_indices=[],
                    kernel_config=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',fp32_dest_acc_en=True,
                        math_approx_mode=True,packer_l1_acc=False,dst_full_sync_en=False,unpack_to_dest_modes=['Default']*32)),
                dict(thread_type='noc',cpp_source=self.source('writer'),tensor_indices=[1],
                    kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        value=dict(contract='existing_one_pack_GQA_member_math_bounded_generic_rows_v1',geometry=vars(self),
            program=self.program(),implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            source_sha256={str(CPP/f'gqa_reduce_{name}.cpp'):hashlib.sha256((CPP/f'gqa_reduce_{name}.cpp').read_bytes()).hexdigest()
                for name in ('reader','compute','writer')})
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=16)
def build_bounded_gqa_reduce(plan):
    if not isinstance(plan,BoundedGQAReducePlan):raise ValueError('typed bounded GQA plan required')
    import torch
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(1,1))
    def probe(source,out):
        incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1))
        outgoing=ttl.make_dataflow_buffer_like(out,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:tx=ttl.copy(source[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with outgoing.reserve() as target:target.store(value)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as value:tx=ttl.copy(value,out[0:1,0:1]);tx.wait()
    identity,program=plan.identity(),plan.program()
    @tt_lang_operation(operation_id='tt_finetune.experimental.bounded_gqa_reduce.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)
    def operation(source,out):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(source,out)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=2;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    @wraps(operation)
    def checked(source,out):
        if (source.device.type!='xla' or out.device!=source.device
                or source.dtype!=torch.bfloat16 or out.dtype!=torch.bfloat16
                or tuple(source.shape)!=plan.input_shape or tuple(out.shape)!=plan.output_shape):
            raise ValueError('bounded GQA changed actual BF16 member/output ABI')
        return operation(source,out)
    checked.programs=[program];checked.source_geometry_identity=identity
    checked.physical_programs=checked.public_custom_calls=1;checked.artifact_format=4
    checked.safe_default=False;checked._ttl_program=probe
    return checked
