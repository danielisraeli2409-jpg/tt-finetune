"""Bounded batched tiles with an explicit unsliced reduction context.

Scratch M/N geometry must not silently select another Original-TT K grouping.
Keep actual batch/head tensors and logical shapes: this is not per-head GEMM,
full-score padding, a new precision setting or a model-name choice. The default
batched factory is unchanged. Component/model exactness remains a separate gate.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
import math
from pathlib import Path

import torch

from .interleaved_matmul_contract import interleaved_matmul_k_phase
from .tt_lang_compiled_batched_matmul import batched_matmul_shape,batched_matmul_descriptor
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class ContextBatchedMatmulPlan:
    lhs_shape:tuple
    rhs_shape:tuple
    dtype:torch.dtype
    reference_rows:int
    reference_columns:int
    transpose_a:bool=False
    transpose_b:bool=False

    def __post_init__(self):
        shape=self.output_shape
        if (self.dtype not in (torch.bfloat16,torch.float32)
                or any(type(v) is not int or v<=0 for v in (self.reference_rows,self.reference_columns))
                or self.reference_rows<shape[-2] or self.reference_columns<shape[-1]):
            raise ValueError('batched reduction context must preserve actual dtypes and unsliced rows/columns')
        if self.estimated_l1_bytes>1536*1024-128*1024:
            raise ValueError('context batched K phase exceeds compute L1 budget')

    @property
    def partial(self):return any(v%32 for v in (*self.lhs_shape[-2:],*self.rhs_shape[-2:]))
    @property
    def output_shape(self):
        return batched_matmul_shape(self.lhs_shape,self.rhs_shape,transpose_a=self.transpose_a,
            transpose_b=self.transpose_b,allow_batch=True,allow_partial_tiles=self.partial)
    @property
    def k_phase(self):
        pad=lambda v:(v+31)//32*32
        reduction=self.lhs_shape[-2] if self.transpose_a else self.lhs_shape[-1]
        # Physical tile planning only; Python does NOT pad an actual operand or
        # change the logical reduction. TTNN owns partial logical tile storage.
        return interleaved_matmul_k_phase(rows=pad(self.reference_rows),reduction=pad(reduction),
            columns=pad(self.reference_columns),grid_columns=BLACKHOLE_P150A_GRID[0])
    @property
    def estimated_l1_bytes(self):
        return 4*self.k_phase*1024*(4 if self.dtype==torch.float32 else 2)+1024*4

    def descriptor(self):
        value=batched_matmul_descriptor(transpose_a=self.transpose_a,transpose_b=self.transpose_b)
        x,y=BLACKHOLE_P150A_GRID;m,n=self.output_shape[-2:]
        value['program_config']=dict(family='2d',grid=[x,y],in0_block_w=self.k_phase,
            out_subblock_h=1,out_subblock_w=1,out_block_h=1,out_block_w=1,
            per_core_m=math.ceil(math.ceil(m/32)/y),per_core_n=math.ceil(math.ceil(n/32)/x),
            fuse_batch=False,transpose_mcast=False)
        return value

    def identity(self):
        value=dict(lhs_shape=self.lhs_shape,rhs_shape=self.rhs_shape,dtype=str(self.dtype),
            reference_rows=self.reference_rows,reference_columns=self.reference_columns,
            descriptor=self.descriptor(),version=1,sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (Path(__file__),Path(__file__).with_name('interleaved_matmul_contract.py'),
                    Path(__file__).with_name('tt_lang_compiled_batched_matmul.py'))})
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=128)
def build_context_batched_matmul(plan):
    if not isinstance(plan,ContextBatchedMatmulPlan):
        raise ValueError('context batched matmul requires its typed actual reduction plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(1,1))
    def probe(lhs,rhs,output):
        source=ttl.make_dataflow_buffer_like(lhs,shape=(1,1))
        target=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with source.reserve() as value:
                tx=ttl.copy(lhs[0,0,0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as value:
                with target.reserve() as result:result.store(value)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx=ttl.copy(value,output[0,0,0:1,0:1]);tx.wait()

    identity=plan.identity();descriptor=plan.descriptor()
    @tt_lang_operation(operation_id='tt_finetune.context_batched_matmul.'+identity,
        arg_roles=('in','in','out'),version_tag='context-batched-v1-'+identity)
    def operation(lhs,rhs,output):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(lhs,rhs,output)
        compiled=compiled_ttl_program(probe)
        compiled.program_sequence=[descriptor];compiled.internal_tensors=[]
        return result
    operation.programs=[descriptor];operation.output_shape=plan.output_shape
    operation.artifact_format=4;operation.public_custom_calls=operation.physical_programs=1
    operation.native_descriptor=descriptor;operation.source_geometry_identity=identity
    operation.safe_default=False;operation._ttl_program=probe;operation.reference_plan=plan
    @wraps(operation)
    def checked(lhs,rhs,output):
        if (any(tuple(v.shape)!=s or v.dtype!=plan.dtype for v,s in
                zip((lhs,rhs,output),(plan.lhs_shape,plan.rhs_shape,plan.output_shape),strict=True))
                or any(v.device!=lhs.device for v in (rhs,output))):
            raise ValueError('context batched matmul changed its actual shape/dtype/device ABI')
        return operation(lhs,rhs,output)
    return checked
