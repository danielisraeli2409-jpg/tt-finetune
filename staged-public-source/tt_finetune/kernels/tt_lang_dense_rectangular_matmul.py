"""Experimental rectangular TTNN owner for bounded attention components.

Unlike the historical one-output-tile qualification primitive this factory
owns tiled rectangular geometry. The caller supplies ORIGINAL unsliced
reference rows/columns: scratch blocking is not permission to change the
compiler's K-grouping contract. No host evolving arithmetic, fallback, model
identity, automatic non-tile padding or precision substitution is involved.
Component qualification remains separate from public native admission.
"""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
import math
from pathlib import Path

import torch

from .interleaved_matmul_contract import interleaved_matmul_k_phase
from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_program_composition import compiled_ttl_program

ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class DenseRectangularMatmulPlan:
    rows: int
    reduction: int
    columns: int
    reference_rows: int
    reference_columns: int
    transpose_a: bool = False
    transpose_b: bool = False
    operand_dtype: torch.dtype = torch.bfloat16
    output_dtype: torch.dtype = torch.bfloat16

    def __post_init__(self):
        if any(isinstance(x,bool) or not isinstance(x,int) or x <= 0 or x%32
               for x in (self.rows,self.reduction,self.columns,self.reference_rows,self.reference_columns)):
            raise ValueError('rectangular matmul requires positive tiled integer geometry')
        if (not isinstance(self.transpose_a,bool) or not isinstance(self.transpose_b,bool)
                or self.operand_dtype not in (torch.bfloat16,torch.float32)
                or self.output_dtype not in (torch.bfloat16,torch.float32)
                or self.rows > self.reference_rows or self.columns > self.reference_columns):
            raise ValueError('rectangular matmul requires represented dtypes/transposes/reference geometry')
        if self.output_dtype==torch.bfloat16 and self.operand_dtype==torch.float32:
            raise ValueError('rectangular matmul does not own implicit FP32-to-BF16 output rounding')
        # Two operand double buffers plus one FP32 result tile; bounded
        # independent of S*S, and kept below the shared compute L1 reserve.
        if self.estimated_l1_bytes > 1536*1024-128*1024:
            raise ValueError('rectangular matmul K phase exceeds its compute L1 budget')

    @property
    def k_phase(self):
        return interleaved_matmul_k_phase(rows=self.reference_rows,reduction=self.reduction,
                                          columns=self.reference_columns)

    @property
    def estimated_l1_bytes(self):
        size=4 if self.operand_dtype==torch.float32 else 2
        return 4*self.k_phase*1024*size+1024*4

    @property
    def input_shapes(self):
        a=(self.reduction,self.rows) if self.transpose_a else (self.rows,self.reduction)
        b=(self.columns,self.reduction) if self.transpose_b else (self.reduction,self.columns)
        return a,b

    def descriptor(self):
        return dict(operation='ttnn.matmul',operand_indices=[0,1,2],
            transpose_a=self.transpose_a,transpose_b=self.transpose_b,
            program_config=dict(family='2d',grid=[11,10],in0_block_w=self.k_phase,
                out_subblock_h=1,out_subblock_w=1,out_block_h=1,out_block_w=1,
                per_core_m=math.ceil((self.rows//32)/10),
                per_core_n=math.ceil((self.columns//32)/11),fuse_batch=False,transpose_mcast=False),
            compute_config=dict(math_fidelity='HiFi4',math_approx_mode=True,
                fp32_dest_acc_en=True,packer_l1_acc=False,dst_full_sync_en=False))

    def identity(self):
        # Descriptor, logical reduction context, precision and implementation
        # all participate. No stale same-shape custom-call cache reuse.
        spec=dict(rows=self.rows,reduction=self.reduction,columns=self.columns,
            reference_rows=self.reference_rows,reference_columns=self.reference_columns,
            operand_dtype=str(self.operand_dtype),output_dtype=str(self.output_dtype),
            descriptor=self.descriptor(),version=1,
            sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (Path(__file__),Path(__file__).with_name('interleaved_matmul_contract.py'))})
        return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=128)
def build_dense_rectangular_matmul(plan):
    if not isinstance(plan,DenseRectangularMatmulPlan):
        raise ValueError('rectangular matmul requires its validated geometry plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        try:
            import ttl as ttl_module
            from tt_torch.tt_lang import tt_lang_operation as decorator
        except ImportError as error:
            raise RuntimeError('rectangular native matmul requires TT-XLA') from error
        ttl,tt_lang_operation=ttl_module,decorator

    # Select the typed scaffold on HOST, as in the existing typed word
    # transport. TTL cannot capture a torch.dtype and validates both branches
    # of an in-kernel condition before folding. Neither placeholder executes
    # once replaced by the same original matmul descriptor below.
    if plan.output_dtype == torch.float32:
        @ttl.operation(grid='full')
        def _probe(lhs,rhs,output):
            source=ttl.make_dataflow_buffer_like(lhs,shape=(1,1),block_count=1)
            target=ttl.make_dataflow_buffer_like(output,shape=(1,1),block_count=1)

            @ttl.datamovement()
            def read():
                with source.reserve() as tile:
                    transaction=ttl.copy(lhs[0:1,0:1],tile)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with source.wait() as tile:
                    with target.reserve() as result:
                        result.store(ttl.math.typecast(tile, torch.float32))

            @ttl.datamovement()
            def write():
                with target.wait() as tile:
                    transaction=ttl.copy(tile,output[0:1,0:1])
                    transaction.wait()
    else:
        @ttl.operation(grid='full')
        def _probe(lhs,rhs,output):
            source=ttl.make_dataflow_buffer_like(lhs,shape=(1,1),block_count=1)
            target=ttl.make_dataflow_buffer_like(output,shape=(1,1),block_count=1)

            @ttl.datamovement()
            def read():
                with source.reserve() as tile:
                    transaction=ttl.copy(lhs[0:1,0:1],tile)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with source.wait() as tile:
                    with target.reserve() as result:
                        result.store(tile)

            @ttl.datamovement()
            def write():
                with target.wait() as tile:
                    transaction=ttl.copy(tile,output[0:1,0:1])
                    transaction.wait()

    descriptor=plan.descriptor()
    identity=plan.identity()

    @tt_lang_operation(operation_id=f'tt_finetune.dense_rectangular_matmul.{identity}',
        arg_roles=('in','in','out'),version_tag=f'dense-rectangular-matmul-v1-{identity}')
    def operation(lhs,rhs,output):
        _clear_ttl_compile_wrapper_cache(_probe)
        result=_probe(lhs,rhs,output)
        compiled=compiled_ttl_program(_probe)
        compiled.program_sequence=[descriptor]
        compiled.internal_tensors=[]
        return result

    operation.artifact_format=4
    operation.physical_programs=operation.public_custom_calls=1
    operation.native_descriptor=descriptor
    operation.plan=plan
    operation.source_geometry_identity=identity
    operation.safe_default=False
    operation.experimental_backend='dense_rectangular_native_matmul_v1'
    operation._ttl_program=_probe
    # Resolver calls the decorated body with TTL tile placeholders, not Torch
    # tensors. Validate the public tensor ABI OUTSIDE that compiler body.
    @wraps(operation)
    def checked(lhs,rhs,output):
        a,b=plan.input_shapes
        if (tuple(lhs.shape)!=a or tuple(rhs.shape)!=b or tuple(output.shape)!=(plan.rows,plan.columns)
                or lhs.dtype!=plan.operand_dtype or rhs.dtype!=plan.operand_dtype
                or output.dtype!=plan.output_dtype or lhs.device!=rhs.device or lhs.device!=output.device):
            raise ValueError('rectangular matmul inputs differ from the typed descriptor ABI')
        return operation(lhs,rhs,output)
    return checked
