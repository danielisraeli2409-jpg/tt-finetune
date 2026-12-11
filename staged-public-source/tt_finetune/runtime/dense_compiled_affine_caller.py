"""Explicit raw-affine FP32 frozen-base / packed-BF16 LoRA caller edge.

Distinct from the accepted BF16-retired postnorm caller. A producer-bound edge
is single-use and ephemeral: backward keeps the existing BF16 source/rank and
FP32 norm statistics, never an additional raw affine activation or model copy.
CPU normalization exists only for HOST scaffolds; production selection/linear
construction is XLA-only and has no CPU training fallback.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .dense_compiled_affine_norm import DenseCompiledAffineNorm,DenseCompiledAffineCheckpoint
from .dense_compiled_fp32_base_projection import DenseCompiledFP32BaseProjection
from .dense_projection import DenseProjectionCheckpoint
from tt_finetune.kernels.tt_lang_compiled_matrix_matmul import build_compiled_matrix_linear as build_linear

CONTRACT='same_owner_prepack_affine_FP32_base_and_BF16_LoRA_v1'
_retain_fp32_linear_destination = ContextVar('retain_fp32_linear_destination', default=False)


@contextmanager
def original_affine_destination_scope():
    """Retain the destination across updates for the original bounded prenorm owner."""
    token = _retain_fp32_linear_destination.set(True)
    try:
        yield
    finally:
        _retain_fp32_linear_destination.reset(token)


@dataclass(frozen=True)
class DenseAffineLinearCaller:
    bf16: torch.Tensor
    fp32: torch.Tensor
    producer: object


class DenseCompiledAffineCallerNorm(DenseCompiledAffineNorm):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._linear_caller=None

    @torch.no_grad()
    def forward_for_linear(self,source):
        self._check(source)
        if self._linear_caller is not None:
            raise RuntimeError('affine norm still owns an unconsumed linear caller')
        value=self._widen(source,'source_fp32').reshape(1,self.rows,self.width)
        centered=value-value.mean(-1,keepdim=True)
        variance=(centered*centered).mean(-1,keepdim=True)
        rstd=(variance+self.norm.epsilon).rsqrt()
        rounded_centered=centered.reshape_as(source).bfloat16()
        if self.device.type=='xla':
            normalized=self._compiled_rms_norm(rounded_centered,self.weight)
        else:
            normalized=F.rms_norm(rounded_centered,[self.width],self.weight,self.norm.epsilon)
        affine=normalized.float()+self.bias.float()
        caller=DenseAffineLinearCaller(affine.bfloat16().reshape_as(source),affine.reshape_as(source),self)
        self._linear_caller=caller
        return caller,DenseCompiledAffineCheckpoint(centered,rstd,self)

    def consume_linear_caller(self,caller):
        if (not isinstance(caller,DenseAffineLinearCaller) or caller.producer is not self
                or self._linear_caller is not caller
                or caller.bf16.shape!=(self.rows,self.width) or caller.fp32.shape!=caller.bf16.shape
                or caller.bf16.dtype!=torch.bfloat16 or caller.fp32.dtype!=torch.float32
                or caller.bf16.device!=self.device or caller.fp32.device!=self.device):
            raise ValueError('affine linear caller has wrong producer, lifetime, dtype or geometry')
        self._linear_caller=None
        return caller.bf16,caller.fp32


class DenseCompiledAffineBaseProjection(DenseCompiledFP32BaseProjection):
    def __init__(self,projection,**kwargs):
        if projection.role!='mlp_up':
            raise ValueError('raw affine base requires its observed MLP-up consumer')
        super().__init__(projection,**kwargs)
        self.affine_producer=None

    def bind_affine_caller(self,producer):
        if self.generation or self.a is not None or self.b is not None or self.pending is not None or self.affine_producer is not None:
            raise RuntimeError('affine producer binding requires the initial idle projection')
        if (not isinstance(producer,DenseCompiledAffineCallerNorm) or producer.device!=self.device
                or producer.rows!=self.tokens or producer.width!=self.inputs):
            raise ValueError('affine producer differs from the actual linear input geometry')
        self.affine_producer=producer

    def forward(self,source,*,save_backward=True):
        raise ValueError('raw-affine projection requires its typed affine caller, not BF16 widening')

    @torch.no_grad()
    def forward_from_affine(self,caller,*,save_backward=True):
        if (self.affine_producer is None or not isinstance(caller,DenseAffineLinearCaller)
                or caller.producer is not self.affine_producer):
            raise ValueError('raw affine caller must belong to the bound normalization producer')
        if self.a is None or self.b is None or self.pending is not None:
            raise RuntimeError('raw affine projection needs idle current adapter state')
        source,source32=self.affine_producer.consume_linear_caller(caller)
        source,source32=self.retire(source,source32)
        delta,rank=self.forward_program(source,self.weight,
            F.pad(self.a,(0,0,0,self.physical_rank-self.logical_rank)),
            F.pad(self.b,(0,self.physical_rank-self.logical_rank)),
            self._buffer('delta',(self.tokens,self.outputs)),self._buffer('rank',(self.tokens,self.physical_rank)))
        source32,weight32,bias32,delta,rank=self.retire(source32,self.weight.float(),self.bias.float().reshape(1,-1),delta,rank)
        destination_name=self.projection.path+'.fp32_base.linear'
        destination=self.destinations.buffer(destination_name,(self.tokens,self.outputs),torch.float32)
        operation=build_linear(lhs_shape=tuple(source32.shape),rhs_shape=tuple(weight32.shape))
        base,=self.retire(operation(source32,weight32,bias32,destination))
        output,=self.retire(base.bfloat16()+delta)
        # The original bounded prenorm owner reuses this destination. Other
        # owners release it after the final BF16 consumer has completed.
        if not _retain_fp32_linear_destination.get():
            self.destinations.rebind_after_boundary(destination_name,source=destination,
                replacement=base,retired_tensors=(base,))
            self.destinations.release_after_boundary((destination_name,),retired_tensors=(base,))
        if save_backward:
            self.pending=DenseProjectionCheckpoint(source,rank[:,:self.logical_rank],self.a,self.b,self.generation)
        return output

    def provenance(self):
        value=super().provenance()
        value.update(forward='native_prepack_affine_FP32_frozen_linear_plus_packed_BF16_LoRA',
            frozen_input_contract=CONTRACT,raw_affine_base_caller_owned=True,
            BF16_caller_retired_before_both_branches=False,
            BF16_LoRA_and_raw_FP32_base_retired_separately=True,
            fp32_linear_destination_retired_after_BF16_output_completion=not _retain_fp32_linear_destination.get(),
            retained_raw_affine_in_backward_checkpoint=False,
            corresponding_adjoint='existing_BF16_caller_accumulated_FP32_base_and_native_LoRA_adjoint_candidate')
        return value
