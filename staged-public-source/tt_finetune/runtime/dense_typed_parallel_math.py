"""Typed split-prefix and affine pieces for a distinct parallel native profile.

Preserve BF16-first and FP32-later boundaries; do not promote all hidden states
at entry or reuse an unrelated full-head position/analytic norm contract. The
operations are component-qualified, not automatic architecture/model admission.
CPU calls are explicit host diagnostics, never an execution fallback.
"""
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from .dense_promoted_affine_block import AffineNormCheckpoint, affine_forward, affine_adjoint_pieces
from .rotary_compiler_lowering import _literal_split_half, _lowered_split_half


TYPED_PARTIAL_SPLIT_CONTRACT = 'compiled_tt_typed_partial_split32_bf16_tables_v1'
FP32_TABLE_PARTIAL_SPLIT_CONTRACT = 'compiled_tt_fp32_partial_split32_fp32_tables_v1'


def _position_check(value, cosine, sine, *, contract=TYPED_PARTIAL_SPLIT_CONTRACT):
    table_dtype = (torch.bfloat16 if contract == TYPED_PARTIAL_SPLIT_CONTRACT
        else torch.float32 if contract == FP32_TABLE_PARTIAL_SPLIT_CONTRACT else None)
    if (value.ndim != 4 or value.shape[0] <= 0 or value.shape[1] <= 0
            or value.shape[2] <= 0 or value.shape[3] <= 32
            or value.dtype not in (torch.bfloat16, torch.float32)
            or cosine.ndim != 3 or cosine.shape[0] not in (1, value.shape[0])
            or cosine.shape[1:] != (value.shape[2], 32) or sine.shape != cosine.shape
            or table_dtype is None or cosine.dtype != table_dtype or sine.dtype != cosine.dtype
            or (table_dtype == torch.float32 and value.dtype != torch.float32)
            or cosine.device != value.device or sine.device != value.device
            or cosine.requires_grad or sine.requires_grad):
        raise ValueError('typed partial position needs actual batch/head geometry, split32 prefix and its frozen table phase')


@torch.no_grad()
def typed_partial_split_forward(value, cosine, sine, *, contract=TYPED_PARTIAL_SPLIT_CONTRACT):
    _position_check(value, cosine, sine, contract=contract)
    leading = value[..., :32]
    rotated = (_lowered_split_half(leading) if value.dtype == torch.float32
        else _literal_split_half(leading))
    prefix = leading * cosine.unsqueeze(1) + rotated * sine.unsqueeze(1)
    return torch.cat((prefix, value[..., 32:]), -1)


@torch.no_grad()
def typed_partial_split_backward(gradient, cosine, sine, *, contract=TYPED_PARTIAL_SPLIT_CONTRACT):
    _position_check(gradient, cosine, sine, contract=contract)
    leading = gradient[..., :32]
    sine_term = leading * sine.unsqueeze(1)
    if gradient.dtype == torch.float32:
        # Adjoint of the explicitly repaired where/sign permutation. Retain
        # the two masked branches, including signed-zero accumulation.
        mask = torch.arange(32, device=gradient.device) < 16
        zeros = torch.zeros_like(sine_term)
        swapped = torch.where(mask, zeros, sine_term) + (-torch.where(mask, sine_term, zeros))
        rotated = F.pad(swapped[..., 16:], (0, 16)) + F.pad(swapped[..., :16], (16, 0))
    else:
        rotated = F.pad(sine_term[..., 16:], (0, 16)) + F.pad(-sine_term[..., :16], (16, 0))
    direct = leading * cosine.unsqueeze(1)
    prefix = direct + rotated
    # Both disjoint SliceBackward paths are zero-expanded and added. A tail
    # word copy or one combined analytic inverse loses signed-zero behavior.
    return F.pad(gradient[..., 32:], (32, 0)) + F.pad(prefix, (0, gradient.shape[-1] - 32))


class DenseTypedPartialSplitPosition:
    def __init__(self, cosine, sine, *, dimension, device, boundary, contract, batch_size=1):
        table_dtype = (torch.bfloat16 if contract == TYPED_PARTIAL_SPLIT_CONTRACT
            else torch.float32 if contract == FP32_TABLE_PARTIAL_SPLIT_CONTRACT else None)
        if (table_dtype is None or type(dimension) is not int or dimension <= 32
                or type(batch_size) is not int or batch_size <= 0
                or cosine.device.type != 'cpu' or sine.device != cosine.device
                or cosine.ndim != 3 or cosine.shape != sine.shape or cosine.shape[0] not in (1, batch_size)
                or cosine.shape[1] <= 0 or cosine.shape[2] != 32
                or cosine.dtype != table_dtype or sine.dtype != cosine.dtype
                or cosine.requires_grad or sine.requires_grad or not callable(boundary)
                or not bool(cosine.isfinite().all()) or not bool(sine.isfinite().all())):
            raise ValueError('typed position needs its explicit contract and actual frozen CPU split32 tables')
        self.device, self.dimension = torch.device(device), dimension
        if self.device.type not in ('cpu', 'xla') or (self.device.type == 'xla' and cosine.shape[1] % 32):
            raise ValueError('typed position needs actual tiled XLA tokens or explicit CPU diagnostic geometry')
        self.tokens = cosine.shape[1]
        self.batch_size = batch_size
        self.contract, self.boundary = contract, boundary
        from .segmented_resident_engine import stream_initialized_input

        self.cosine, self.sine = self.boundary((
            stream_initialized_input('position.cosine', cosine, self.device),
            stream_initialized_input('position.sine', sine, self.device)))

    @property
    def tensors(self):
        return self.cosine, self.sine

    def rebind(self, mapping):
        self.cosine, self.sine = (mapping.get(id(v), v) for v in self.tensors)

    def _check(self, value):
        if (value.ndim != 4 or value.shape[0] != self.batch_size
                or value.shape[2:] != (self.tokens, self.dimension)
                or value.device != self.device):
            raise ValueError('typed position changed its actual sequence/head geometry/device')
        _position_check(value, self.cosine, self.sine, contract=self.contract)

    @torch.no_grad()
    def forward(self, value):
        self._check(value)
        return typed_partial_split_forward(value, self.cosine, self.sine, contract=self.contract)

    @torch.no_grad()
    def backward(self, gradient):
        self._check(gradient)
        return typed_partial_split_backward(gradient, self.cosine, self.sine, contract=self.contract)

    def provenance(self):
        return dict(contract=self.contract, actual_sequence=self.tokens, actual_head_dimension=self.dimension,
            rotary_dimension=32, frozen_table_dtype=str(self.cosine.dtype), execution_device=str(self.device),
            first_phase=('not admitted by FP32-table contract' if self.contract==FP32_TABLE_PARTIAL_SPLIT_CONTRACT
                else 'BF16 literal split-prefix'), later_phase='FP32 explicit repaired where/sign permutation',
            admitted_source_phases=(['torch.float32'] if self.contract==FP32_TABLE_PARTIAL_SPLIT_CONTRACT
                else ['torch.bfloat16','torch.float32']),
            backward='typed products, actual permutation adjoint and zero-expanded partial SliceBackward add',
            actual_model_table_producer_NOT_proven_here=True, automatic_model_admission=False,
            whole_model_numerical_accepted=False)


@dataclass(frozen=True)
class TypedAffineCheckpoint:
    statistics: AffineNormCheckpoint
    weight: torch.Tensor
    source_dtype: torch.dtype

    @property
    def tensors(self):
        return self.statistics.centered, self.statistics.reciprocal_std, self.weight

    def rebind(self, boundary):
        values = tuple(boundary(self.tensors))
        if (len(values) != 3 or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(self.tensors, values, strict=True))):
            raise ValueError('typed affine checkpoint changed its actual statistics/weight ABI')
        return replace(self, statistics=AffineNormCheckpoint(values[0], values[1]), weight=values[2])


@torch.no_grad()
def typed_affine_forward(source, weight, bias, epsilon):
    if (source.dtype not in (torch.bfloat16, torch.float32) or weight.requires_grad or bias.requires_grad):
        raise ValueError('typed affine needs actual BF16/FP32 source and frozen affine state')
    output, saved = affine_forward(source.float(), weight, bias, epsilon)
    return output.to(source.dtype), TypedAffineCheckpoint(saved, weight, source.dtype)


@torch.no_grad()
def typed_affine_adjoint_pieces(saved, gradient):
    if (not isinstance(saved, TypedAffineCheckpoint) or gradient.dtype != saved.source_dtype
            or gradient.shape != saved.statistics.centered.shape
            or gradient.device != saved.statistics.centered.device):
        raise ValueError('typed affine adjoint needs its actual saved geometry and source phase')
    return affine_adjoint_pieces(saved.statistics, gradient.float(), saved.weight)


@torch.no_grad()
def typed_affine_backward(saved, gradient):
    centered, mean = typed_affine_adjoint_pieces(saved, gradient)
    return (centered + mean).to(saved.source_dtype)
