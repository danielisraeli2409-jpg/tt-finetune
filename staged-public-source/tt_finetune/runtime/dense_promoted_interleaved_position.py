"""Observed full interleaved helper with SOURCE-promoted FP32 products.

Pairs are even/odd, not split halves. The real input adjoint zero-expands and
joins its two SliceBackward branches in FP32 BEFORE the single BF16 cast.
Shared word transport/zero-sign retirement is reused, not split-half math.
"""
from dataclasses import dataclass
import hashlib
import inspect
import sys

import torch

from .dense_bf16_split_position_observation import actual_split_helper
from .dense_fp32_split_position import _PositionOps, _words
from .dense_promoted_split_position import DensePromotedRowPosition
from .dense_row_head_position import DenseRowHeadPosition


def promoted_interleaved_forward(source, cosine, sine):
    wide = source.float()
    rotated = torch.stack((-wide[..., 1::2], wide[..., ::2]), -1).flatten(-2)
    return (wide * cosine + rotated * sine).bfloat16()


def promoted_interleaved_backward(gradient, cosine, sine):
    wide = gradient.float()
    term = wide * sine
    # Actual StackBackward/select → negative odd branch → both SliceBackward
    # zero-expanded contributions → direct edge. Preserve this addition order.
    odd = torch.ops.aten.slice_backward.default(-term[..., ::2], list(term.shape),
        term.ndim - 1, 1, sys.maxsize, 2)
    even = torch.ops.aten.slice_backward.default(term[..., 1::2], list(term.shape),
        term.ndim - 1, 0, sys.maxsize, 2)
    rotated = odd + even
    return (wide * cosine + rotated).bfloat16()


class _InterleavedOps(_PositionOps):
    allowed = _PositionOps.allowed | {'aten.stack.default', 'aten.view.default'}


@dataclass(frozen=True)
class PromotedInterleavedPositionContract:
    head_dimension: int
    helper_sha256: str
    table_dtype: torch.dtype
    operators: tuple

    def provenance(self):
        return dict(contract='actual_full_interleaved_source_promoted_before_products_v1',
            head_dimension=self.head_dimension, helper_sha256=self.helper_sha256,
            table_dtype=str(self.table_dtype), operators=self.operators,
            derivative='FP32_odd_then_even_zero_expanded_join_direct_join_then_ONE_BF16_cast',
            cpu_actual_helper_and_adjoint_checked=True, native_numerical_accepted=False)


def observe_promoted_interleaved_position(attention, *, head_dimension, rotary_dimension, table_dtype):
    if (type(head_dimension) is not int or head_dimension <= 0 or head_dimension % 32
            or rotary_dimension != head_dimension or table_dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError('promoted interleaved position requires actual full tiled heads and table dtype')
    helper = actual_split_helper(attention)
    parameters = inspect.signature(helper).parameters
    if any(p.default is inspect.Parameter.empty and i >= 4 for i, p in enumerate(parameters.values())):
        raise ValueError('shared interleaved helper cannot require an indexed/per-layer position interface')
    records = []
    for rows in (2, 3):
        generator = torch.Generator().manual_seed(1357 + rows)
        q = torch.randn(1, 2, rows, head_dimension, dtype=torch.bfloat16, generator=generator).requires_grad_()
        k = torch.randn(1, 1, rows, head_dimension, dtype=torch.bfloat16, generator=generator).requires_grad_()
        with torch.no_grad():
            q[..., 0], k[..., 0] = -0., -0.
        c = torch.randn(1, rows, head_dimension, dtype=table_dtype, generator=generator)
        s = torch.randn(c.shape, dtype=table_dtype, generator=generator)
        c[:, 0], s[:, 0] = 1., 0.
        originals = [v.detach().clone() for v in (q, k, c, s)]
        trace = _InterleavedOps()
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), trace:
            outputs = helper(q, k, c, s)
        if not isinstance(outputs, tuple) or len(outputs) != 2:
            raise ValueError('interleaved helper must return the actual Q/K pair')
        for source, output in zip((q, k), outputs, strict=True):
            if not _words(output, promoted_interleaved_forward(source, c.unsqueeze(1), s.unsqueeze(1))):
                raise ValueError('actual helper differs from full source-promoted interleaved FP32 forward')
            gradient = torch.randn(source.shape, dtype=source.dtype, generator=generator)
            gradient[:, :, 0] = -0.
            with torch.enable_grad():
                derivative, = torch.autograd.grad(output, source, gradient)
            if not _words(derivative, promoted_interleaved_backward(gradient, c.unsqueeze(1), s.unsqueeze(1))):
                raise ValueError('actual interleaved helper differs from FP32 zero-expanded input adjoint')
        if not all(_words(a, b) for a, b in zip((q, k, c, s), originals, strict=True)):
            raise ValueError('interleaved helper modified an input/frozen table')
        records.append(tuple(trace.ops))
    if records[0] != records[1]:
        raise ValueError('interleaved helper graph changes with token geometry')
    return PromotedInterleavedPositionContract(head_dimension,
        hashlib.sha256(inspect.getsource(helper).encode()).hexdigest(), table_dtype, records[0])


class DensePromotedInterleavedRowPosition(DensePromotedRowPosition):
    """Reuse physical pack/unpack/widen/retirement ONLY, not split-half pairing."""
    def __init__(self, *, heads, tokens, dimension, device, destinations, cosine, sine, contract, prefix,
                 compiled_frozen_position=None,shared_frozen_from=None,batch_size=1):
        DenseRowHeadPosition.__init__(self, heads=heads, tokens=tokens, dimension=dimension,
            device=device, destinations=destinations, prefix=prefix,batch_size=batch_size)
        if (not isinstance(contract, PromotedInterleavedPositionContract) or contract.head_dimension != dimension
                or cosine.shape != (1, tokens, dimension) or sine.shape != cosine.shape
                or cosine.dtype != contract.table_dtype or sine.dtype != cosine.dtype
                or cosine.device.type != 'cpu' or sine.device != cosine.device
                or cosine.requires_grad or sine.requires_grad
                or not torch.isfinite(cosine).all() or not torch.isfinite(sine).all()):
            raise ValueError('interleaved row position requires its actual full shared table/helper contract')
        self.contract = contract
        self.compiled_frozen_position=compiled_frozen_position
        if shared_frozen_from is not None:
            previous=shared_frozen_from
            if (type(previous) is not type(self) or compiled_frozen_position is None
                    or previous.compiled_frozen_position is not compiled_frozen_position
                    or previous.forward_plan!=self.forward_plan or previous.device!=self.device
                    or previous.contract!=contract
                    or any(t.shape!=self.forward_plan.head_shape or t.dtype!=torch.float32
                        or t.device!=self.device or t.requires_grad for t in previous.tensors)):
                raise ValueError('shared interleaved sources need identical frozen authority/device/geometry')
            compiled_frozen_position.validate(tokens=tokens,dimension=dimension)
            self.cosine,self.sine,self.sign,self.inverse_sign,self.slice_zero=previous.tensors
            return
        if compiled_frozen_position is not None:
            from .dense_centered_frozen_position import FrozenCenteredPosition
            if not isinstance(compiled_frozen_position,FrozenCenteredPosition):
                raise ValueError('interleaved source needs actual compiled frozen authority')
            compiled_frozen_position.validate(tokens=tokens,dimension=dimension)
            cosine,sine=compiled_frozen_position.cosine,compiled_frozen_position.sine
        from .segmented_resident_engine import stream_initialized_input

        self.cosine = stream_initialized_input(
            f"{prefix}.cosine", cosine[0].repeat(batch_size * heads, 1).float(), self.device)
        self.sine = stream_initialized_input(
            f"{prefix}.sine", sine[0].repeat(batch_size * heads, 1).float(), self.device)
        signs = torch.tensor([-1., 1.]).repeat(dimension // 2).reshape(1, dimension).repeat(batch_size * heads * tokens, 1)
        self.sign = stream_initialized_input(f"{prefix}.sign", signs, self.device)
        self.inverse_sign = stream_initialized_input(f"{prefix}.inverse_sign", -signs, self.device)
        self.slice_zero = stream_initialized_input(f"{prefix}.slice_zero", torch.zeros_like(signs), self.device)

    @property
    def tensors(self):
        return self.cosine, self.sine, self.sign, self.inverse_sign, self.slice_zero

    def rebind(self, mapping):
        self.cosine, self.sine, self.sign, self.inverse_sign, self.slice_zero = (mapping[id(v)] for v in self.tensors)

    def _swap_bf16(self, source, name):
        dimension = self.forward_plan.dimension
        order = tuple(i ^ 1 for i in range(dimension))
        if self.device.type == 'cpu':
            return source[:, order]
        from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
        from .segmented_resident_engine import _device_data_leaves
        value = build_tt_lang_dense_column_permutation(rows=source.shape[0], columns=dimension, order=order)(
            source, self.destinations.buffer(self.prefix + '.swap.' + name, source.shape))
        return _device_data_leaves((value,), allow_materialized_aliases=True)[0]

    @torch.no_grad()
    def backward(self, gradient, *, name):
        if (gradient.shape != self.forward_plan.head_shape or gradient.dtype != torch.bfloat16
                or gradient.device != self.device):
            raise ValueError('interleaved adjoint differs from its actual saved BF16 row geometry')
        wide = self._wide(gradient, 'backward.' + name)
        if self.device.type == 'cpu':
            result = promoted_interleaved_backward(wide, self.cosine, self.sine)
        else:
            # Source034/interleaved controls already isolated TT's stride-2
            # SliceBackward placement defect. Do not compile that rejected
            # reference lowering here. Preserve the actual FP32 product and
            # zero-expanded join using the EXISTING typed uint32 transport.
            # There is still only ONE BF16 source-gradient cast at the end.
            from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
            from .segmented_resident_engine import _device_data_leaves
            term = self._fp32_binary(wide, self.sine, operation='mul', name=name+'.sine_gradient')
            permuted = build_tt_lang_dense_column_permutation(rows=term.shape[0], columns=term.shape[1],
                order=tuple(i ^ 1 for i in range(term.shape[1])), dtype=torch.float32)(
                    term, self.destinations.buffer(self.prefix+'.inverse_pair.'+name, term.shape, torch.float32))
            permuted, = _device_data_leaves((permuted,), allow_materialized_aliases=True)
            signed = self._fp32_binary(permuted, self.inverse_sign, operation='mul', name=name+'.inverse_sign')
            rotated = self._fp32_binary(signed, self.slice_zero, operation='add', name=name+'.slice_join')
            direct = self._fp32_binary(wide, self.cosine, operation='mul', name=name+'.cosine_gradient')
            joined = self._fp32_binary(direct, rotated, operation='add', name=name+'.source_join')
            result = self._retire_bf16(joined, name=name+'.source_gradient')
        return self.unpack(result, name=name)
