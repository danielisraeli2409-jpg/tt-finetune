"""All-FP32 bounded attention owner for isolated Native preparation.

The operation is a reusable kernel capability, not a training backend. Its
autograd wrapper is used ONLY while preparing the source graph; Native must
capture forward and backward before actual Resident launch. There is no CPU
implementation or automatic precision/algorithm fallback in this owner.
"""
from dataclasses import dataclass, replace
import math

import torch

from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_source_fp32_attention import (
    CONTRACT, SourceFP32ForwardPlan, SourceFP32BackwardPlan, build_source_fp32_attention,
)
from ..kernels.tt_lang_two_axis_native_backward import PHASES


@dataclass(frozen=True)
class SourceFP32AttentionContract:
    batch_size: int
    query_heads: int
    kv_heads: int
    tokens: int
    head_dimension: int
    score_scale: float
    causal: bool = True
    window: int | None = None
    mask_fill: float = float("-inf")
    permitted_mask_bits: int = 0
    operands_already_scaled: bool = False

    def __post_init__(self):
        if (any(type(v) is not int or v <= 0 for v in
                (self.batch_size, self.query_heads, self.kv_heads, self.tokens, self.head_dimension))
                or self.query_heads % self.kv_heads or type(self.score_scale) is not float
                or not math.isfinite(self.score_scale) or self.score_scale <= 0):
            raise ValueError("Source attention needs actual F32 B/Hq/Hkv/S/D and score scale")
        SourceFP32ForwardPlan(self.geometry, alpha=self.score_scale,
            permitted_mask_bits=self.permitted_mask_bits, operands_already_scaled=self.operands_already_scaled)

    @property
    def geometry(self):
        return TwoAxisEagerPlan(self.batch_size, self.query_heads, self.tokens,
            self.head_dimension, causal=self.causal, window=self.window, mask_fill=self.mask_fill)

    @property
    def q_shape(self):
        return self.batch_size, self.query_heads, self.tokens, self.head_dimension

    @property
    def kv_shape(self):
        return self.batch_size, self.kv_heads, self.tokens, self.head_dimension

    def provenance(self):
        b, h, s, d = self.q_shape
        plans = (SourceFP32ForwardPlan(self.geometry, alpha=self.score_scale,
                    permitted_mask_bits=self.permitted_mask_bits,operands_already_scaled=self.operands_already_scaled),
                 *(SourceFP32BackwardPlan(self.geometry, phase, alpha=self.score_scale,
                    permitted_mask_bits=self.permitted_mask_bits,operands_already_scaled=self.operands_already_scaled) for phase in PHASES))
        return dict(contract=CONTRACT, source_dtype="torch.float32", query_heads=h,
            kv_heads=self.kv_heads, batch_size=b, actual_sequence_length=s,
            actual_head_dimension=d, score_scale=self.score_scale,
            scalar_order=("ORIGINAL_CALLER_SCALED_OPERANDS_THEN_QK_FP32_PACK_THEN_ADDITIVE_MASK"
                if self.operands_already_scaled else "QK_FP32_PACK_THEN_SCALAR_FP32_PACK_THEN_ADDITIVE_MASK"),
            operands_already_scaled=self.operands_already_scaled,
            causal=self.causal, sliding_window=self.window,
            blocked_mask_fp32="-inf" if self.mask_fill == float("-inf") else self.mask_fill,
            blocked_mask_fp32_bits="0xff800000" if self.mask_fill == float("-inf") else "0xff7fffff",
            permitted_mask_fp32_bits=self.permitted_mask_bits,
            attention_score_probability_tile=[32, 32], device_attention_matrix_bytes=0,
            compact_saved_state_bytes=b*h*s*(3*d+2*32)*4,
            destination_logical_bytes=b*h*s*(4*d+3*32)*4,
            per_core_cb_bytes={"forward": plans[0].cb_bytes,
                **{phase: plan.cb_bytes for phase, plan in zip(PHASES, plans[1:], strict=True)}},
            core_grid=list(plans[0].core_grid),
            original_TT_SDK_FLOAT32_SDPA="BLOCKED_UNSUPPORTED_DTYPE",
            independent_numerical_qualified=False, physical_peak_measured=False,
            planner_counts_are_not_measured_allocator_peak=True,
            no_BF16_substitution=True, no_CPU_attention_fallback=True)


@dataclass(frozen=True)
class SourceFP32AttentionCheckpoint:
    owner: object
    generation: int
    tensors: tuple
    versions: tuple

    def rebind(self, boundary):
        if self.owner.pending is not self:
            raise RuntimeError("Only the current F32 checkpoint may publish a boundary rebind")
        values = tuple(boundary(self.tensors))
        if len(values) != len(self.tensors) or any(
                (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device)
                for a, b in zip(self.tensors, values, strict=True)):
            raise ValueError("F32 compact attention checkpoint changed typed ownership")
        result = replace(self, tensors=values, versions=tuple(v._version for v in values))
        self.owner.pending = result
        return result


class SourceFP32TwoAxisAttention:
    safe_default = False

    def __init__(self, contract, *, device, destinations):
        if not isinstance(contract, SourceFP32AttentionContract):
            raise ValueError("F32 attention requires its explicit source-precision contract")
        self.contract, self.device, self.destinations = contract, torch.device(device), destinations
        if self.device.type != "xla" or destinations.device != self.device:
            raise ValueError("F32 two-axis owner has no CPU or alternate-device implementation")
        self.forward_plan = SourceFP32ForwardPlan(contract.geometry, alpha=contract.score_scale,
            permitted_mask_bits=contract.permitted_mask_bits,operands_already_scaled=contract.operands_already_scaled)
        self.backward_plans = {phase: SourceFP32BackwardPlan(contract.geometry, phase,
            alpha=contract.score_scale, permitted_mask_bits=contract.permitted_mask_bits,
            operands_already_scaled=contract.operands_already_scaled) for phase in PHASES}
        self.generation, self.pending = 0, None
        self.forward_calls = self.backward_calls = 0

    def _require(self, values, shape):
        if any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32 or v.device != self.device
                or tuple(v.shape) != shape for v in values):
            raise ValueError("F32 attention changed actual source tensor shape/dtype/device")

    def _buffer(self, name, shape):
        return self.destinations.buffer("source_fp32_attention." + name, shape, torch.float32)

    def _retire(self, *values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values), allow_materialized_aliases=True)

    @torch.no_grad()
    def forward(self, query, key, value, *, save_backward=True):
        if self.pending is not None or type(save_backward) is not bool:
            raise RuntimeError("Consume F32 attention checkpoint before reusing its private workspace")
        self._require((query, key, value), self.contract.q_shape)
        plan = self.forward_plan
        q, k, v = self._retire(*(t.contiguous().reshape(plan.vector_shape) for t in (query, key, value)))
        output = self._buffer("output", plan.vector_shape)
        maximum = self._buffer("maximum", plan.statistics_shape)
        inverse = self._buffer("inverse", plan.statistics_shape)
        output, maximum, inverse = self._retire(*build_source_fp32_attention(plan)(q, k, v, output, maximum, inverse))
        self.generation += 1
        if save_backward:
            values = (q, k, v, maximum, inverse)
            self.pending = SourceFP32AttentionCheckpoint(self, self.generation, values,
                tuple(t._version for t in values))
        self.forward_calls += 1
        return output.reshape(self.contract.q_shape), self.pending

    @torch.no_grad()
    def backward(self, checkpoint, gradient):
        if (not isinstance(checkpoint, SourceFP32AttentionCheckpoint) or checkpoint.owner is not self
                or self.pending is not checkpoint or checkpoint.generation != self.generation
                or checkpoint.versions != tuple(t._version for t in checkpoint.tensors)):
            raise RuntimeError("F32 attention VJP requires its unchanged same-generation compact checkpoint")
        self._require((gradient,), self.contract.q_shape)
        q, k, v, maximum, inverse = checkpoint.tensors
        p = self.forward_plan
        dy, = self._retire(gradient.contiguous().reshape(p.vector_shape))
        common = q, k, v, dy, maximum, inverse
        correction = self._buffer("correction", p.statistics_shape)
        correction, = self._retire(build_source_fp32_attention(self.backward_plans["row_correction"])(*common, correction))
        dq = self._buffer("dq", p.vector_shape)
        dq, = self._retire(build_source_fp32_attention(self.backward_plans["dq"])(*common, correction, dq))
        dk, dv = (self._buffer(name, p.vector_shape) for name in ("dk", "dv"))
        dk, dv = self._retire(*build_source_fp32_attention(self.backward_plans["dkdv"])(*common, correction, dk, dv))
        self.pending = None
        self.backward_calls += 1
        return tuple(t.reshape(self.contract.q_shape) for t in (dq, dk, dv))

    def provenance(self):
        return dict(**self.contract.provenance(), forward_calls=self.forward_calls,
            backward_calls=self.backward_calls, source_preparation_autograd_only=True,
            steady_Native_HOST_autograd_allowed=False)


class _SourceFP32AttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, owner):
        save = any(ctx.needs_input_grad[:3])
        output, saved = owner.forward(query, key, value, save_backward=save)
        ctx.owner, ctx.saved_checkpoint = owner, saved
        return output

    @staticmethod
    def backward(ctx, gradient):
        dq, dk, dv = ctx.owner.backward(ctx.saved_checkpoint, gradient)
        return dq, dk, dv, None


def source_fp32_attention(query, key, value, owner):
    """Cold-preparation autograd node; the existing Native compiler captures it."""
    if not isinstance(owner, SourceFP32TwoAxisAttention):
        raise ValueError("Source F32 attention needs its actual bounded native owner")
    return _SourceFP32AttentionFunction.apply(query, key, value, owner)
