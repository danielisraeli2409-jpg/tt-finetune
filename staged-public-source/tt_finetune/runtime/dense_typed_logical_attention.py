"""Explicit typed logical-MHA contract, not automatic model admission.

Loss forward uses the original SDK padded/narrowed BF16 operation. Its manual
adjoint rematerializes the original LOGICAL shapes and actual BF16/FP32 phase.
These are distinct numerical boundaries. No prescaling by sqrt(scale), causal
flag substitution, width-derived padded scale, or host training fallback.

The source217 D80/H32/S128 component is exact in both phases. Other geometries,
long-sequence bounded memory and whole-model lifecycle are NOT thereby proven.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


TYPED_LOGICAL_ATTENTION_CONTRACT = 'compiled_tt_typed_logical_mha_sdk_loss_forward_v1'


def typed_attention_shape(*, tokens, heads, dimension, batch_size=1):
    if (any(type(v) is not int or v <= 0 for v in (batch_size, tokens, heads, dimension))
            or tokens % 32):
        raise ValueError('typed logical attention requires positive actual MHA geometry and tiled tokens')
    return (batch_size, heads, tokens, dimension)


def typed_loss_forward_scale(scale, dtype):
    if (isinstance(scale, bool) or not isinstance(scale, (int, float))
            or not math.isfinite(scale) or scale <= 0
            or dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError('typed logical attention requires the actual positive score scale and BF16/FP32 phase')
    # Frozen scalar metadata, not a device/evolving tensor read. The original
    # BF16 first phase rounds its scalar; FP32 later phases do not round to BF16.
    return float(torch.tensor(scale, dtype=dtype))


@dataclass(frozen=True)
class TypedLogicalAttentionCheckpoint:
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    probability32: torch.Tensor
    probability: torch.Tensor
    generation: int


class DenseTypedLogicalAttention:
    """One explicit forward/adjoint owner; device tensors remain device-owned."""
    def __init__(self, *, tokens, heads, dimension, scale, device, destinations,
                 boundary, additive_mask, contract, batch_size=1):
        self.shape = typed_attention_shape(tokens=tokens, heads=heads, dimension=dimension,
            batch_size=batch_size)
        self.tokens, self.heads, self.dimension = tokens, heads, dimension
        self.batch_size = batch_size
        self.device = torch.device(device)
        if (contract != TYPED_LOGICAL_ATTENTION_CONTRACT or self.device != destinations.device
                or self.device.type not in ('cpu', 'xla') or not callable(boundary)
                or tuple(additive_mask.shape) != (batch_size, 1, tokens, tokens)
                or additive_mask.dtype != torch.bfloat16 or additive_mask.device != self.device):
            raise ValueError('typed attention needs its explicit contract, owned device and actual BF16 additive mask')
        self.loss_scales = {dtype: typed_loss_forward_scale(scale, dtype)
            for dtype in (torch.bfloat16, torch.float32)}
        self.scale, self.contract = scale, contract
        self.physical_dimension = (dimension + 31) // 32 * 32
        self.destinations, self.boundary, self.additive_mask = destinations, boundary, additive_mask
        self.pending = None
        self.generation = self.forward_calls = self.backward_calls = 0
        self.rematerialization_calls = 0
        self._replayed_generation = None
        self._failed = False

    def _retire(self, *values):
        return tuple(self.boundary(tuple(values)))

    @property
    def tensors(self):
        saved = self.pending
        return ((self.additive_mask,) if saved is None else
            (self.additive_mask, saved.query, saved.key, saved.value, saved.probability32, saved.probability))

    def rebind(self, mapping):
        """Retain actual checkpoints across the enclosing layer's leaf cut."""
        self.additive_mask = mapping.get(id(self.additive_mask), self.additive_mask)
        saved = self.pending
        if saved is not None:
            self.pending = TypedLogicalAttentionCheckpoint(*(mapping.get(id(v), v) for v in
                (saved.query, saved.key, saved.value, saved.probability32, saved.probability)), saved.generation)

    def _check_heads(self, *values):
        if (not values or any(tuple(v.shape) != self.shape or v.device != self.device
                or v.dtype not in self.loss_scales for v in values)
                or any(v.dtype != values[0].dtype for v in values)):
            raise ValueError('typed attention operands changed their logical shape/device/precision phase')

    def _matmul(self, lhs, rhs, *, role, transpose_a=False, transpose_b=False):
        from tt_finetune.kernels.tt_lang_compiled_batched_matmul import build_compiled_batched_matmul
        operation = build_compiled_batched_matmul(lhs_shape=tuple(lhs.shape), rhs_shape=tuple(rhs.shape),
            dtype=lhs.dtype, transpose_a=transpose_a, transpose_b=transpose_b, allow_partial_tiles=True,
            **({'allow_batch': True} if self.batch_size != 1 else {}))
        phase = str(lhs.dtype).split('.')[-1]
        output = operation(lhs, rhs, self.destinations.buffer(phase + '.' + role, operation.output_shape, lhs.dtype))
        return self._retire(output)[0]

    @torch.no_grad()
    def forward(self, query, key, value, *, save_backward=True, logical_output=False):
        if (type(save_backward) is not bool or type(logical_output) is not bool
                or (logical_output and not save_backward)):
            raise ValueError('typed attention needs explicit loss/checkpoint/logical replay ownership')
        if self._failed:
            raise RuntimeError('typed attention has a failed rematerialization lifetime')
        self._check_heads(query, key, value)
        if self.pending is not None:
            raise RuntimeError('typed attention has an unconsumed adjoint checkpoint')
        if self.device.type != 'xla':
            raise ValueError('typed attention execution is XLA-only; no CPU training fallback')
        if not logical_output:
            import tt_torch.custom_ops  # Existing qualified SDK custom call.
            padding = self.physical_dimension - self.dimension
            qp, kp, vp = self._retire(*(F.pad(v, (0, padding)).bfloat16() for v in (query, key, value)))
            result = torch.ops.tt.scaled_dot_product_attention(qp, kp, vp, self.additive_mask,
                False, self.loss_scales[query.dtype])
            result = result[..., :self.dimension].to(query.dtype).transpose(1, 2).contiguous()
            result, = self._retire(result)
        if not save_backward:
            self.forward_calls += 1
            return result
        score = self._matmul(query, key, role='qk', transpose_b=True) * self.scale
        score = score + self.additive_mask
        probability32, = self._retire(torch.softmax(score.float(), dim=-1))
        probability, = self._retire(probability32.to(query.dtype))
        self.generation += 1
        self.pending = TypedLogicalAttentionCheckpoint(query, key, value, probability32, probability, self.generation)
        self.forward_calls += 1
        if logical_output:
            result = self._matmul(probability, value, role='whole_replay_pv')
            result, = self._retire(result.transpose(1, 2).contiguous())
        return result

    @torch.no_grad()
    def rematerialize_output(self, *, expected_checkpoint):
        """Actual typed logical P@V for downstream backward checkpoints ONLY.

        Does not change the SDK loss-forward value, saved probability, precision
        phase or parameter generation. One explicit replay per forward lifetime.
        """
        saved = self.pending
        if (self._failed or saved is None or saved is not expected_checkpoint
                or saved.generation != self.generation or self._replayed_generation == self.generation):
            raise RuntimeError('typed attention replay requires its exact unreplayed current checkpoint/generation')
        try:
            result = self._matmul(saved.probability, saved.value, role='pv_replay')
            result, = self._retire(result.transpose(1, 2).contiguous())
            self._replayed_generation = self.generation
            self.rematerialization_calls += 1
            return result
        except Exception:
            self._failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient):
        if self._failed:
            raise RuntimeError('typed attention has a failed rematerialization lifetime')
        saved = self.pending
        if saved is None:
            raise RuntimeError('typed attention backward requires its actual forward checkpoint')
        if (tuple(gradient.shape) != (self.batch_size, self.tokens, self.heads, self.dimension)
                or gradient.dtype != saved.query.dtype or gradient.device != self.device
                or saved.generation != self.generation):
            raise ValueError('typed attention adjoint changed actual output geometry/phase/generation')
        head_gradient, = self._retire(gradient.transpose(1, 2))
        dv = self._matmul(saved.probability, head_gradient, role='dv', transpose_a=True)
        dp = self._matmul(head_gradient, saved.value, role='dp', transpose_b=True)
        ds = torch.ops.aten._softmax_backward_data.default(dp.float(), saved.probability32, -1, torch.float32)
        ds, = self._retire(ds.to(saved.query.dtype) * self.scale)
        # Actual original Q.T @ dScore THEN transpose, not dScore.T @ Q.
        dk = self._matmul(saved.query, ds, role='dk', transpose_a=True).transpose(-1, -2)
        dq = self._matmul(ds, saved.key, role='dq')
        dq, dk, dv = self._retire(dq, dk, dv)
        self.pending = None
        self.backward_calls += 1
        return dq, dk, dv

    def provenance(self):
        return dict(contract=self.contract, actual_shape=list(self.shape), score_scale=self.scale,
            loss_forward_physical_dimension=self.physical_dimension,
            loss_forward_scale_by_phase={str(k): v for k, v in self.loss_scales.items()},
            loss_forward='SDK BF16 padded heads; explicit BF16 additive mask; is_causal=False; narrow then actual-phase cast',
            adjoint='logical typed QK; explicit FP32 softmax; original typed adjoint with Q.T@dScore then transpose',
            python_padding_in_adjoint=False, evolving_tensors_on_device=True,
            forward_calls=self.forward_calls, backward_calls=self.backward_calls,
            rematerialization_calls=self.rematerialization_calls,
            rematerialized_output_is_NOT_loss_forward=True,
            pending_checkpoint=self.pending is not None, automatic_model_admission=False,
            whole_model_numerical_accepted=False, long_sequence_bounded_memory_accepted=False)
