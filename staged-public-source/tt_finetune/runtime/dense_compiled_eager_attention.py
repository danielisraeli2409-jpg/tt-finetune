"""Original head-batched eager contract, distinct from per-head rectangular math.

Only the explicit singleton affine replay selects this candidate. FP32 QK/softmax,
BF16 PV/dP/dV and FP32 dQ/dK arrivals preserve the saved compiled contract.
No Flash/Qwen rewrite, decoder autograd, CPU attention or long-S acceptance.
"""
import torch

from .dense_eager_layer_attention import DenseEagerLayerAttention
from tt_finetune.kernels.tt_lang_compiled_batched_matmul import (
    build_compiled_batched_matmul, batched_matmul_shape)


def compiled_eager_sequence_matches(tokens):
    """Construction geometry, NOT context, memory or numerical acceptance."""
    return type(tokens) is int and tokens > 0 and tokens % 32 == 0


class DenseCompiledEagerLayerAttention(DenseEagerLayerAttention):
    def __init__(self, *, batch_size=1, **kwargs):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError('compiled eager attention needs actual positive batch geometry')
        self.batch_size = batch_size
        super().__init__(**kwargs)
        c, p = self.contract, self.plan
        if (self.device.type != 'xla' or not compiled_eager_sequence_matches(p.tokens) or p.query_heads != p.kv_heads
                or c.score_operand_dtype != torch.float32 or c.score_scale != 1.
                or c.query_scale_operations or c.score_scale_operations or c.probability_dropout is not None
                or c.softmax_input_dtype != torch.float32 or c.softmax_output_dtype != torch.float32
                or c.probability_dtype != torch.bfloat16):
            raise ValueError('compiled batched eager candidate requires actual unscaled FP32 MHA/BF16 probability')
        # Frozen geometry mask only; never read an evolving score/Q/K/gradient.
        self.allowed = self.owner._allowed(0, p.tokens).reshape(1, 1, p.tokens, p.tokens)

    @property
    def tensors(self):
        return (self.allowed,)

    def rebind(self, mapping):
        self.allowed = mapping[id(self.allowed)]

    def _retire(self, *values):
        if self.device.type != 'xla':
            return values  # isolated host wiring tests, NOT a CPU native owner
        return self.owner._retire(*values)

    def _matmul(self, left, right, *, role, transpose_a=False, transpose_b=False,allow_partial_tiles=False):
        if type(allow_partial_tiles) is not bool:
            raise ValueError('compiled eager logical tiles require an explicit Boolean')
        batch = dict(allow_batch=True) if getattr(self,'batch_size',1) != 1 else {}
        if allow_partial_tiles:
            batch['allow_partial_tiles']=True
        shape = batched_matmul_shape(tuple(left.shape), tuple(right.shape),
            transpose_a=transpose_a, transpose_b=transpose_b, **batch)
        operation = build_compiled_batched_matmul(lhs_shape=tuple(left.shape), rhs_shape=tuple(right.shape),
            dtype=left.dtype, transpose_a=transpose_a, transpose_b=transpose_b, **batch)
        result = operation(left, right, self.destinations.buffer('compiled_eager.'+role, shape, left.dtype))
        return self._retire(result)[0]

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        p = self.plan
        batch_size = getattr(self,'batch_size',1)
        if (query.shape != (batch_size, p.tokens, p.query_heads, p.dimension) or key.shape != query.shape
                or value.shape != (batch_size, p.kv_heads, p.tokens, p.dimension) or scale != 1.
                or any(v.dtype != torch.bfloat16 or v.device != self.device for v in (query, key, value))):
            raise ValueError('compiled eager forward differs from its actual BF16 MHA projections')
        q, k, v = self._retire(query.transpose(1, 2).float(), key.transpose(1, 2).float(), value)
        scores = self._matmul(q, k, role='qk', transpose_b=True)
        scores = torch.where(self.allowed, scores, self.plan.mask_fill)
        probability = torch.softmax(scores, dim=-1)
        probability, rounded = self._retire(probability, probability.bfloat16())
        output = self._matmul(rounded, v, role='pv')
        context.saved_tensors = (q, k, v, probability, rounded)
        return output

    @torch.no_grad()
    def backward(self, context, gradient):
        if len(context.saved_tensors) != 5:
            raise RuntimeError('compiled eager backward lost its immutable forward checkpoint')
        q, k, v, probability, rounded = context.saved_tensors
        if (gradient.shape != v.shape or gradient.dtype != torch.bfloat16 or gradient.device != self.device):
            raise ValueError('compiled eager backward differs from its saved output ABI')
        gradient, = self._retire(gradient)
        dv = self._matmul(rounded, gradient, role='dv', transpose_a=True)
        dp = self._matmul(gradient, v, role='dp', transpose_b=True).float()
        ds = torch.ops.aten._softmax_backward_data.default(dp, probability, -1, torch.float32)
        ds = torch.where(self.allowed, ds, 0.)
        ds, = self._retire(ds)
        # Original dK is Q.T@dScore in heads-major [B,H,D,S], and is rounded
        # before transposition. Do not commute it into dScore.T@Q.
        dk = self._matmul(q, ds, role='dk', transpose_a=True).bfloat16().transpose(-1, -2)
        dq = self._matmul(ds, k, role='dq').bfloat16()
        dq, dk, dv = self._retire(dq, dk, dv)
        return dq.transpose(1, 2), dk.transpose(1, 2), dv
