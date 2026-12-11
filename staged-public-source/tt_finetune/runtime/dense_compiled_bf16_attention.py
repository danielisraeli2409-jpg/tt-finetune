"""Explicit short post-norm compiled-TT numerical profile, not a Flash rewrite.

The ACTUAL whole-block contract is BF16 QK -> BF16 score/mask -> FP32 softmax
-> BF16 probability -> native BF16 PV. An isolated literal-attention graph
can instead lower to SDK forward: it is NOT this whole-block oracle. The saved
whole-block output and QKV were independently verified before choosing this
profile. Accepted FP32-statistics and other execution owners are unchanged.
No decoder autograd, CPU tensor replay, model-name routing or implicit padding.
"""
import torch

from .dense_head_attention import DenseLogicalHeadAttention

CONTRACT = 'compiled-tt-whole-block-bf16-score-fp32-softmax-bf16-pv-adjoint-v2'


def compiled_causal_mask(tokens):
    """Frozen full-causal geometry; matches the observed BF16 finite-min mask."""
    if type(tokens) is not int or tokens != 128:
        raise ValueError('compiled BF16 attention currently owns actual S128 only')
    return _finite_causal_mask(tokens)


def _finite_causal_mask(tokens):
    return torch.full((1, 1, tokens, tokens), torch.finfo(torch.bfloat16).min,
        dtype=torch.bfloat16).triu(diagonal=1)


class DenseCompiledBF16Attention(DenseLogicalHeadAttention):
    compiled_bf16_adjoint = True

    def __init__(self, *, rematerialize_probabilities=False, **kwargs):
        super().__init__(**kwargs)
        self._set_probability_checkpoint_policy(rematerialize_probabilities)
        qg, kg = self.query_geometry, self.kv_geometry
        if (self.device.type != 'xla' or self.tokens != 128 or self.scale != 1.
                or qg.heads != kg.heads or qg.logical_dimension != qg.physical_dimension
                or self.query_position is not None or self.key_position is not None
                or self.statistics_precision != 'sdk' or kwargs.get('execution_contract') is None
                or self.aligned_partial_split_contract is not None):
            raise ValueError('compiled BF16 attention needs actual unpadded causal MHA/no-position/S128/scale-one semantics')
        from .segmented_resident_engine import stream_initialized_input

        self.causal_mask = stream_initialized_input(
            "compiled_bf16_attention.causal_mask", compiled_causal_mask(self.tokens), self.device)

    @property
    def tensors(self):
        return (self.causal_mask,)

    def rebind(self, mapping):
        self.causal_mask = mapping[id(self.causal_mask)]

    def _retire(self, *values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(values, allow_materialized_aliases=True)

    def _matmul(self, left, right, *, role, transpose_a=False, transpose_b=False):
        from tt_finetune.kernels.tt_lang_compiled_batched_matmul import (
            build_compiled_batched_matmul, batched_matmul_shape)
        if left.shape[0] != self.plan.batch:
            raise ValueError('compiled BF16 matmul differs from its owned attention batch')
        batch_options = {"allow_batch": True} if self.plan.batch != 1 else {}
        shape = batched_matmul_shape(tuple(left.shape), tuple(right.shape),
            transpose_a=transpose_a, transpose_b=transpose_b, **batch_options)
        operation = build_compiled_batched_matmul(lhs_shape=tuple(left.shape), rhs_shape=tuple(right.shape),
            dtype=left.dtype, transpose_a=transpose_a, transpose_b=transpose_b, **batch_options)
        result = operation(left, right,
            self.destinations.buffer('compiled_bf16_attention.'+role, shape, left.dtype))
        return self._retire(result)[0]

    def _set_probability_checkpoint_policy(self, rematerialize):
        if type(rematerialize) is not bool:
            raise ValueError("Compiled BF16 attention requires an explicit probability checkpoint policy")
        self.rematerialize_probabilities = rematerialize

    def _probabilities(self, q, k):
        score = self._matmul(q, k, role='qk', transpose_b=True)
        probability = torch.softmax(((score * 1.0) + self.causal_mask).float(), dim=-1)
        return self._retire(probability, probability.bfloat16())

    def _save_checkpoint(self, context, q, k, v, probability, rounded):
        if self.rematerialize_probabilities:
            context.save_for_backward(q, k, v)
        else:
            context.save_for_backward(q, k, v, probability, rounded)

    def _restore_checkpoint(self, context):
        saved = context.saved_tensors
        if len(saved) != (3 if self.rematerialize_probabilities else 5):
            raise ValueError("Compiled BF16 attention lost its selected probability checkpoint")
        if self.rematerialize_probabilities:
            # This owner has no probability dropout. Replay the exact completed
            # Q/K inputs through the same matmul, mask, softmax and BF16 cast.
            return (*saved, *self._probabilities(*saved[:2]))
        return saved

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        qg = self.query_geometry
        if (query.shape != (1, self.tokens, qg.heads, qg.logical_dimension) or key.shape != query.shape
                or value.shape != (1, qg.heads, self.tokens, qg.logical_dimension) or scale != self.scale
                or any(t.device != self.device or t.dtype != torch.bfloat16 for t in (query, key, value))):
            raise ValueError('compiled BF16 attention differs from its observed projection ABI')
        qm = self.query_scale(query.reshape(self.tokens, qg.logical_columns))
        q, k, v = self._retire(qm.reshape_as(query).transpose(1, 2), key.transpose(1, 2), value)
        probability, rounded = self._probabilities(q, k)
        output = self._matmul(rounded, v, role='pv')
        self._save_checkpoint(context, q, k, v, probability, rounded)
        return output

    @torch.no_grad()
    def backward(self, context, gradient):
        qg = self.query_geometry
        if (gradient.shape != (1, qg.heads, self.tokens, qg.logical_dimension)
                or gradient.device != self.device or gradient.dtype != torch.bfloat16):
            raise ValueError('compiled BF16 attention backward differs from its saved geometry')
        q, k, v, probability, rounded = self._restore_checkpoint(context)
        gradient, = self._retire(gradient)
        dv = self._matmul(rounded, gradient, role='dv', transpose_a=True)
        dp = self._matmul(gradient, v, role='dp', transpose_b=True)
        ds = torch.ops.aten._softmax_backward_data.default(dp.float(), probability, -1, torch.float32).bfloat16()
        ds, = self._retire(ds * 1.0)
        dq = self._matmul(ds, k, role='dq')
        # Keep Q.T@dScore, rounding BEFORE transpose, as in the original VJP.
        dk = self._matmul(q, ds, role='dk', transpose_a=True).transpose(-1, -2)
        dq, dk, dv = self._retire(dq, dk, dv)
        dq = self.query_scale(dq.transpose(1, 2).reshape(self.tokens, qg.logical_columns), backward=True)
        return dq.reshape(1, self.tokens, qg.heads, qg.logical_dimension), dk.transpose(1, 2), dv

    def provenance(self):
        result = dict(contract=CONTRACT, reported_forward='native_BF16_probability_PV',
            saved_adjoint='actual_BF16_Q_K_V_FP32_softmax_BF16_probability',
            standalone_SDK_forward_is_NOT_this_whole_block_contract=True,
            score_dtype='torch.bfloat16', softmax_dtype='torch.float32', probability_dtype='torch.bfloat16',
            score_scale=self.scale, query_scale_operations=[list(v) for v in self.query_scale_operations],
            physical_plan=vars(self.plan).copy(), logical_head_dimension=self.query_geometry.logical_dimension,
            causal_mask='full_causal_BF16_finite_min_upper_zero_lower',
            probability_checkpoint_bytes=self.query_geometry.heads*self.tokens*self.tokens*6,
            native_matmul_builder='tt_finetune.kernels.tt_lang_compiled_batched_matmul.build_compiled_batched_matmul',
            numerical_accepted=False, lifecycle_accepted=False)
        if self.rematerialize_probabilities:
            result.update(saved_adjoint='actual_BF16_Q_K_V_with_original_probability_producer_replay',
                          probability_checkpoint_bytes=0)
        return result
