"""Distinct logical80/physical96 affine/SwiGLU owner; NOT model acceptance.

Preserve SDK-BF16 reported/recomputed projection inputs, BF16 partial position,
separate FP32 probability/adjoint and the existing original resident core.
Padding is word transport, not the attention scale or Pythia's P@V replay.
"""
import math

import torch

from tt_finetune.runtime.dense_affine_gated_replay import DenseAffineGatedAttention
from tt_finetune.runtime.dense_head_attention import DenseLogicalHeadAttention
from tt_finetune.runtime.dense_compiled_attention import build_compiled_mha_backward
from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability

PADDED_AFFINE_GATED_CONTRACT = 'affine_gated_subtile_logical80_physical96_sdk_replay_v1'


def padded_affine_gated_geometry_matches(query, key, *, tokens, scale):
    """Represented construction only; never a model/family accuracy claim."""
    return (type(tokens) is int and tokens == 128 and query.heads == key.heads
        and query.logical_dimension == key.logical_dimension == 80
        and query.physical_dimension == key.physical_dimension == 96
        and scale == query.attention_scale == key.attention_scale)


class DenseAffineGatedPaddedAttention(DenseAffineGatedAttention):
    """Separate padded class; do not loosen the old aligned D64 constructor."""
    def __init__(self, **kwargs):
        DenseLogicalHeadAttention.__init__(self, **kwargs)
        qg, kg = self.query_geometry, self.kv_geometry
        from tt_finetune.runtime.dense_position import FullWidthPartialRope
        if (self.device.type != 'xla'
                or not padded_affine_gated_geometry_matches(qg, kg, tokens=self.tokens, scale=self.scale)
                or self.query_scale_operations or self.query_position is None or self.key_position is None
                or any(type(p.rope) is not FullWidthPartialRope
                    or not 0 < p.rope.rotary_dimension < 32 or p.rope.rotary_dimension % 2
                    for p in (self.query_position, self.key_position))):
            raise ValueError('padded affine gated replay requires explicit logical80/physical96 BF16 partial-position MHA/S128')
        self.root_scale = math.sqrt(self.scale)
        self.loss_forward_scale = self.scale
        self.loss_forward_contract = 'distinct_sdk_BF16_subtile_causal_forward'
        self.replay_position_contract = 'distinct_BF16_subtile_heads_before_FP32_SDPA'
        self.descriptor_changes = []
        self.probability_owner = build_compiled_probability(heads=qg.heads,
            tokens=self.tokens, head_dimension=qg.physical_dimension)
        self.backward_owner = build_compiled_mha_backward(heads=qg.heads,
            tokens=self.tokens, dimension=qg.physical_dimension, destinations=self.destinations,
            prefix='affine_gated_subtile.adjoint_wave', root_scale=self.root_scale)
        allowed = torch.arange(self.tokens)[:, None] >= torch.arange(self.tokens)[None, :]
        self.causal_mask = torch.where(allowed, torch.tensor(0.), torch.tensor(float('-inf'))).reshape(1, 1, 128, 128).to(self.device)
        self.forward_calls = self.backward_calls = 0

    @torch.no_grad()
    def forward_replay(self, context, query, key, value, scale):
        qg, kg = self.query_geometry, self.kv_geometry
        if (query.shape != (1, 128, qg.heads, qg.logical_dimension)
                or key.shape != (1, 128, kg.heads, kg.logical_dimension)
                or value.shape != (1, kg.heads, 128, kg.logical_dimension) or scale != self.scale
                or any(t.dtype != torch.bfloat16 or t.device != self.device for t in (query, key, value))):
            raise ValueError('padded affine gated replay changed the logical BF16 QKV ABI')
        q = self.query_position.forward(query.reshape(128, qg.logical_columns), name='q')
        k = self.key_position.forward(key.reshape(128, kg.logical_columns), name='k')
        v = self._heads(value.transpose(1, 2).reshape(128, kg.logical_columns), self.kv_transport, 'v')
        qs, ks = q.float() * self.root_scale, k.float() * self.root_scale
        import tt_torch.custom_ops
        result = torch.ops.tt.scaled_dot_product_attention(q, k, v, None, True, self.loss_forward_scale)
        probability = self.probability_owner(qs, ks, self.causal_mask,
            self.destinations.buffer('original_contract.probability', (1, qg.heads, 128, 128), torch.float32))
        context.save_for_backward(qs, ks, v, probability)
        self.forward_calls += 1
        logical = self._matrix(result, self.query_transport, 'replay_output')
        return logical.reshape(1, 128, qg.heads, qg.logical_dimension).transpose(1, 2)

    def provenance(self):
        result = super().provenance()
        result.update(physical_head_contract=PADDED_AFFINE_GATED_CONTRACT,
            logical_head_dimension=self.query_geometry.logical_dimension,
            physical_head_dimension=self.query_geometry.physical_dimension,
            logical_score_scale=self.scale, reported_forward_scale=self.loss_forward_scale,
            padding_is_word_transport_not_scale_or_mathematical_channels=True,
            padded_geometry_construction_NOT_model_accuracy_acceptance=True)
        return result


def affine_gated_attention_owner_class(logical_dimension):
    """Select only represented geometry; preserve the exact old D64 class."""
    if type(logical_dimension) is not int:
        raise ValueError('affine gated head dimension must be an actual integer')
    if logical_dimension == 64:
        return DenseAffineGatedAttention
    if logical_dimension == 80:
        return DenseAffineGatedPaddedAttention
    raise ValueError('affine gated head geometry has no represented owner')
