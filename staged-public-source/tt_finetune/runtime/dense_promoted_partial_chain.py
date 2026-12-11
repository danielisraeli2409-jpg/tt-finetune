"""Typed partial-QKV chain reusing the common packed/frozen/bucket lifetimes."""
import torch

from .dense_promoted_chain import PromotedLayerChain
from .dense_promoted_partial_affine_block import PromotedPartialAffineBlock


class PromotedPartialLayerChain(PromotedLayerChain):
    projection_roles = ('q', 'kv', 'o', 'mlp_up', 'mlp_down')

    def _build_block(self, projections, norms, *, tokens, index, destinations, descriptor):
        return PromotedPartialAffineBlock(projections, norms, tokens=tokens,
            query_heads=descriptor.attention_heads, head_dimension=descriptor.head_dimension,
            epsilon=self.packed.canonical.layers[index].input_norm.epsilon,
            matmul=self._matmul(destinations), boundary=self._boundary,
            allowed=self.allowed, additive_mask=self.additive,
            activation=self.profile.activation_plans[index], destinations=destinations)

    def _matmul(self, destinations):
        from tt_finetune.kernels.tt_lang_compiled_3d_matmul import build_compiled_3d_matmul, matmul_3d_shape
        def multiply(left, right, *, role, transpose_a=False, transpose_b=False):
            shape = matmul_3d_shape(tuple(left.shape), tuple(right.shape),
                transpose_a=transpose_a, transpose_b=transpose_b)
            operation = build_compiled_3d_matmul(lhs_shape=tuple(left.shape), rhs_shape=tuple(right.shape),
                dtype=torch.float32, transpose_a=transpose_a, transpose_b=transpose_b)
            self.owner_ids.add(operation._tt_lang_operation_entry.operation_id)
            return self._boundary((operation(left, right,
                destinations.buffer('attention.' + role, shape, torch.float32)),))[0]
        return multiply
