"""Observed promoted-RoPE/raw-2D handoff around the EXISTING streamed SDPA.

This is a new projection/position boundary, not a new attention algorithm.
The original post-position Q/K and V matrix words are the saved native ABI.
No independently materialized 4D aliases or fabricated identity tables.
"""
import torch

from .dense_head_attention import DenseLogicalHeadAttention
from .dense_head_geometry import DenseHeadGeometry
from .dense_promoted_split_position import DensePromotedRowPosition, PromotedSplitPositionContract
from .dense_row_head_position import DenseRowHeadPosition
from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan


class DensePromotedHeadAttention(DenseLogicalHeadAttention):
    def __init__(self, *, query_heads, kv_heads, dimension, tokens, device, destinations,
                 cosine, sine, position_contract, execution_contract):
        execution_contract.requires_streamed_sdpa()
        if (type(position_contract) is not PromotedSplitPositionContract
                or position_contract.head_dimension != dimension or execution_contract.query_scale_operations
                or dict(execution_contract.position_provenance) != position_contract.provenance()
                or dimension % 32):
            raise ValueError('promoted head owner needs actual full position/SDPA boundaries, not reordered query phases')
        self.device, self.destinations = torch.device(device), destinations
        self.tokens, self.scale = tokens, execution_contract.score_scale
        self.statistics_precision = 'fp32-scratch-adjoint-v2' if self.device.type == 'xla' else 'sdk'
        self.query_geometry = DenseHeadGeometry.tiled(heads=query_heads, logical_dimension=dimension)
        self.kv_geometry = DenseHeadGeometry.tiled(heads=kv_heads, logical_dimension=dimension)
        self.plan = ExplicitScaleSDPAPlan(1, query_heads, kv_heads, tokens, dimension, self.scale)
        common = dict(tokens=tokens, dimension=dimension, device=device, destinations=destinations)
        self.query_position = DensePromotedRowPosition(heads=query_heads, cosine=cosine, sine=sine,
            contract=position_contract, prefix='promoted.head.q', **common)
        self.key_position = DensePromotedRowPosition(heads=kv_heads, cosine=cosine, sine=sine,
            contract=position_contract, prefix='promoted.head.k', **common)
        self.value_transport = DenseRowHeadPosition(heads=kv_heads, prefix='promoted.head.v', **common)

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        qg, kg, plan = self.query_geometry, self.kv_geometry, self.plan
        if (query.shape != (1, self.tokens, qg.heads, qg.logical_dimension)
                or key.shape != (1, self.tokens, kg.heads, kg.logical_dimension)
                or value.shape != (1, kg.heads, self.tokens, kg.logical_dimension) or scale != self.scale
                or any(v.dtype != torch.bfloat16 or v.device != self.device for v in (query, key, value))):
            raise ValueError('promoted head forward differs from actual full separate projection geometry')
        q = self.query_position.forward(query.reshape(self.tokens, qg.logical_columns), name='q')
        k = self.key_position.forward(key.reshape(self.tokens, kg.logical_columns), name='k')
        v = self.value_transport.pack(value.transpose(1, 2).reshape(self.tokens, kg.logical_columns), name='v')
        if self.device.type == 'xla':
            from .segmented_resident_engine import _device_data_leaves
            from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import build_tt_lang_explicit_scale_sdpa
            q, k, v = _device_data_leaves((q, k, v), allow_materialized_aliases=True)
            function = build_tt_lang_explicit_scale_sdpa(plan, statistics_precision=self.statistics_precision)
            output, stats = function(q, k, v,
                self.destinations.buffer('promoted.sdpa.output', plan.q_shape),
                self.destinations.buffer('promoted.sdpa.lse', plan.stats_shape, torch.float32))
            context.save_for_backward(q, k, v, output, stats)
        else:
            output = torch.nn.functional.scaled_dot_product_attention(
                q.reshape(1, qg.heads, self.tokens, qg.logical_dimension),
                k.reshape(1, kg.heads, self.tokens, kg.logical_dimension),
                v.reshape(1, kg.heads, self.tokens, kg.logical_dimension),
                is_causal=True, scale=self.scale, enable_gqa=qg.heads != kg.heads).reshape(plan.q_shape)
            context.save_for_backward(q, k, v)
        matrix = self.query_position.unpack(output, name='output')
        return matrix.reshape(1, self.tokens, qg.heads, qg.logical_dimension).transpose(1, 2)

    @torch.no_grad()
    def backward(self, context, gradient):
        qg, kg, plan = self.query_geometry, self.kv_geometry, self.plan
        if (gradient.shape != (1, qg.heads, self.tokens, qg.logical_dimension)
                or gradient.dtype != torch.bfloat16 or gradient.device != self.device
                or len(context.saved_tensors) != (5 if self.device.type == 'xla' else 3)):
            raise ValueError('promoted head backward needs its unchanged raw-row attention checkpoint')
        q, k, v = context.saved_tensors[:3]
        dy = self.query_position.pack(gradient.transpose(1, 2).reshape(self.tokens, qg.logical_columns), name='dy')
        if self.device.type == 'xla':
            from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import build_tt_lang_explicit_scale_sdpa
            output, stats = context.saved_tensors[3:]
            function = build_tt_lang_explicit_scale_sdpa(plan, backward=True, statistics_precision=self.statistics_precision)
            dq, dk, dv = function(dy, q, k, v, output, stats,
                self.destinations.buffer('promoted.sdpa.dq', plan.q_shape),
                self.destinations.buffer('promoted.sdpa.dk', plan.kv_shape),
                self.destinations.buffer('promoted.sdpa.dv', plan.kv_shape))
        else:
            from tt_finetune.kernels.streamed_causal_attention import streamed_causal_attention_backward_reference
            dq, dk, dv = streamed_causal_attention_backward_reference(
                q.reshape(1, qg.heads, self.tokens, qg.logical_dimension),
                k.reshape(1, kg.heads, self.tokens, kg.logical_dimension),
                v.reshape(1, kg.heads, self.tokens, kg.logical_dimension),
                dy.reshape(1, qg.heads, self.tokens, qg.logical_dimension), scale=self.scale)
            dq, dk, dv = dq.reshape(plan.q_shape), dk.reshape(plan.kv_shape), dv.reshape(plan.kv_shape)
        qm = self.query_position.backward(dq, name='dq')
        km = self.key_position.backward(dk, name='dk')
        vm = self.value_transport.unpack(dv, name='dv')
        return (qm.reshape(1, self.tokens, qg.heads, qg.logical_dimension),
                km.reshape(1, self.tokens, kg.heads, kg.logical_dimension),
                vm.reshape(1, self.tokens, kg.heads, kg.logical_dimension).transpose(1, 2))
