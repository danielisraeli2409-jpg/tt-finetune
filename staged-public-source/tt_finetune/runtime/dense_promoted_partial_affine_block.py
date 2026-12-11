"""Distinct FP32 q-plus-fused-KV sequential affine decoder component.

Actual flattened MQA BMM geometry is retained for the full cross-head K/V
reduction, not replaced by independent per-head products and a sum. Reuses
qualified projection/norm pieces and an observed actual FP32 activation DAG.
No model names, decoder autograd or public/model acceptance from construction.
"""
import math

import torch
import torch.nn.functional as F

from .dense_promoted_activation_expression import PromotedActivationExpression
from .dense_promoted_affine_block import PromotedAffineBlock, affine_adjoint_pieces


class PromotedPartialAffineBlock(PromotedAffineBlock):
    def __init__(self, projections, norms, *, tokens, query_heads, head_dimension, epsilon,
                 matmul, boundary, allowed, additive_mask, activation, destinations=None):
        if (set(projections) != {'q', 'kv', 'o', 'up', 'down'} or set(norms) != {'input', 'post'}
                or any(type(n) is not int or n <= 0 for n in (tokens, query_heads, head_dimension))
                or tokens % 32 or head_dimension % 32
                or allowed.shape != (1, 1, tokens, tokens) or allowed.dtype != torch.bool
                or additive_mask.shape != allowed.shape or additive_mask.dtype != torch.bfloat16
                or not isinstance(activation, PromotedActivationExpression)
                or isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon <= 0):
            raise ValueError('promoted partial block needs represented B1 tiled flat-MQA/affine geometry and actual FP32 activation')
        self.projections, self.norms = projections, norms
        self.tokens, self.heads, self.dimension = tokens, query_heads, head_dimension
        self.hidden = query_heads * head_dimension
        expected = {'q': (self.hidden, self.hidden), 'kv': (self.hidden, 2 * head_dimension),
            'o': (self.hidden, self.hidden)}
        if any((projections[r].inputs, projections[r].outputs) != shape for r, shape in expected.items()):
            raise ValueError('promoted partial projection geometry differs from actual q-plus-KV layout')
        if (projections['up'].inputs != self.hidden or projections['down'].outputs != self.hidden
                or projections['up'].outputs != projections['down'].inputs):
            raise ValueError('promoted partial ordinary MLP geometry differs')
        self.device = projections['q'].device
        if any(p.device != self.device for p in projections.values()):
            raise ValueError('promoted partial projections must share one device')
        self.epsilon, self.matmul, self.boundary = epsilon, matmul, boundary
        self.allowed, self.additive_mask = allowed, additive_mask
        self.activation, self.destinations = activation, destinations
        self.pending = None

    @torch.no_grad()
    def forward(self, source, masks):
        self._check(source)
        if self.pending is not None:
            raise RuntimeError('promoted partial block has unconsumed backward state')
        if set(masks) != {'probability', 'attention_output', 'mlp_output'}:
            raise ValueError('promoted partial block needs all actual stochastic coefficient inputs')
        for role, mask in masks.items():
            shape = (1, self.heads, self.tokens, self.tokens) if role == 'probability' else source.shape
            if mask.shape != shape or mask.dtype != torch.float32 or mask.device != self.device:
                raise ValueError('promoted partial stochastic dtype/physical geometry differs')
        normalized, norm1 = self._norm_forward('input', source)
        query = self._projection('q', normalized)
        key, value = self._projection('kv', normalized).split(self.dimension, dim=-1)
        q = query.reshape(1, self.tokens, self.heads, self.dimension).transpose(1, 2)
        q = q.reshape(1, self.heads * self.tokens, self.dimension)
        q, key, value = self._retire(q, key, value)
        scores = self.matmul(q, key, role='qk', transpose_b=True)
        scores = scores.reshape(1, self.heads, self.tokens, self.tokens) / math.sqrt(self.dimension)
        scores = torch.where(self.allowed, scores, torch.finfo(torch.float32).min) + self.additive_mask.float()
        probability = torch.softmax(scores, dim=-1)
        dropped = probability * masks['probability']
        probability, dropped = self._retire(probability, dropped)
        flat_probability = dropped.reshape(1, self.heads * self.tokens, self.tokens)
        head = self.matmul(flat_probability, value, role='pv')
        head = head.reshape(1, self.heads, self.tokens, self.dimension).transpose(1, 2).reshape_as(source)
        attention = self._projection('o', head)
        residual, = self._retire(attention * masks['attention_output'] + source)
        post, norm2 = self._norm_forward('post', residual)
        up = self._projection('up', post)
        activated, activation_state = self.activation.forward(up.reshape(self.tokens, -1), destinations=self.destinations)
        activated, = self._retire(activated)
        down = self._projection('down', activated.reshape(1, self.tokens, -1))
        output, = self._retire(residual + down * masks['mlp_output'])
        self.pending = dict(norm1=norm1, norm2=norm2, q=q, k=key, v=value,
            probability=probability, dropped=dropped, activation=activation_state, masks=dict(masks))
        return output

    @torch.no_grad()
    def backward(self, gradient):
        self._check(gradient)
        saved = self.pending
        if saved is None:
            raise RuntimeError('promoted partial backward needs actual saved state')
        parameters, masks = {}, saved['masks']
        activation = self._projection_backward('down', gradient * masks['mlp_output'], parameters)
        up = self.activation.backward(saved['activation'], activation.reshape(self.tokens, -1))
        post = self._projection_backward('up', up, parameters)
        centered, mean = affine_adjoint_pieces(saved['norm2'], post, self.norms['post'][0])
        residual, = self._retire((gradient + centered) + mean)
        out = self._projection_backward('o', residual * masks['attention_output'], parameters)
        head = out.reshape(1, self.tokens, self.heads, self.dimension).transpose(1, 2)
        head, = self._retire(head.reshape(1, self.heads * self.tokens, self.dimension))
        flat_probability = saved['dropped'].reshape(1, self.heads * self.tokens, self.tokens)
        dv = self.matmul(flat_probability, head, role='dv', transpose_a=True)
        dp = self.matmul(head, saved['v'], role='dp', transpose_b=True)
        dp = dp.reshape(1, self.heads, self.tokens, self.tokens) * masks['probability']
        ds = torch.ops.aten._softmax_backward_data.default(dp, saved['probability'], -1, torch.float32)
        ds = torch.where(self.allowed, ds, 0.) / math.sqrt(self.dimension)
        ds, = self._retire(ds.reshape(1, self.heads * self.tokens, self.tokens))
        # Literal original query.T @ dScore, THEN transpose into key layout.
        dk = self.matmul(saved['q'], ds, role='dk', transpose_a=True).transpose(-1, -2)
        dq = self.matmul(ds, saved['k'], role='dq')
        dq, dk, dv = self._retire(dq, dk, dv)
        dkv = F.pad(dv, (self.dimension, 0)) + F.pad(dk, (0, self.dimension))
        dx_kv = self._projection_backward('kv', dkv, parameters)
        dq = dq.reshape(1, self.heads, self.tokens, self.dimension).transpose(1, 2).reshape(1, self.tokens, self.hidden)
        # The actual joint adjoint joins KV's completed derivative, Q's
        # adapter cast, then Q's base. Do not reassociate two completed pairs.
        normalized,*values = self.projections['q'].backward(dq.reshape(self.tokens, self.hidden),
            accumulated_input=dx_kv.reshape(self.tokens, self.hidden))
        parameters['q'] = tuple(values)
        normalized = normalized.reshape(1, self.tokens, self.hidden)
        centered, mean = affine_adjoint_pieces(saved['norm1'], normalized, self.norms['input'][0])
        result, = self._retire((residual + centered) + mean)
        self.pending = None
        return result, parameters
