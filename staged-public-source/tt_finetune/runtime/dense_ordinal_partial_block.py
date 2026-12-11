"""Bounded original-ordinal q-plus-KV block; surrounding FP32 math is unchanged.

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


from .dense_promoted_partial_affine_block import PromotedPartialAffineBlock
from .dense_ordinal_mqa_attention import DenseOrdinalMQAAttention
from .dense_ordinal_probability_tiles import PreparedOrdinalProbability


from .dense_ordinal_source_norms import OriginalOrdinalSourceNorms


class OrdinalPartialAffineBlock(OriginalOrdinalSourceNorms, PromotedPartialAffineBlock):
    def __init__(self, projections, norms, *, tokens, query_heads, head_dimension, epsilon,
                 boundary, attention, activation, destinations=None):
        if (set(projections) != {'q', 'kv', 'o', 'up', 'down'} or set(norms) != {'input', 'post'}
                or any(type(n) is not int or n <= 0 for n in (tokens, query_heads, head_dimension))
                or tokens % 32 or head_dimension % 32
                or not isinstance(attention, DenseOrdinalMQAAttention)
                or (attention.plan.heads, attention.plan.tokens, attention.plan.dimension) != (query_heads, tokens, head_dimension)
                or not isinstance(activation, PromotedActivationExpression)
                or isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon <= 0):
            raise ValueError('promoted partial block needs represented tiled flat-MQA/affine geometry and actual FP32 activation')
        self.projections, self.norms = projections, norms
        self.tokens, self.heads, self.dimension = tokens, query_heads, head_dimension
        self.hidden = query_heads * head_dimension
        self.batch_size = attention.plan.batch_size
        self.rows = self.batch_size*tokens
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
        self.epsilon, self.boundary, self.attention = epsilon, boundary, attention
        if attention.device != self.device:
            raise ValueError('ordinal attention and projection devices differ')
        self.allowed = self.additive_mask = None
        self.activation, self.destinations = activation, destinations
        self.pending = None
        self._initialize_source_norm_ports()

    def _check(self, value):
        if (value.shape != (self.batch_size, self.tokens, self.hidden)
                or value.dtype != torch.float32 or value.device != self.device):
            raise ValueError('ordinal block requires actual B/T/H FP32 input or derivative')

    def _projection(self, role, value):
        result = self.projections[role].forward(value.reshape(self.rows, -1))
        return result.reshape(self.batch_size, self.tokens, -1)

    def _projection_backward(self, role, gradient, parameters):
        dx,*values = self.projections[role].backward(gradient.reshape(self.rows, -1))
        parameters[role] = tuple(values)
        return dx.reshape(self.batch_size, self.tokens, -1)

    @torch.no_grad()
    def forward(self, source, masks, *, save_backward=True):
        self._check(source)
        if self.pending is not None:
            raise RuntimeError('promoted partial block has unconsumed backward state')
        if set(masks) != {'probability', 'attention_output', 'mlp_output'}:
            raise ValueError('promoted partial block needs all actual stochastic coefficient inputs')
        if type(save_backward) is not bool or type(masks['probability']) is not PreparedOrdinalProbability:
            raise ValueError('ordinal block requires original bounded probability INPUT metadata')
        for role in ('attention_output', 'mlp_output'):
            mask = masks[role]
            if mask.shape != source.shape or mask.dtype != torch.float32 or mask.device != self.device:
                raise ValueError('promoted partial stochastic dtype/physical geometry differs')
        normalized, norm1 = self._norm_forward('input', source, save_backward=save_backward)
        query = self._projection('q', normalized)
        key, value = self._projection('kv', normalized).split(self.dimension, dim=-1)
        q = query.reshape(self.batch_size, self.tokens, self.heads, self.dimension).transpose(1, 2)
        q = q.reshape(self.batch_size, self.heads * self.tokens, self.dimension)
        q, key, value = self._retire(q, key, value)
        head = self.attention.forward(q.reshape(self.attention.plan.logical_shape), key, value,
            masks['probability'], save_backward=save_backward).reshape(self.batch_size, self.heads*self.tokens, self.dimension)
        head = head.reshape(self.batch_size, self.heads, self.tokens, self.dimension).transpose(1, 2).reshape_as(source)
        attention = self._projection('o', head)
        residual, = self._retire(attention * masks['attention_output'] + source)
        post, norm2 = self._norm_forward('post', residual, save_backward=save_backward)
        up = self._projection('up', post)
        activated, activation_state = self.activation.forward(up.reshape(self.rows, -1), destinations=self.destinations)
        activated, = self._retire(activated)
        down = self._projection('down', activated.reshape(self.batch_size, self.tokens, -1))
        output, = self._retire(residual + down * masks['mlp_output'])
        self.pending = dict(norm1=norm1, norm2=norm2, activation=activation_state,
            attention_generation=self.attention.generation,
            masks={role: masks[role] for role in ('attention_output', 'mlp_output')})
        return output

    @torch.no_grad()
    def backward(self, gradient):
        self._check(gradient)
        saved = self.pending
        if saved is None:
            raise RuntimeError('promoted partial backward needs actual saved state')
        parameters, masks = {}, saved['masks']
        activation = self._projection_backward('down', gradient * masks['mlp_output'], parameters)
        up = self.activation.backward(saved['activation'], activation.reshape(self.rows, -1))
        post = self._projection_backward('up', up, parameters)
        residual = self._norm_backward_with_residual('post',saved['norm2'],post,gradient)
        out = self._projection_backward('o', residual * masks['attention_output'], parameters)
        head = out.reshape(self.batch_size, self.tokens, self.heads, self.dimension).transpose(1, 2)
        head, = self._retire(head.reshape(self.batch_size, self.heads * self.tokens, self.dimension))
        dq, dk, dv = self.attention.backward(head.reshape(self.attention.plan.logical_shape),
            expected_generation=saved['attention_generation'])
        dq, dk, dv = self._retire(dq.reshape(self.batch_size, self.heads*self.tokens, self.dimension), dk, dv)
        dkv = F.pad(dv, (self.dimension, 0)) + F.pad(dk, (0, self.dimension))
        dx_kv = self._projection_backward('kv', dkv, parameters)
        dq = dq.reshape(self.batch_size, self.heads, self.tokens, self.dimension).transpose(1, 2).reshape(self.batch_size, self.tokens, self.hidden)
        # The actual joint adjoint joins KV's completed derivative, Q's
        # adapter cast, then Q's base. Do not reassociate two completed pairs.
        normalized,*values = self.projections['q'].backward(dq.reshape(self.rows, self.hidden),
            accumulated_input=dx_kv.reshape(self.rows, self.hidden))
        parameters['q'] = tuple(values)
        normalized = normalized.reshape(self.batch_size, self.tokens, self.hidden)
        result = self._norm_backward_with_residual('input',saved['norm1'],normalized,residual)
        self.pending = None
        return result, parameters

