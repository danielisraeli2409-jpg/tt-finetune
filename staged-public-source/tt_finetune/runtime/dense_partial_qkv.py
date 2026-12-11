"""Reversible storage for two REAL partially fused attention projections.

This is transport, not attention arithmetic or native admission. A fused KV/QK
projection keeps one weight and one LoRA A/B pair; splitting its output must
never manufacture independent K/V or Q/K adapters. Layout and call order are
observed from the actual consumer, not inferred from checkpoint identities.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PartialQKVLayout:
    ordering: str
    query_heads: int
    kv_heads: int
    head_dimension: int
    projection_order: tuple[str, str]

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in
               (self.query_heads, self.kv_heads, self.head_dimension)):
            raise ValueError('Partial QKV dimensions must be positive integers')
        if self.query_heads % self.kv_heads:
            raise ValueError('Partial QKV query heads must be divisible by KV heads')
        kv = ('concat_kv', 'concat_vk', 'head_interleaved_kv', 'head_interleaved_vk')
        qk = ('concat_qk', 'concat_kq', 'kv_grouped_qk', 'kv_grouped_kq')
        if self.ordering not in (*kv, *qk):
            raise ValueError('Partial QKV storage ordering must be explicitly represented')
        roles = {'q', 'kv'} if self.ordering in kv else {'qk', 'v'}
        if (not isinstance(self.projection_order, tuple) or len(self.projection_order) != 2
                or set(self.projection_order) != roles):
            raise ValueError('Partial QKV needs both actual projection roles and call order')

    @property
    def widths(self):
        q, k, d = self.query_heads, self.kv_heads, self.head_dimension
        return ({'q': q*d, 'kv': 2*k*d} if 'kv' in self.projection_order
                else {'qk': (q+k)*d, 'v': k*d})

    def split(self, projections):
        """Two token-major projection results -> token-major Q/K/V; no math."""
        if not isinstance(projections, dict) or set(projections) != set(self.widths):
            raise ValueError('Partial QKV requires exactly its two real projection results')
        values = tuple(projections[role] for role in self.projection_order)
        if (any(not isinstance(value, torch.Tensor) or value.ndim != 3 for value in values)
                or values[0].shape[:2] != values[1].shape[:2]
                or values[0].device != values[1].device or values[0].dtype != values[1].dtype
                or any(projections[role].shape[-1] != width for role, width in self.widths.items())):
            raise ValueError('Partial projection results differ from their saved geometry')
        batch, tokens = values[0].shape[:2]
        q, k, d = self.query_heads, self.kv_heads, self.head_dimension
        if 'kv' in projections:
            query = projections['q'].reshape(batch, tokens, q, d)
            fused = projections['kv']
            if self.ordering.startswith('concat_'):
                first, second = fused.split(k*d, dim=-1)
                first, second = (value.reshape(batch, tokens, k, d) for value in (first, second))
            else:
                first, second = fused.reshape(batch, tokens, k, 2, d).unbind(-2)
            key, value = (first, second) if self.ordering.endswith('_kv') else (second, first)
        else:
            value = projections['v'].reshape(batch, tokens, k, d)
            fused = projections['qk']
            if self.ordering.startswith('concat_'):
                widths = (q*d, k*d) if self.ordering.endswith('_qk') else (k*d, q*d)
                first, second = fused.split(widths, dim=-1)
                query, key = (first, second) if self.ordering.endswith('_qk') else (second, first)
            else:
                groups = q//k
                blocks = fused.reshape(batch, tokens, k, groups+1, d)
                if self.ordering.endswith('_qk'):
                    query, key = blocks[..., :groups, :], blocks[..., groups, :]
                else:
                    key, query = blocks[..., 0, :], blocks[..., 1:, :]
            query, key = query.reshape(batch, tokens, q, d), key.reshape(batch, tokens, k, d)
        return query, key, value

    def join(self, query, key, value):
        """Assemble dY for the TWO original owners, without arithmetic/reduction."""
        if (any(not isinstance(item, torch.Tensor) or item.ndim != 4 for item in (query, key, value))
                or query.shape[:2] != key.shape[:2] or key.shape != value.shape
                or query.shape[-2:] != (self.query_heads, self.head_dimension)
                or key.shape[-2:] != (self.kv_heads, self.head_dimension)
                or query.device != key.device or query.device != value.device
                or query.dtype != key.dtype or query.dtype != value.dtype):
            raise ValueError('Partial Q/K/V differ from their saved logical geometry')
        batch, tokens = query.shape[:2]
        if 'kv' in self.projection_order:
            first, second = (key, value) if self.ordering.endswith('_kv') else (value, key)
            fused = (torch.cat((first.flatten(2), second.flatten(2)), dim=-1)
                     if self.ordering.startswith('concat_')
                     else torch.stack((first, second), dim=-2).flatten(2))
            results = {'q': query.flatten(2), 'kv': fused}
        else:
            if self.ordering.startswith('concat_'):
                parts = (query, key) if self.ordering.endswith('_qk') else (key, query)
                fused = torch.cat(tuple(item.flatten(2) for item in parts), dim=-1)
            else:
                grouped = query.reshape(batch, tokens, self.kv_heads, -1, self.head_dimension)
                parts = (grouped, key.unsqueeze(-2)) if self.ordering.endswith('_qk') else (key.unsqueeze(-2), grouped)
                fused = torch.cat(parts, dim=-2).flatten(2)
            results = {'qk': fused, 'v': value.flatten(2)}
        return {role: results[role] for role in self.projection_order}
