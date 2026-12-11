"""Explicit fused-QKV layout contracts, independent of checkpoint identities.

Shapes alone cannot distinguish channel-concatenated, KV-grouped and
partitioned Q/V/K storage. Callers must provide an observed layout contract;
this module deliberately cannot infer it from a model name or fused width.
It owns only reversible packing, not projection/attention admission.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FusedQKVLayout:
    ordering: str
    query_heads: int
    kv_heads: int
    head_dimension: int
    partitions: int = 1

    def __post_init__(self):
        values = (self.query_heads, self.kv_heads, self.head_dimension, self.partitions)
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in values):
            raise ValueError('Fused QKV dimensions must be positive integers')
        if self.query_heads % self.kv_heads:
            raise ValueError('Fused QKV query heads must be divisible by KV heads')
        if self.ordering not in ('concat_qkv', 'kv_grouped_qkv', 'partitioned_qvk'):
            raise ValueError('Fused QKV storage ordering must be explicitly represented')
        if self.ordering != 'partitioned_qvk' and self.partitions != 1:
            raise ValueError('Partitions apply only to partitioned Q/V/K storage')
        if self.query_heads % self.partitions or self.kv_heads % self.partitions:
            raise ValueError('Fused QKV partitions must contain whole query and KV heads')

    @property
    def output_width(self):
        return (self.query_heads + 2 * self.kv_heads) * self.head_dimension

    def split(self, fused):
        """Return token-major Q/K/V without arithmetic or rank regrouping."""
        if fused.ndim != 3 or fused.shape[-1] != self.output_width:
            raise ValueError('Fused QKV output does not match its explicit logical geometry')
        batch, sequence, _ = fused.shape
        q, k, d = self.query_heads, self.kv_heads, self.head_dimension
        if self.ordering == 'concat_qkv':
            query, key, value = fused.split((q*d, k*d, k*d), dim=-1)
        elif self.ordering == 'kv_grouped_qkv':
            groups = q // k
            if groups == 1 and fused.device.type == 'xla' and d % 32:
                # Keep Q/K/V inside the same physical column axis. A singleton
                # role axis before the head width would be padded to 32 rows
                # for every token and head in the tiled Slice destinations.
                rows = fused.reshape(batch * sequence * k, 3 * d)
                query, key, value = rows.split(d, dim=-1)
                shape = (batch, sequence, k, d)
                return query.reshape(shape), key.reshape(shape), value.reshape(shape)
            if groups == 1 and fused.device.type == 'xla':
                from .segmented_resident_engine import building_symbolic_streamed_graph
                if building_symbolic_streamed_graph():
                    # Keep the role dimension until reshaping each result.
                    # XLA integer indexing can materialize an external gather
                    # index, while a one-wide range lowers to the original Slice.
                    blocks = fused.reshape(batch, sequence, k, 3, d)
                    shape = (batch, sequence, k, d)
                    return tuple(blocks[..., role:role+1, :].reshape(shape) for role in range(3))
            blocks = fused.reshape(batch, sequence, k, groups + 2, d)
            query = blocks[..., :groups, :].reshape(batch, sequence, q*d)
            key = blocks[..., groups, :].reshape(batch, sequence, k*d)
            value = blocks[..., groups+1, :].reshape(batch, sequence, k*d)
        else:
            blocks = fused.reshape(batch, sequence, self.partitions, -1)
            query, value, key = blocks.split((q*d//self.partitions, k*d//self.partitions,
                                             k*d//self.partitions), dim=-1)
            query = query.reshape(batch, sequence, q*d)
            key = key.reshape(batch, sequence, k*d)
            value = value.reshape(batch, sequence, k*d)
        return (query.reshape(batch, sequence, q, d), key.reshape(batch, sequence, k, d),
                value.reshape(batch, sequence, k, d))

    def join(self, query, key, value):
        """Inverse layout, also used to assemble one fused-projection dY."""
        if (query.ndim != 4 or key.ndim != 4 or value.ndim != 4
                or query.shape[:2] != key.shape[:2] or key.shape != value.shape
                or query.shape[-2:] != (self.query_heads, self.head_dimension)
                or key.shape[-2:] != (self.kv_heads, self.head_dimension)
                or query.device != key.device or query.device != value.device
                or query.dtype != key.dtype or query.dtype != value.dtype):
            raise ValueError('Q/K/V tensors do not match their saved fused layout')
        batch, sequence = query.shape[:2]
        if self.ordering == 'concat_qkv':
            return torch.cat((query.flatten(2), key.flatten(2), value.flatten(2)), dim=-1)
        if self.ordering == 'kv_grouped_qkv':
            grouped_query = query.reshape(batch, sequence, self.kv_heads, -1, self.head_dimension)
            return torch.cat((grouped_query, key.unsqueeze(-2), value.unsqueeze(-2)), dim=-2).flatten(2)
        parts = [tensor.reshape(batch, sequence, self.partitions, -1) for tensor in (query, value, key)]
        return torch.cat(parts, dim=-1).flatten(2)
