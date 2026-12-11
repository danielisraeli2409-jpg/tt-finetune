"""Bounded raw-word transport for TWO actual partial-QKV projection owners.

This owns no parameters, optimizer state, attention arithmetic or admission.
The typed, observed layout supplies the mapping; no model/config-name routing.
CPU is a word diagnostic. XLA reuses integer reader copies, never floating
concatenation/indexing on live BF16 words (including signed zero/NaN payloads).
Unrepresented native mapping resources are rejected before runtime creation.
"""
from dataclasses import dataclass

import torch

from .dense_partial_qkv import PartialQKVLayout
from .dense_projection import DenseDestinations
from tt_finetune.kernels.tt_lang_dense_column_transport import (
    compressed_transport_order, plan_dense_column_transport,
)
from tt_finetune.kernels.tt_lang_dense_pair_concat import pair_concat_geometry


@dataclass(frozen=True)
class PartialQKVWordPlan:
    layout: PartialQKVLayout
    tokens: int
    # Semantic output, actual owner, owner-local integer channel addresses.
    splits: tuple[tuple[str, str, tuple[int, ...]], ...]
    fused_role: str
    pair_roles: tuple[str, str]
    pair_columns: int
    pads: tuple[tuple[str, tuple[int, ...]], ...]
    joined_order: tuple[int, ...]

    @property
    def semantic_widths(self):
        layout = self.layout
        return dict(q=layout.query_heads*layout.head_dimension,
                    k=layout.kv_heads*layout.head_dimension,
                    v=layout.kv_heads*layout.head_dimension)


def plan_partial_qkv_words(*, layout, tokens):
    """Derive raw addresses from the reversible typed layout using CPU integers.

    No live projection/gradient values enter planning. The same native scratch
    and compact-period limits apply to the CPU diagnostic and the XLA owner.
    """
    if not isinstance(layout, PartialQKVLayout):
        raise ValueError('partial words require an observed typed layout')
    widths = dict(q=layout.query_heads*layout.head_dimension,
                  k=layout.kv_heads*layout.head_dimension,
                  v=layout.kv_heads*layout.head_dimension)
    if any(width % 32 for width in (*widths.values(), *layout.widths.values())):
        raise ValueError('partial words require tiled logical projection widths')
    offsets, labels, cursor = {}, {}, 0
    for role, width in layout.widths.items():
        offsets[role] = cursor
        labels[role] = torch.arange(cursor, cursor+width, dtype=torch.int64).reshape(1, 1, width)
        cursor += width
    splits = []
    for semantic, value in zip(('q', 'k', 'v'), layout.split(labels)):
        addresses = tuple(value.flatten().tolist())
        owners = [role for role, width in layout.widths.items()
                  if all(offsets[role] <= index < offsets[role]+width for index in addresses)]
        if len(owners) != 1:
            raise ValueError('partial semantic channels must belong to exactly one real owner')
        role = owners[0]
        order = tuple(index-offsets[role] for index in addresses)
        plan_dense_column_transport(rows=tokens, source_columns=layout.widths[role], order=order)
        compressed_transport_order(order)
        splits.append((semantic, role, order))

    fused_role, pair_roles = ('kv', ('k', 'v')) if 'kv' in layout.widths else ('qk', ('q', 'k'))
    pair_columns = max(widths[role] for role in pair_roles)
    pair_concat_geometry(rows=tokens, half_columns=pair_columns)
    pads = []
    for role in pair_roles:
        order = tuple(range(widths[role]))+(-1,)*(pair_columns-widths[role])
        plan_dense_column_transport(rows=tokens, source_columns=widths[role], order=order)
        compressed_transport_order(order)
        pads.append((role, order))

    # Padded pair addresses are disjoint; tags never undergo floating math.
    semantic_tags = {role: torch.arange(width, dtype=torch.int64).reshape(1, 1, -1)
                     for role, width in widths.items()}
    for index, role in enumerate(pair_roles):
        semantic_tags[role] += index*pair_columns
    joined_order = tuple(layout.join(*(semantic_tags[role].reshape(
        1, 1, layout.query_heads if role=='q' else layout.kv_heads, layout.head_dimension)
        for role in ('q', 'k', 'v')))[fused_role].flatten().tolist())
    plan_dense_column_transport(rows=tokens, source_columns=2*pair_columns, order=joined_order)
    compressed_transport_order(joined_order)
    return PartialQKVWordPlan(layout, tokens, tuple(splits), fused_role,
                             pair_roles, pair_columns, tuple(pads), joined_order)


class DensePartialQKVWords:
    """Token-major matrices in/out; caller retains real owner/arrival order.

    All native intermediates live in the containing layer's DPS registry, so
    its normal boundary retirement/rebinding covers them without hidden state.
    """
    def __init__(self, *, layout, tokens, device, destinations):
        self.plan = plan_partial_qkv_words(layout=layout, tokens=tokens)
        self.device = torch.device(device)
        if (self.device.type not in ('cpu', 'xla') or not isinstance(destinations, DenseDestinations)
                or destinations.device != self.device):
            raise ValueError('partial words require the containing owner destination/device identity')
        self.destinations = destinations
        self.split_programs, self.pad_programs = {}, {}
        self.pair_program = self.join_program = None
        if self.device.type == 'xla':
            from tt_finetune.kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
            from tt_finetune.kernels.tt_lang_dense_pair_concat import build_tt_lang_dense_pair_concat
            for semantic, role, order in self.plan.splits:
                if order != tuple(range(layout.widths[role])):
                    self.split_programs[semantic] = build_tt_lang_dense_column_transport(
                        rows=tokens, source_columns=layout.widths[role], order=order)
            for role, order in self.plan.pads:
                if len(order) != self.plan.semantic_widths[role]:
                    self.pad_programs[role] = build_tt_lang_dense_column_transport(
                        rows=tokens, source_columns=self.plan.semantic_widths[role], order=order)
            self.pair_program = build_tt_lang_dense_pair_concat(rows=tokens, half_columns=self.plan.pair_columns)
            if self.plan.joined_order != tuple(range(2*self.plan.pair_columns)):
                self.join_program = build_tt_lang_dense_column_transport(
                    rows=tokens, source_columns=2*self.plan.pair_columns, order=self.plan.joined_order)

    def _validate(self, value, columns):
        if (not isinstance(value, torch.Tensor) or value.shape != (self.plan.tokens, columns)
                or value.dtype != torch.bfloat16 or value.device != self.device):
            raise ValueError('partial words differ from actual B1 token/column/BF16 geometry')

    def split(self, projections, *, name):
        layout = self.plan.layout
        if not isinstance(projections, dict) or set(projections) != set(layout.widths):
            raise ValueError('partial words require exactly the two real projection results')
        for role, width in layout.widths.items():
            self._validate(projections[role], width)
        if self.device.type == 'cpu':
            values = layout.split({role: value.unsqueeze(0) for role, value in projections.items()})
            return {role: value.reshape(self.plan.tokens, -1)
                    for role, value in zip(('q', 'k', 'v'), values)}
        results = {}
        for semantic, role, order in self.plan.splits:
            value = projections[role]
            if semantic in self.split_programs:
                value = self.split_programs[semantic](value, self.destinations.buffer(
                    f'{name}.split.{semantic}', (self.plan.tokens, len(order))))
            results[semantic] = value
        return results

    def join(self, query, key, value, *, name):
        values = dict(q=query, k=key, v=value)
        layout = self.plan.layout
        for role, width in self.plan.semantic_widths.items():
            self._validate(values[role], width)
        if self.device.type == 'cpu':
            results = layout.join(*(values[role].reshape(1, self.plan.tokens,
                layout.query_heads if role=='q' else layout.kv_heads, layout.head_dimension)
                for role in ('q', 'k', 'v')))
            return {role: item.reshape(self.plan.tokens, -1) for role, item in results.items()}
        pair = []
        for role in self.plan.pair_roles:
            item = values[role]
            if role in self.pad_programs:
                item = self.pad_programs[role](item, self.destinations.buffer(
                    f'{name}.pad.{role}', (self.plan.tokens, self.plan.pair_columns)))
            pair.append(item)
        fused = self.pair_program(*pair, self.destinations.buffer(
            f'{name}.pair', (self.plan.tokens, 2*self.plan.pair_columns)))
        if self.join_program is not None:
            fused = self.join_program(fused, self.destinations.buffer(
                f'{name}.fused', (self.plan.tokens, layout.widths[self.plan.fused_role])))
        independent = 'q' if self.plan.fused_role=='kv' else 'v'
        results = {self.plan.fused_role: fused, independent: values[independent]}
        return {role: results[role] for role in layout.projection_order}
