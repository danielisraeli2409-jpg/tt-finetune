"""Device operand transport for the versioned streamed stack ABI.

This is not an executor or an admission rule. Existing native projection and
normalization owners consume the matrices materialized here. Frozen operands
are loaded once; mutable operands must be refreshed from the current canonical
packed optimizer state before each forward. No attention score/mask is allocated.
"""
from __future__ import annotations

import torch

from .packed_state import PackedTransformerStack
from tt_finetune.kernels.tt_lang_arena_page_copy import build_tt_lang_linear_packed_page_copy


def upload_streamed_seed(device, shape, dtype, prefix):
    seed = torch.zeros(shape, dtype=dtype)
    if prefix:
        seed.reshape(-1)[:len(prefix)] = torch.tensor(prefix, dtype=dtype)
    return seed.to(device)


class StreamedLayerOperands:
    def __init__(self, packed: PackedTransformerStack, *, layer: int, device,
                 shared_frozen=None, seed_namespace: int = 0, seed_input=None):
        if packed.abi_version != "streamed_v2":
            raise ValueError("streamed operands require streamed_v2 packed state")
        if not 0 <= layer < packed.shape.layers:
            raise ValueError("streamed operand layer index is out of range")
        if not packed.frozen_slot_names or not packed.block_template:
            raise ValueError("streamed operands require frozen state")
        self.device = torch.device(device)
        self.layer = layer
        if not 0 <= seed_namespace < 2**17:
            raise ValueError("streamed seed namespace is out of range")
        self.seed_namespace = seed_namespace
        self._seed_input = seed_input
        self._seed_index = 0
        self.frozen_shapes = {
            name: tuple(tensor.shape) for name,tensor in
            zip(packed.frozen_slot_names, packed.block_template, strict=True)
        }
        self.frozen_offsets = dict(zip(
            packed.frozen_slot_names, packed.block_page_offsets[layer], strict=True))
        regions = [region for region in packed.regions if region.layer == layer]
        self.trainable_shapes = {region.short_name: region.physical_shape for region in regions}
        self.trainable_offsets = {region.short_name: region.page_offset for region in regions}
        if shared_frozen is None:
            self.frozen = self._allocate(self.frozen_shapes, scope="frozen")
        else:
            if set(shared_frozen) != set(self.frozen_shapes) or any(
                tuple(shared_frozen[name].shape) != shape or
                shared_frozen[name].dtype != torch.bfloat16 or
                shared_frozen[name].device != self.device
                for name,shape in self.frozen_shapes.items()
            ):
                raise ValueError("shared frozen operands do not match this layer")
            # Immutable device storage is shared, but each chain owns its
            # dictionary of materialized handles. No frozen upload or copy.
            self.frozen = dict(shared_frozen)
            self._seed_index = len(self.frozen_shapes)
        self.trainable = self._allocate(self.trainable_shapes, scope="trainable")
        self._frozen_loaded = shared_frozen is not None
        self._trainables_loaded = False
        self.trainable_generation = 0

    def _allocate(self, shapes, *, scope):
        outputs = {}
        for name,shape in shapes.items():
            # DPS destinations with identical lazy zero expressions can alias
            # after XLA CSE. Seed distinct host-backed device-data operands,
            # as the existing resident owner does. These markers are entirely
            # overwritten by the copy; they never enter training arithmetic.
            self._seed_index += 1
            marker = (self.seed_namespace << 32) | (self.layer * 64 + self._seed_index)
            prefix = tuple(((marker >> (7 * digit)) & 127) / 128 for digit in range(8))
            if self._seed_input is None:
                outputs[name] = upload_streamed_seed(self.device, shape, torch.bfloat16, prefix)
            else:
                outputs[name] = self._seed_input(f"{scope}.{name}", shape, torch.bfloat16, prefix)
        return outputs

    def _copy(self, pages, outputs, offsets, shapes):
        if (pages.ndim != 2 or pages.shape[1] != 32 or pages.shape[0] % 32
                or pages.dtype != torch.bfloat16 or pages.device != self.device):
            raise ValueError("streamed operands require BF16 packed pages on the owner device")
        for name,shape in shapes.items():
            rows,columns = shape
            if (offsets[name]+rows*columns//1024)*32 > pages.shape[0]:
                raise ValueError("streamed operand exceeds packed source bounds")
        for name,shape in shapes.items():
            rows,columns = shape
            outputs[name] = build_tt_lang_linear_packed_page_copy(
                rows=rows, columns=columns, source_page_offset=offsets[name]
            )(pages,outputs[name])
        return outputs

    def load_frozen(self, pages):
        if self._frozen_loaded:
            raise RuntimeError("frozen operands already loaded; create a new owner for new frozen state")
        result = self._copy(pages,self.frozen,self.frozen_offsets,self.frozen_shapes)
        self._frozen_loaded = True
        return result

    def refresh_trainables(self, current_parameter_pages):
        """Consume current device state, never the original host snapshot."""
        result = self._copy(current_parameter_pages,self.trainable,
                            self.trainable_offsets,self.trainable_shapes)
        self._trainables_loaded = True
        self.trainable_generation += 1
        return result
