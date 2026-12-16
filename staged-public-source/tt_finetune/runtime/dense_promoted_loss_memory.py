"""Physical FP32 causal-loss resources for the lifted-stochastic engine.

The normal logits/slice/reshape/cross-entropy/top-gradient edge has distinct
FP32 planes, not the BF16 public prefix-mask contract. Cached reshape maps
are uint32 metadata with their own retained lifetime. Attention and loss
execute serially; this module changes no numerical program or allocation.
"""
from dataclasses import dataclass

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .public_logits_loss_memory import PublicLogitsLossWorkspace


def _bytes(shape,dtype=torch.float32):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)


@dataclass(frozen=True)
class PromotedLogitsLossWorkspace(PublicLogitsLossWorkspace):
    @property
    def plane_bytes(self):
        return _bytes((self.batch_size,self.sequence_length,self.vocabulary_size))

    @property
    def persistent_bytes(self):
        # The FP32 edge does not use the BF16 prefix-mask owner. Retain only
        # its range/mapping allowances here; the eight planes are private.
        return self.arange_bytes+self.cached_mapping_bytes

    @property
    def private_bytes(self):return 8*self.plane_bytes

    def phase_reserves(self,hidden_size):
        if type(hidden_size) is not int or hidden_size<=0:
            raise ValueError('promoted loss resources require actual positive hidden width')
        rows=self.batch_size*self.sequence_length
        linear=16*rows*hidden_size+16*rows
        return dict(causal_loss=self.private_bytes+linear,
            head_projection=_bytes((self.vocabulary_size,hidden_size))+self.plane_bytes+linear)

    def provenance(self):
        return dict(contract='FP32_promoted_causal_loss_physical_planes_cached_maps_v1',
            physical_batch_size=self.batch_size,physical_sequence=self.sequence_length,
            vocabulary_size=self.vocabulary_size,logits_dtype='torch.float32',
            physical_plane_bytes=self.plane_bytes,private_plane_count=8,
            private_loss_plane_reserve_bytes=self.private_bytes,
            cached_arange_bytes=self.arange_bytes,cached_reshape_mapping_bytes=self.cached_mapping_bytes,
            reshape_mapping_workspaces=[p.provenance() for p in self.reshape_plans()],
            persistent_constant_reserve_bytes=self.persistent_bytes,
            BF16_prefix_mask_bytes=0,private_and_persistent_NOT_aliased=True,
            attention_and_loss_private_phases_MAX_not_SUM=True,
            numerical_programs_and_runtime_cache_lifetimes_UNCHANGED=True,
            estimate_NOT_measured_peak=True,complete_physical_peak='UNKNOWN')


@dataclass(frozen=True)
class PromotedTiledNLLWorkspace(PromotedLogitsLossWorkspace):
    """Owned raw logits, persistent word planes, and serial NLL row scratch."""

    CONTRACT = 'FP32_promoted_tiled_NLL_causal_word_planes_v1'

    @property
    def _row_workspace_bytes(self):
        from .promoted_fp32_nll import fp32_nll_row_tile

        rows=self.batch_size*(self.sequence_length-1)
        tile=fp32_nll_row_tile(self.vocabulary_size)
        sizes={min(tile,rows)}
        if rows%tile:sizes.add(rows%tile)
        # Three tile-shaped cached owners (gather, weights, positive).
        # Workspace/priming is reserved separately to avoid hidden alias credit.
        cache=3*sum(_bytes((count,self.vocabulary_size)) for count in sizes)
        local=8*_bytes((min(tile,rows),self.vocabulary_size))
        return cache,local

    @property
    def persistent_bytes(self):
        compact=_bytes((self.batch_size*(self.sequence_length-1),self.vocabulary_size))
        cache,_=self._row_workspace_bytes
        return compact+self.plane_bytes+cache

    def phase_reserves(self,hidden_size):
        if type(hidden_size) is not int or hidden_size<=0:
            raise ValueError('promoted tiled loss resources require actual positive hidden width')
        _,local=self._row_workspace_bytes
        rows=self.batch_size*self.sequence_length
        linear=16*rows*hidden_size+16*rows
        # One raw-logit owner remains live through the head adjoint. Keep a
        # separate full conversion reserve for its final raw gradient input.
        return dict(causal_loss=self.plane_bytes+local+linear,
            head_projection=_bytes((self.vocabulary_size,hidden_size))+2*self.plane_bytes+linear)

    def provenance(self):
        cache,local=self._row_workspace_bytes
        return dict(contract=self.CONTRACT,
            physical_batch_size=self.batch_size,physical_sequence=self.sequence_length,
            vocabulary_size=self.vocabulary_size,logits_dtype='torch.float32',
            raw_logits_bytes=self.plane_bytes,full_gradient_destination_bytes=self.plane_bytes,
            compact_assembly_destination_bytes=self.persistent_bytes-self.plane_bytes-cache,
            cached_row_workspace_bytes=cache,serial_row_workspace_reserve_bytes=local,
            no_unproved_full_plane_alias_credit=True,estimate_NOT_measured_peak=True,
            complete_physical_peak='UNKNOWN')
