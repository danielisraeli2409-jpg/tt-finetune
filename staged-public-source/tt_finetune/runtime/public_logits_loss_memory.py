"""Owned BF16 public-logits loss constants and serial working-memory estimate.

TTNN cached reshape maps are uint32 metadata retained by workload descriptors.
They are separate from the cached prefix mask and the private BF16 loss planes.
No loss/gradient arithmetic, compiler options or cache lifetime is changed here.
"""
from dataclasses import dataclass
from functools import cached_property

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .tiled_reshape_memory import TiledReshapeMappingPlan


def _bytes(shape,dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)


@dataclass(frozen=True)
class PublicLogitsLossWorkspace:
    batch_size:int
    sequence_length:int
    vocabulary_size:int

    def __post_init__(self):
        if (any(type(n) is not int or n<=0 for n in
                (self.batch_size,self.sequence_length,self.vocabulary_size))
                or self.sequence_length%32):
            raise ValueError('public logits memory needs positive actual batch/vocabulary and tiled physical sequence')

    @property
    def plane_bytes(self):
        return _bytes((self.batch_size,self.sequence_length,self.vocabulary_size))

    @property
    def private_loss_plane_reserve_bytes(self):
        return 7 * self.plane_bytes

    @cached_property
    def _reshape_plans(self):
        b,s,v=self.batch_size,self.sequence_length,self.vocabulary_size
        batched,flat=(b,s-1,v),(1,b*(s-1),v)
        return (TiledReshapeMappingPlan(batched,flat),TiledReshapeMappingPlan(flat,batched))

    def reshape_plans(self):return self._reshape_plans

    @property
    def arange_bytes(self):return _bytes((1,self.vocabulary_size),torch.int32)

    @property
    def cached_mapping_bytes(self):return sum(p.physical_bytes for p in self.reshape_plans())

    @property
    def persistent_bytes(self):return self.plane_bytes+self.arange_bytes+self.cached_mapping_bytes

    def provenance(self):
        return dict(contract='BF16_public_logits_cached_mask_arange_reshape_mapping_v1',
            physical_batch_size=self.batch_size,physical_sequence=self.sequence_length,
            vocabulary_size=self.vocabulary_size,cached_prefix_mask_bytes=self.plane_bytes,
            cached_arange_bytes=self.arange_bytes,cached_reshape_mapping_bytes=self.cached_mapping_bytes,
            reshape_mapping_workspaces=[p.provenance() for p in self.reshape_plans()],
            persistent_constant_reserve_bytes=self.persistent_bytes,
            private_loss_plane_reserve_bytes=self.private_loss_plane_reserve_bytes,
            private_planes_are_serial_phase_NOT_all_layer_storage=True,
            constant_and_private_buffers_NOT_aliased=True,
            numerical_programs_and_runtime_cache_lifetimes_UNCHANGED=True,
            complete_physical_peak='UNKNOWN',estimate_NOT_measured_peak=True)
