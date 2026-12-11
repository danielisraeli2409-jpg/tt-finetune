"""Explicit roots for the typed softcap output transaction, not measured fit.

This is a distinct output ledger. It does not borrow an RMS head's private
bound or change the legacy CE allowance. The containing engine must reserve
frozen weights/head layouts, decoder checkpoints, packed state and updates.
"""
from dataclasses import dataclass

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .public_bf16_nll_storage import PublicBF16NLLGeometry, BOUNDED_REPLAY_ROW_TILE
from .dense_softcap_output_storage import POLICY, MEMORY_CONTRACT


def _bytes(shape, dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape), dtype, bank_count=8, alignment_bytes=64)


@dataclass(frozen=True)
class SoftcapReplayLossWorkspace:
    geometry: PublicBF16NLLGeometry
    hidden_width: int
    adjoint_row_tile: int = BOUNDED_REPLAY_ROW_TILE

    def __post_init__(self):
        if (type(self.geometry) is not PublicBF16NLLGeometry or self.geometry.sequence_length % 32
                or self.geometry.vocabulary_size % 32
                or type(self.hidden_width) is not int or self.hidden_width <= 0 or self.hidden_width % 32
                or type(self.adjoint_row_tile) is not int or not 32 <= self.adjoint_row_tile <= BOUNDED_REPLAY_ROW_TILE
                or self.adjoint_row_tile % 32):
            raise ValueError('typed softcap output storage needs its actual tiled BF16 physical geometry')

    @property
    def plane_bytes(self):
        return max(_bytes(self.geometry.shape), _bytes(self.geometry.reduced_shape))

    @property
    def loss_tile_bytes(self):
        return _bytes((min(BOUNDED_REPLAY_ROW_TILE, self.geometry.rows), self.geometry.vocabulary_size))

    @property
    def adjoint_tile_bytes(self):
        g = self.geometry
        return _bytes((min(self.adjoint_row_tile, g.batch_size*g.sequence_length), g.vocabulary_size))

    @property
    def metadata_bytes(self):
        g = self.geometry
        return 8*_bytes((((g.rows+31)//32)*32, 32), torch.int32) + 16*g.rows

    @property
    def norm_private_bytes(self):
        # Keep the containing profile's conservative actual final-norm width
        # bound, including the separate raw FP32 edge and row reductions.
        rows = self.geometry.batch_size*self.geometry.sequence_length
        return 12*_bytes((rows, self.hidden_width), torch.float32) + 4*_bytes((rows, 1), torch.float32)

    @property
    def frozen_head_layout_bytes(self):
        # Disabling the unused uploaded transpose does not prove that backend
        # matmul transposes/layouts disappear. Reserve another full weight.
        return _bytes((self.hidden_width, self.geometry.vocabulary_size))

    @property
    def phase_bytes(self):
        p, t, a, m, n = (self.plane_bytes, self.loss_tile_bytes, self.adjoint_tile_bytes,
                         self.metadata_bytes, self.norm_private_bytes)
        return dict(reported_head_and_literal_softcap=3*p+n+m,
            reported_compact_logprob=4*p+m,
            full_HW_loss_and_probability=4*p+m,
            row_loss_VJP_and_publication=3*p+8*t+m,
            raw_full_head_replay=2*p+n+m,
            pointwise_adjoint_and_publication=4*p+8*a+m,
            full_head_and_final_norm_backward=3*p+n+m)

    @property
    def private_bytes(self):
        return max(self.phase_bytes.values())

    def provenance(self):
        return dict(contract=MEMORY_CONTRACT, policy=POLICY, geometry=vars(self.geometry),
            hidden_width=self.hidden_width, output_softcap_row_tile=self.adjoint_row_tile,
            physical_vocabulary_plane_bytes=self.plane_bytes, physical_loss_tile_bytes=self.loss_tile_bytes,
            physical_adjoint_tile_bytes=self.adjoint_tile_bytes, metadata_reserve_bytes=self.metadata_bytes,
            final_norm_serial_private_bytes=self.norm_private_bytes, phase_bytes=self.phase_bytes,
            serial_private_MAX_not_SUM_bytes=self.private_bytes,
            separate_frozen_head_layout_reserve_bytes=self.frozen_head_layout_bytes,
            full_HW_scalar_loss_reductions_unchanged=True,
            full_projection_GEMM_geometry_unchanged=True,
            literal_SoftcapAdjoint_arithmetic_unchanged=True,
            raw_upstream_previous_and_new_output_all_reserved=True,
            separate_loss_and_pointwise_row_tiles=True,
            does_NOT_change_legacy_seven_plane_CE_contract=True,
            reported_autograd_graph_and_full_softcap_adjoint_NOT_retained=True,
            persistent_loss_template_cache_bytes=0, donation_or_alias_credit_bytes=0,
            complete_model_peak='UNKNOWN', actual_model_fit_or_STRICT5_or_FULL_accepted=False)


@dataclass(frozen=True)
class DetachedSoftcapReplayLossWorkspace(SoftcapReplayLossWorkspace):
    """The distinct completed-loss schedule and actual same-buffer publisher.

    Retain all head layouts/norm/row scratch. Only separately completed full
    vocabulary roots disappear. Legacy four-plane reserves stay unchanged.
    """
    @property
    def phase_bytes(self):
        p,t,a,m,n = (self.plane_bytes,self.loss_tile_bytes,self.adjoint_tile_bytes,
                     self.metadata_bytes,self.norm_private_bytes)
        return dict(reported_head_and_literal_softcap=3*p+n+m,
            reported_compact_logits=3*p+m, detached_full_HW_logprob=3*p+m,
            full_HW_loss_scalars=3*p+m, completed_probability_exp=3*p+m,
            distinct_raw_probability_relay=3*p+m,
            row_loss_VJP_and_publication=3*p+8*t+m,
            raw_full_head_replay=2*p+n+m,
            pointwise_adjoint_and_publication=3*p+8*a+m,
            full_head_and_final_norm_backward=3*p+n+m)

    def provenance(self):
        from .dense_softcap_output_storage import DETACHED_POLICY,DETACHED_MEMORY_CONTRACT
        from .public_bf16_nll_lifetime import LOSS_LIFETIME_CONTRACT
        from .dense_softcap_row_adjoint import COMPLETED_PUBLICATION_CONTRACT
        return dict(super().provenance(), contract=DETACHED_MEMORY_CONTRACT,policy=DETACHED_POLICY,
            loss_lifetime_contract=LOSS_LIFETIME_CONTRACT,
            pointwise_publication_buffer_contract=COMPLETED_PUBLICATION_CONTRACT,
            raw_upstream_previous_and_new_output_all_reserved=False,
            raw_upstream_and_one_completed_publication_buffer_reserved=True,
            existing_previous_and_DPS_output_are_same_completed_allocation=True,
            donation_or_alias_credit_bytes=self.plane_bytes,
            optimizer_input_and_output_alias_credit_bytes=0,
            completed_compact_and_probability_handoffs_required=True)
