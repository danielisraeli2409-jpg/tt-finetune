"""Storage bound for the explicit raw rank3 BF16 replay loss.

This accounts for implemented roots and serial phases, never an observed
peak discount. The outer streamed ledger retains all model/update/checkpoint,
head-layout and runtime reserves. Other loss owners keep their old ledgers.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .public_bf16_nll_storage import (
    BATCHED_SINGLE_PUBLICATION_ASSEMBLY, BATCHED_WORD_HANDOFF_POLICY, BATCHED_WORD_REPLAY_SCHEDULE,
    BOUNDED_REPLAY_ROW_TILE, POLICY_ENV, PublicBF16NLLGeometry,
)

CONTRACT='streamed_original_RMS_raw_rank3_public_BF16_loss_phases_v1'
_LAYERWISE_VJP_BUDGET = ContextVar('layerwise_batched_vjp_budget', default=False)


@contextmanager
def layerwise_vjp_budget_scope():
    """Use the existing phase budget in original layerwise preparation and execution."""
    token = _LAYERWISE_VJP_BUDGET.set(True)
    try:
        yield
    finally:
        _LAYERWISE_VJP_BUDGET.reset(token)


def configured_batched_loss_policy():
    from .public_training_memory_policy import selected_streamed_loss_policy

    selected = selected_streamed_loss_policy(os.environ.get(POLICY_ENV, ''))
    return BATCHED_WORD_HANDOFF_POLICY if selected == BATCHED_WORD_HANDOFF_POLICY else None


def _bytes(shape,dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)


@dataclass(frozen=True)
class BatchedReplayLossWorkspace:
    geometry:PublicBF16NLLGeometry
    hidden_width:int

    def __post_init__(self):
        if (type(self.geometry) is not PublicBF16NLLGeometry
                or self.geometry.sequence_length%32
                or type(self.hidden_width) is not int or self.hidden_width<=0 or self.hidden_width%32):
            raise ValueError('raw batched loss memory requires actual tiled physical BF16/RMS geometry')

    @property
    def plane_bytes(self):
        return max(_bytes(self.geometry.shape),_bytes(self.geometry.reduced_shape))

    @property
    def vjp_row_tile(self):
        g = self.geometry
        tile = BOUNDED_REPLAY_ROW_TILE
        if not _LAYERWISE_VJP_BUDGET.get():
            return tile
        # Keep the old phase maximum. Two gradient roots and the probability
        # are still charged in full, including when the wrapper copies back.
        tile_budget = max(
            (self.plane_bytes + self.norm_bytes) // 8,
            _bytes((min(tile, g.rows), g.vocabulary_size)),
        )
        while tile < g.rows and _bytes((min(2 * tile, g.rows), g.vocabulary_size)) <= tile_budget:
            tile *= 2
        return tile

    @property
    def row_tile_bytes(self):
        return _bytes((min(self.vjp_row_tile, self.geometry.rows), self.geometry.vocabulary_size))

    @property
    def metadata_bytes(self):
        g=self.geometry
        return 8*_bytes((((g.rows+31)//32)*32,32),torch.int32)+16*g.rows

    @property
    def norm_bytes(self):
        g=self.geometry
        return 4*_bytes((g.batch_size*g.sequence_length,self.hidden_width),torch.float32)

    @property
    def phase_bytes(self):
        p,t,m,n=self.plane_bytes,self.row_tile_bytes,self.metadata_bytes,self.norm_bytes
        # Compact DPS and its input overlap only until completed logprob.
        # Full-HW NLL/exp still need full planes; this is NOT rowwise scalar
        # reduction. Publication reserves BOTH previous/new gradient states,
        # probability and eight bounded source/layout/derivative tile roots.
        # Short rows can cost more than four planes; no forced alias credit.
        return dict(reported_head_compact_logprob=4*p+n+m,
            full_HW_loss_and_probability=4*p+m,
            row_VJP_and_raw_publication=3*p+8*t+m,
            replay_head_backward=2*p+n+m)

    @property
    def private_bytes(self):return max(self.phase_bytes.values())

    def single_publication(self):
        """Reuse bounded word assembly when it lowers traffic within the existing reserve."""
        if not _LAYERWISE_VJP_BUDGET.get():
            return None
        g, tile = self.geometry, self.vjp_row_tile
        p, m = self.plane_bytes, self.metadata_bytes
        chunks = [min(tile, g.rows-begin) for begin in range(0, g.rows, tile)]
        if len(chunks) < 2:
            return None
        chunk_bytes = sum(_bytes((rows, g.vocabulary_size)) for rows in chunks)
        phase_bytes = dict(
            row_VJP_and_completed_chunk_roots=p+chunk_bytes+8*self.row_tile_bytes+m,
            balanced_word_assembly=2*chunk_bytes+p+m,
            final_raw_publication=3*p+m,
        )
        if max(phase_bytes.values()) > self.private_bytes:
            return None
        previous_publication_bytes = (2*len(chunks)-1)*p
        # Each balanced join reads two inputs and writes their combined size.
        # The original raw publisher reads at most two source pages per output.
        assembly_bytes = 0
        level = chunks
        while len(level) > 1:
            joined = [a+b for a,b in zip(level[::2], level[1::2])]
            assembly_bytes += 2*sum(_bytes((rows, g.vocabulary_size)) for rows in joined)
            level = joined + level[len(joined)*2:]
        composed_bytes = assembly_bytes+3*p
        if composed_bytes >= previous_publication_bytes:
            return None
        return dict(contract=BATCHED_SINGLE_PUBLICATION_ASSEMBLY,
                    original_publications=len(chunks), raw_publications=1,
                    separate_owner_publication_payload_bytes=previous_publication_bytes,
                    modeled_composed_word_transport_bytes=composed_bytes,
                    phase_bytes=phase_bytes)

    def provenance(self):
        tile = self.vjp_row_tile
        publication = self.single_publication()
        return dict(contract=CONTRACT,policy=BATCHED_WORD_HANDOFF_POLICY,
            loss_storage_schedule=BATCHED_WORD_REPLAY_SCHEDULE,geometry=vars(self.geometry),
            hidden_width=self.hidden_width,physical_vocabulary_plane_bytes=self.plane_bytes,
            physical_row_tile_bytes=self.row_tile_bytes,metadata_reserve_bytes=self.metadata_bytes,
            norm_serial_private_bytes=self.norm_bytes,phase_bytes=self.phase_bytes,
            serial_private_MAX_not_SUM_bytes=self.private_bytes,
            persistent_old_CE_mask_bytes=0,persistent_loss_reshape_mapping_bytes=0,
            cached_logits_or_gradient_transport_mapping_created=False,
            full_HW_reductions_unchanged=True,previous_and_new_gradient_roots_both_reserved=True,
            head_layout_model_update_and_checkpoint_reserved_by_containing_ledger=True,
            actual_model_fit_or_numerical_lifecycle_acceptance=False,
            **({'vjp_row_tile': tile} if tile != BOUNDED_REPLAY_ROW_TILE else {}),
            **({'single_publication': publication} if publication is not None else {}))


def require_bound_batched_replay_loss_memory(memory,binding):
    selected=memory.get('selected_public_batched_loss_memory')
    if selected is None:return
    if binding is None or binding.policy!=BATCHED_WORD_HANDOFF_POLICY or not binding.requires_reported_logit_handoff:
        raise RuntimeError('raw batched loss memory lost its actual installed public owner')
    identity=binding.checkpoint_identity()
    if (selected['contract']!=CONTRACT or selected['policy']!=BATCHED_WORD_HANDOFF_POLICY
            or selected['loss_storage_schedule']!=BATCHED_WORD_REPLAY_SCHEDULE
            or identity['contract']!=BATCHED_WORD_HANDOFF_POLICY
            or identity['loss_storage_schedule']!=BATCHED_WORD_REPLAY_SCHEDULE
            or identity.get('gradient_word_assembly')!='batched_rank3_completed_raw_words_v1'
            or identity.get('head_forward_roots_retired_after_completed_logprob') is not True
            or identity.get('head_replay_identity',{}).get('kind')!='streamed_original_head_replay'):
        raise RuntimeError('raw batched loss memory changed its head/transport schedule')
    from .streamed_compiled_replay import SAFE_STREAMED_CONTRACT,HEAD_RMS_SAFE_STREAMED_CONTRACT
    g=memory['initial_geometry']
    expected=HEAD_RMS_SAFE_STREAMED_CONTRACT if g['qk_norm'] else SAFE_STREAMED_CONTRACT
    if (g['norm_kind']!='rms_norm' or memory['public_loss_contract']!='public_logits'
            or identity['head_replay_identity']['numerical_contract']!=expected
            or tuple(binding.head.shape)!=(memory['vocabulary_size'],g['hidden_features'])
            or binding.engine.packed is not binding._bound_packed):
        raise RuntimeError('raw batched loss memory changed its actual RMS replay/packing/head geometry')
    rows={int(s):w for s,w in selected['physical_bucket_workspaces'].items()}
    if set(rows)!=set(memory['physical_sequences']) or not set(rows)<=set(binding.geometries):
        raise RuntimeError('raw batched loss memory changed its actual physical buckets')
    row_tiles, single_publication = {}, []
    for sequence,row in rows.items():
        actual=binding.geometries[sequence]
        if (actual.batch_size!=g['batch_size'] or actual.sequence_length!=sequence
                or actual.vocabulary_size!=memory['vocabulary_size']
                or row!=BatchedReplayLossWorkspace(actual,g['hidden_features']).provenance()):
            raise RuntimeError('raw batched loss memory changed physical geometry or reserved roots')
        if 'vjp_row_tile' in row:
            row_tiles[sequence] = row['vjp_row_tile']
        if 'single_publication' in row:
            single_publication.append(sequence)
    binding.validate_idle()
    binding.engine.validate_checkpoint_boundary()
    for sequence, owner in binding.owners.items():
        if (owner.vjp_row_tile != row_tiles.get(sequence, BOUNDED_REPLAY_ROW_TILE)
                or owner.single_batched_publication is not (sequence in single_publication)):
            raise RuntimeError('raw batched loss memory cannot change a live bucket owner')
    binding._selected_replay_memory=dict(contract=CONTRACT,policy=BATCHED_WORD_HANDOFF_POLICY,
        physical_sequences=sorted(rows),
        source='actual_preupload_streamed_packing_and_installed_raw_rank3_loss_owner',
        **({'vjp_row_tiles': row_tiles} if row_tiles else {}),
        **({'single_publication_buckets': sorted(single_publication)} if single_publication else {}))
