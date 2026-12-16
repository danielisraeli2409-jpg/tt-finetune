"""Selected replay-loss phase storage, not a changed loss or capacity proof.

The caller separately reserves frozen heads/layouts, retained hidden inputs,
optimizer and decoder state. Five planes include LP, seed, conversions and
gradient; NEVER add/remove an imaginary persistent CE mask for this owner.
"""
from dataclasses import dataclass
import os

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .public_bf16_nll_storage import PublicBF16NLLGeometry,POLICY_ENV,HANDOFF_POLICY

CONTRACT='public_bf16_replay_head_LP_NLL_adjoint_serial_workspace_v1'
SCHEDULE='logprob_handoff_loss_words_then_signed_seed_v4'


def _bytes(shape,dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)


def configured_replay_loss_policy():
    from .public_training_memory_policy import selected_streamed_loss_policy

    selected = selected_streamed_loss_policy(os.environ.get(POLICY_ENV, ''))
    return HANDOFF_POLICY if selected == HANDOFF_POLICY else None


@dataclass(frozen=True)
class PublicReplayLossWorkspace:
    geometry:PublicBF16NLLGeometry
    hidden_width:int

    def __post_init__(self):
        if (type(self.geometry) is not PublicBF16NLLGeometry or type(self.hidden_width) is not int
                or self.hidden_width<=0 or self.hidden_width%32):
            raise ValueError('replay loss workspace requires actual BF16 geometry and tiled RMS hidden width')

    @property
    def plane_bytes(self):
        g=self.geometry
        return max(_bytes(g.shape),_bytes(g.reduced_shape))

    @property
    def norm_private_bytes(self):
        g=self.geometry
        return 4*_bytes((g.batch_size*g.sequence_length,self.hidden_width),torch.float32)

    @property
    def metadata_bytes(self):
        g=self.geometry
        return 8*_bytes((((g.rows+31)//32)*32,32),torch.int32)+16*g.rows

    @property
    def phase_bytes(self):
        p,n,m=self.plane_bytes,self.norm_private_bytes,self.metadata_bytes
        # Reported projection feeds LP directly, so no additional external
        # reported-logit root is reserved. LP/norm and head-adjoint temporaries
        # retire at their targeted joins, not across the NLL/VJP phase.
        return dict(reported_head_logprob=4*p+n+m,nll_vjp=5*p+m,
            replay_head_backward=2*p+n+m)

    @property
    def private_bytes(self):return max(self.phase_bytes.values())

    def provenance(self):
        return dict(contract=CONTRACT,policy=HANDOFF_POLICY,loss_storage_schedule=SCHEDULE,
            geometry=vars(self.geometry),hidden_width=self.hidden_width,
            physical_vocabulary_plane_bytes=self.plane_bytes,metadata_reserve_bytes=self.metadata_bytes,
            norm_serial_private_bytes=self.norm_private_bytes,phase_bytes=self.phase_bytes,
            serial_private_MAX_not_SUM_bytes=self.private_bytes,
            persistent_old_CE_mask_bytes=0,extra_reported_logit_plane_credit=0,
            head_weight_layout_reserved_by_containing_ledger=True,
            head_forward_roots_retired_after_completed_logprob=True,
            actual_model_fit_or_numerical_lifecycle_acceptance=False)


def require_bound_streamed_replay_loss_memory(memory,binding):
    selected=memory.get('selected_public_replay_loss_memory')
    if selected is None:return
    if binding is None or not getattr(binding,'requires_reported_logit_handoff',False):
        raise RuntimeError('selected streamed replay-loss memory lost its actual handoff binding')
    identity=binding.checkpoint_identity()
    if (selected['contract']!=CONTRACT or selected['policy']!=HANDOFF_POLICY
            or selected['loss_storage_schedule']!=SCHEDULE
            or identity['contract']!=HANDOFF_POLICY or identity['loss_storage_schedule']!=SCHEDULE
            or identity.get('head_forward_roots_retired_after_completed_logprob') is not True
            or identity['head_replay_identity']['kind']!='streamed_original_head_replay'):
        raise RuntimeError('selected streamed replay-loss memory changed its actual output owner/schedule')
    from .streamed_compiled_replay import SAFE_STREAMED_CONTRACT,HEAD_RMS_SAFE_STREAMED_CONTRACT
    g=memory['initial_geometry']
    if (g['norm_kind']!='rms_norm' or g['batch_size']!=1
            or tuple(binding.head.shape)!=(memory['vocabulary_size'],g['hidden_features'])):
        raise RuntimeError('selected streamed replay-loss memory changed its actual RMS head geometry')
    expected=HEAD_RMS_SAFE_STREAMED_CONTRACT if g['qk_norm'] else SAFE_STREAMED_CONTRACT
    if identity['head_replay_identity']['numerical_contract']!=expected:
        raise RuntimeError('selected streamed replay-loss memory changed its numerical replay contract')
    if memory.get('host_lookup_only_causal_edges') is True:
        from .causal_lm import CausalLMDeviceEdges

        edges = binding.edges
        lookup = edges.embedding_weight_host
        if (type(edges) is not CausalLMDeviceEdges or edges is not binding.target
                or edges.lm_head_weight is not binding.head
                or edges.embedding_weight is not None or edges.lm_head_weight_t is not None
                or lookup is None or lookup.device.type != 'cpu' or lookup.dtype != torch.bfloat16
                or tuple(lookup.shape) != tuple(binding.head.shape)):
            raise RuntimeError('Selected streamed causal-edge storage lost its HOST lookup or canonical head')
    if memory.get('shared_bucket_trainable_bank'):
        binding.engine.verify_shared_trainable_bank()
    rows={int(s):w for s,w in selected['physical_bucket_workspaces'].items()}
    if set(rows)!=set(memory['physical_sequences']) or not set(rows)<=set(binding.geometries):
        raise RuntimeError('selected streamed replay-loss memory changed its admitted physical buckets')
    for sequence,row in rows.items():
        actual=binding.geometries[sequence]
        expected=PublicReplayLossWorkspace(actual,binding.head.shape[1]).provenance()
        if row!=expected or actual.batch_size!=g['batch_size'] or actual.sequence_length!=sequence:
            raise RuntimeError('selected streamed replay-loss memory changed its head/physical geometry/reservation')
    binding.validate_idle()
    binding.engine.validate_geometry_boundary()
    binding._selected_replay_memory=dict(contract=CONTRACT,policy=HANDOFF_POLICY,
        physical_sequences=sorted(rows),source='actual_preupload_streamed_packing_and_actual_installed_output_owner')
