"""Physical reservation for the explicitly selected three-boundary BF16 NLL.

Not a different loss, a model admission override, or a measured model peak.
The legacy cached input plane remains reserved by the containing ledger.
"""
from dataclasses import dataclass

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .public_bf16_nll_storage import (PublicBF16NLLGeometry,POLICY,HANDOFF_POLICY,
    ROW_TILED_HANDOFF_POLICIES,BATCHED_WORD_HANDOFF_POLICY,POLICY_ENV)

CONTRACT='public_bf16_nll_three_boundary_private_workspace_v1'
SCHEDULE='logprob_then_loss_words_then_signed_seed_v2'

def _bytes(shape,dtype):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)

@dataclass(frozen=True)
class PublicBF16NLLWorkspace:
    geometry:PublicBF16NLLGeometry
    hidden_width:int

    def __post_init__(self):
        if type(self.geometry) is not PublicBF16NLLGeometry or type(self.hidden_width) is not int or self.hidden_width<=0:
            raise ValueError('private NLL reservation needs actual fixed BF16 geometry and positive hidden width')

    @property
    def vocabulary_plane_bytes(self):
        g=self.geometry
        return max(_bytes(g.shape,torch.bfloat16),_bytes(g.reduced_shape,torch.bfloat16))

    @property
    def metadata_reserve_bytes(self):
        g=self.geometry
        # Raw/cast/padded INT metadata and row statistics are not vocabulary
        # planes. Reserve full TILE/bank-rounded copies, including compiler
        # layout overlap; retain the old hidden/norm/vector allowance too.
        metadata=_bytes((((g.rows+31)//32)*32,32),torch.int32)
        return 8*metadata+16*g.batch_size*g.sequence_length*self.hidden_width+16*g.rows

    @property
    def private_bytes(self):
        # The materialized logprob separates log-softmax temporaries from the
        # two loss-word DPS operands. The terms/count join separates both from
        # signed-seed/VJP temporaries. Five private full planes bound those
        # serial phases; the caller's logits plane is accounted SEPARATELY.
        # Do not apply this to the old single-graph CE or FP32 output owners.
        return 5*self.vocabulary_plane_bytes+self.metadata_reserve_bytes

    def provenance(self):
        return dict(contract=CONTRACT,policy=POLICY,loss_storage_schedule=SCHEDULE,
            geometry=vars(self.geometry),hidden_width=self.hidden_width,private_bytes=self.private_bytes,
            private_full_vocabulary_planes=5,physical_vocabulary_plane_bytes=self.vocabulary_plane_bytes,
            metadata_norm_and_vector_reserve_bytes=self.metadata_reserve_bytes,
            external_public_logit_plane_reserved_separately=True,
            logprob_completed_before_private_NLL_DPS=True,loss_words_retired_before_signed_seed=True,
            complete_model_peak='UNKNOWN',estimate_NOT_measured_capacity=True,
            model_numerical_or_lifecycle_accepted=False)

def selected_public_bf16_nll_workspace(*,batch_size,sequence_length,vocabulary_size,hidden_width,policy=None):
    import os
    selected=os.environ.get(POLICY_ENV,'') if policy is None else policy
    if selected=='':return None
    # The new caller handoff is separately qualified. Until its whole-head
    # lifetimes are bound here, retain the original (larger) reservation.
    if selected in (HANDOFF_POLICY,*ROW_TILED_HANDOFF_POLICIES,BATCHED_WORD_HANDOFF_POLICY):return None
    if selected!=POLICY:raise ValueError('unknown public BF16 NLL storage policy in memory admission')
    return PublicBF16NLLWorkspace(PublicBF16NLLGeometry(batch_size,sequence_length,vocabulary_size),hidden_width)

def require_bound_public_bf16_nll_memory(memory,binding):
    """The lower reservation may never outlive/change its actual output owner."""
    if memory is None or 'public_bf16_nll_storage_policy' not in memory:return
    if binding is None:
        raise RuntimeError('selected NLL memory requires its actual private loss binding')
    identity=binding.checkpoint_identity()
    ledgers=memory['physical_bucket_engine_ledgers']
    if (memory['public_bf16_nll_storage_policy']!=POLICY or identity['contract']!=POLICY
            or identity['loss_storage_schedule']!=SCHEDULE
            or set(ledgers)!=set(binding.geometries)):
        raise RuntimeError('selected NLL memory changed its loss owner/schedule/physical buckets')
    for sequence,row in ledgers.items():
        expected=row.get('selected_public_bf16_nll_workspace')
        if (expected is None or expected['contract']!=CONTRACT or expected['policy']!=POLICY
                or expected['loss_storage_schedule']!=SCHEDULE
                or expected['geometry']!=vars(binding.geometries[sequence])
                or expected['private_bytes']!=row['public_loss_private_bytes']):
            raise RuntimeError('selected NLL memory changed its actual physical geometry/reservation')
    binding.validate_idle()
