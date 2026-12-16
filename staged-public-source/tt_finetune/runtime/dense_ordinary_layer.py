"""Manual fused/separate-QKV LayerNorm decoder layer (experimental).

Uses actual-role projection owners and the existing native Flash forward /
backward, frozen LayerNorm and explicit activation derivatives. No whole
Transformer autograd or host gradient replay on XLA. Explicit dropout owns
observed block/probability/projection-output sites with one shared step frame.
Construction is not qualification; unsupported semantics fail closed.
Qualified Qwen owners are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from weakref import ref

import torch

from .dense_activation import ordinary_activation_forward,ordinary_activation_backward
from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_layer_norm import frozen_layer_norm_forward,frozen_layer_norm_backward
from .dense_projection import DenseDestinations,DenseProjectionOwner,release_attention_boundary_scratch
from .dense_qkv import FusedQKVLayout
from .dense_block_observation import DenseBlockContract
from .dense_post_norm_observation import DensePostNormBlockContract

if TYPE_CHECKING:
    from .dense_bf16_split_position_observation import BF16SplitPositionObservation
    from .dense_cached_split_position_observation import CachedSplitPositionObservation
    from .dense_eager_mask import DenseEagerMaskContract
    from .dense_fp32_split_position import FP32SplitPositionContract
    from .dense_fused_gate_up_observation import DenseFusedGateUpObservation
    from .dense_interleaved_position_observation import InterleavedPositionObservation
    from .dense_mlp_activation_observation import DenseMappedActivationObservation
    from .dense_output_dropout import DenseOutputDropoutContract
    from .dense_partial_qkv_backward_observation import PartialQKVBackwardObservation
    from .dense_partial_qkv_observation import PartialQKVObservation


@dataclass(frozen=True)
class DenseLayerBindings:
    """The existing loaded observers' results before constructing physical owners."""

    block: DenseBlockContract | DensePostNormBlockContract
    attention: DenseAttentionExecutionContract
    mask: DenseEagerMaskContract | None
    fused_qkv: FusedQKVLayout | None
    partial_qkv: PartialQKVObservation | None
    partial_qkv_backward: PartialQKVBackwardObservation | None
    projection_dropout: tuple[DenseOutputDropoutContract, ...]
    interleaved_position: InterleavedPositionObservation | None
    cached_position: CachedSplitPositionObservation | None
    fp32_split_position: FP32SplitPositionContract | None
    mlp_activation: DenseMappedActivationObservation | None
    fused_mlp: DenseFusedGateUpObservation | None
    bf16_split_position: BF16SplitPositionObservation | None = None


class _AttentionContext:
    def save_for_backward(self,*values):
        self.saved_tensors = values


class _UnrotatedAttention:
    """Reuse existing Flash owners without introducing fake identity RoPE."""
    @staticmethod
    def forward(context,query,key,value,scale):
        q,k = query.transpose(1,2),key.transpose(1,2)
        if query.device.type == 'xla':
            import tt_torch.custom_ops  # noqa: F401
            result = torch.ops.tt.scaled_dot_product_attention(q,k,value,None,True,float(scale))
        else:
            result = torch.nn.functional.scaled_dot_product_attention(q,k,value,is_causal=True,scale=float(scale),
                enable_gqa=query.shape[2] != key.shape[2])
        context.save_for_backward(q,k,value)
        return result

    @staticmethod
    def backward(context,gradient):
        from tt_finetune.kernels.streamed_causal_attention import native_causal_attention_backward
        dq,dk,dv = native_causal_attention_backward(gradient,*context.saved_tensors)
        return dq.transpose(1,2),dk.transpose(1,2),dv


class DenseOrdinaryLayer:
    def __init__(self,canonical,*,layer,tokens,device,fused_layout,block_contract,
                 cosine,sine,attention_scale,namespace=0,shared_frozen_from=None,
                 attention_execution_contract=None,attention_mask_contract=None,dropout_controller=None,
                 projection_output_contracts=(),interleaved_position_contract=None,mlp_activation_contract=None,
                 frozen_baddbmm_contract=None,fused_mlp_contract=None,cached_position_contract=None,
                 partial_qkv_observation=None,partial_backward_observation=None,fp32_split_position_contract=None,
                 promoted_split_position_contract=None,centered_causal_bucket=None,module_causal_bucket=None,
                 numerical_contract=None,raw_affine_norm_profile=None,centered_norm_contract=None,batch_size=1,
                 centered_position_factory=None,affine_gated_batch_selection=None,scaled_rms_batch_selection=None,
                 shared_affine_batch_selection=None,unscaled_rms_batch_selection=None,
                 host_attention_probe=False,bf16_split_position_contract=None):
        # Retain the original object/ABI for homogeneous models; otherwise use
        # this exact layer, never the first layer or a maximum-width surrogate.
        descriptor = canonical.architecture.for_layer(layer)
        from .dense_phased_dropout import FunctionalForwardDropoutPlan, PhasedDropoutController
        functional_split = (type(dropout_controller) is PhasedDropoutController
                            and type(dropout_controller.frame().plan) is FunctionalForwardDropoutPlan)
        if bf16_split_position_contract is not None:
            from .dense_bf16_split_position_observation import BF16SplitPositionObservation

            other_owners = (interleaved_position_contract,
                            cached_position_contract, frozen_baddbmm_contract, partial_qkv_observation,
                            fp32_split_position_contract, promoted_split_position_contract, centered_causal_bucket,
                            module_causal_bucket, raw_affine_norm_profile, centered_norm_contract,
                            centered_position_factory, numerical_contract)
            if (not isinstance(bf16_split_position_contract, BF16SplitPositionObservation)
                    or cosine is None or sine is None
                    or not descriptor.rope.uses_rope or attention_execution_contract is None
                    or any(x is not None for x in other_owners)
                    or (not functional_split and (batch_size != 1 or attention_mask_contract is not None
                        or dropout_controller is not None or attention_execution_contract.algorithm != 'sdpa'))):
                raise ValueError('Shared BF16 position needs its original observed attention owner')
        if functional_split and (bf16_split_position_contract is None or batch_size<=1
                or dropout_controller.frame().plan.sites[0].shape[:2]!=(batch_size,tokens)
                or attention_execution_contract.algorithm!='eager' or attention_mask_contract is None
                or descriptor.block_norm_placement!='sequential_pre_norm' or descriptor.norm_kind!='layer_norm'
                or descriptor.mlp_kind!='ordinary' or fused_layout is not None
                or descriptor.kv_heads>=descriptor.attention_heads or block_contract.dropout_sites
                or tuple(item.output_role for item in projection_output_contracts)!=('o','mlp_down')
                or any(len(item.sites)!=1 for item in projection_output_contracts)):
            raise ValueError('functional forward clock requires its complete observed grouped layer')
        from .dense_batch_geometry import compiled_affine_batch_candidate,projected_postnorm_batch_candidate
        shared_affine_batch=False
        if shared_affine_batch_selection is not None:
            from .dense_shared_affine_profile import SharedAffineSelection
            from .dense_batch_geometry import compiled_shared_affine_batch_candidate
            if (not isinstance(shared_affine_batch_selection,SharedAffineSelection) or batch_size==1
                    or numerical_contract is not None or not compiled_shared_affine_batch_candidate(canonical,batch_size)):
                raise ValueError('shared affine batch layer requires its actual typed canonical selection')
            shared_affine_batch_selection.validate(canonical,tokens,batch_size=batch_size)
            shared_affine_batch=True
        affine_gated_batch=False
        if affine_gated_batch_selection is not None:
            from .dense_affine_gated_profile import AffineGatedSelection
            if (not isinstance(affine_gated_batch_selection,AffineGatedSelection) or batch_size==1
                    or numerical_contract is not None or affine_gated_batch_selection.attention_memory_policy is None):
                raise ValueError('batched affine gated layer requires its distinct selected compact profile')
            affine_gated_batch_selection.validate(canonical,tokens,batch_size=batch_size)
            affine_gated_batch=True
        scaled_rms_batch=False
        if scaled_rms_batch_selection is not None:
            from .dense_scaled_rms_profile import ScaledRMSSelection
            if (not isinstance(scaled_rms_batch_selection,ScaledRMSSelection) or batch_size==1
                    or numerical_contract is not None or affine_gated_batch
                    or scaled_rms_batch_selection.attention_memory_policy is None):
                raise ValueError('batched scaled RMS layer requires its distinct selected bounded profile')
            scaled_rms_batch_selection.validate(canonical,tokens,batch_size=batch_size)
            scaled_rms_batch=True
        unscaled_rms_batch=False
        if unscaled_rms_batch_selection is not None:
            from .dense_unscaled_rms_batch import UnscaledRMSBatchSelection
            if(not isinstance(unscaled_rms_batch_selection,UnscaledRMSBatchSelection)
                    or batch_size==1 or numerical_contract is not None or scaled_rms_batch or affine_gated_batch):
                raise ValueError('Unscaled RMS batch layer needs its distinct actual source numerical selection')
            unscaled_rms_batch_selection.validate(canonical,tokens,batch_size=batch_size)
            from .dense_unscaled_rms_block import DenseUnscaledRMSBlockContract
            if type(block_contract)is not DenseUnscaledRMSBlockContract:
                raise ValueError('Unscaled batch layer cannot replace actual source residual or insert unit scalars')
            unscaled_rms_batch=True
        raw_gqa_batch=False
        if batch_size!=1 and raw_affine_norm_profile is not None:
            from .dense_raw_affine_profile import DenseRawAffineNormProfile
            from .dense_batch_geometry import compiled_raw_affine_gqa_batch_candidate
            if (not isinstance(raw_affine_norm_profile,DenseRawAffineNormProfile)
                    or raw_affine_norm_profile.batch_size!=batch_size
                    or not raw_affine_norm_profile.compact_gqa_geometry
                    or not raw_affine_norm_profile.compiled_gqa_adjoint
                    or numerical_contract is not None
                    or not compiled_raw_affine_gqa_batch_candidate(canonical,batch_size)):
                raise ValueError('batched raw GQA requires its actual bound compact numerical profile')
            raw_gqa_batch=True
        centered_batch=False
        if batch_size!=1 and centered_norm_contract is not None:
            from .dense_centered_norm_contract import LITERAL_CONTRACT
            from .dense_centered_parallel_layer import DenseCausalBucketContract
            from .dense_batch_geometry import compiled_centered_batch_candidate
            from .dense_two_axis_centered_attention import configured_memory_policy,CANDIDATE_POLICY
            if (centered_norm_contract!=LITERAL_CONTRACT or numerical_contract is not None
                    or not compiled_centered_batch_candidate(canonical,batch_size)
                    or not isinstance(centered_causal_bucket,DenseCausalBucketContract)
                    or centered_causal_bucket.batch_size!=batch_size or centered_causal_bucket.tokens!=tokens
                    or raw_affine_norm_profile is not None or configured_memory_policy()!=CANDIDATE_POLICY):
                raise ValueError('batched centered layer requires its actual literal norm/bucket/bounded owner')
            centered_batch=True
        frozen_batch=False
        if batch_size!=1 and frozen_baddbmm_contract is not None:
            import os
            from .dense_baddbmm_observation import DenseBaddbmmAttentionObservation
            from .dense_compiled_frozen_profile import compiled_frozen_profile_matches
            from .dense_two_axis_frozen_score_attention import compiled_frozen_score_attention_owner_class,DenseTwoAxisFrozenScoreAttention
            if (not isinstance(frozen_baddbmm_contract,DenseBaddbmmAttentionObservation)
                    or frozen_baddbmm_contract.batch_size!=batch_size
                    or raw_affine_norm_profile is not None or centered_norm_contract is not None
                    or not compiled_frozen_profile_matches(canonical,frozen_score_observed=True,
                        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
                        device=device,dropout_controller=dropout_controller,other_numerical_contract=numerical_contract)
                    or compiled_frozen_score_attention_owner_class() is not DenseTwoAxisFrozenScoreAttention):
                raise ValueError('batched frozen layer needs its actual observed bounded original-TT profile')
            frozen_batch=True
        module_batch=False
        if batch_size!=1 and module_causal_bucket is not None:
            from .dense_batch_geometry import compiled_module_qk_batch_candidate
            from .dense_module_qk_observation import ModuleQKCausalBucket
            from .dense_two_axis_module_attention import module_attention_memory_owner_class,DenseTwoAxisModuleAttention
            module_batch=(compiled_module_qk_batch_candidate(canonical,batch_size)
                and numerical_contract is None and isinstance(module_causal_bucket,ModuleQKCausalBucket)
                and module_causal_bucket.observation.batch_size==batch_size
                and module_causal_bucket.observation.tokens==tokens
                and module_attention_memory_owner_class() is DenseTwoAxisModuleAttention)
            if not module_batch:
                raise ValueError('batched module QK needs its actual batch observation and compact numerical owner')
        parallel_batch=False
        if batch_size!=1 and numerical_contract=='architecture_safe_compiled_tt_parallel_affine_replay':
            import os
            from .dense_batch_geometry import compiled_parallel_affine_batch_candidate
            from .dense_two_axis_compiled_fp32_attention import POLICY_ENV,CANDIDATE_POLICY
            if (not compiled_parallel_affine_batch_candidate(canonical,batch_size)
                    or os.environ.get(POLICY_ENV,'legacy')!=CANDIDATE_POLICY):
                raise ValueError('parallel batch requires its actual compact replay geometry')
            parallel_batch=True
        from .dense_compiled_prenorm_profile import uses_compiled_prenorm_batch
        prenorm_batch = (numerical_contract is None
                         and uses_compiled_prenorm_batch(dropout_controller, batch_size=batch_size,
                                                        sequence_length=tokens))
        postnorm_batch=projected_postnorm_batch_candidate(canonical,batch_size)
        if postnorm_batch:
            from .dense_dropout import DenseDropoutController
            call=dict(getattr(attention_execution_contract,'sdpa_source_call',()))
            if (numerical_contract is not None or type(dropout_controller) is not DenseDropoutController
                    or not isinstance(block_contract,DensePostNormBlockContract) or len(block_contract.dropout_sites)!=2
                    or getattr(attention_execution_contract,'algorithm',None)!='sdpa'
                    or attention_execution_contract.score_scale!=1.
                    or attention_execution_contract.query_scale_operations!=(('mul',descriptor.head_dimension**-.5),)
                    or call.get('is_causal') is not True or call.get('mask_is_none') is not True
                    or attention_mask_contract is not None or any(item.sites for item in projection_output_contracts)):
                raise ValueError('projected post-norm batch needs its observed stock causal attention and residual masks')
        nonaffine_pre_norm_batch = False
        if batch_size != 1 and numerical_contract == 'original_compiled_tt_pre_norm_replay':
            from .dense_batch_geometry import compiled_nonaffine_pre_norm_batch_candidate
            from .dense_two_axis_resident_replay_attention import (CANDIDATE_POLICY,
                configured_resident_replay_memory_policy, resident_replay_sequence_matches)
            if (not compiled_nonaffine_pre_norm_batch_candidate(canonical, batch_size)
                    or configured_resident_replay_memory_policy() != CANDIDATE_POLICY
                    or not resident_replay_sequence_matches((tokens,))):
                raise ValueError('non-affine pre-norm batch requires its bounded original MHA contract')
            nonaffine_pre_norm_batch = True
        if not functional_split and not nonaffine_pre_norm_batch and not prenorm_batch and not postnorm_batch and not affine_gated_batch and not scaled_rms_batch and not unscaled_rms_batch and not raw_gqa_batch and not centered_batch and not frozen_batch and not parallel_batch and not shared_affine_batch and not module_batch and (not compiled_affine_batch_candidate(canonical,batch_size) or
                (batch_size != 1 and numerical_contract != 'architecture_safe_compiled_tt_affine_pre_norm_replay')):
            raise ValueError('batched dense layer requires its actual affine/eager contract')
        if numerical_contract not in (None, 'original_compiled_tt_pre_norm_replay',
                'architecture_safe_compiled_tt_affine_pre_norm_replay',
                'architecture_safe_compiled_tt_parallel_affine_replay'):
            raise ValueError('ordinary layer requires its own explicit numerical contract')
        self.numerical_contract = numerical_contract
        self.centered_norm_contract = centered_norm_contract
        if centered_position_factory is not None:
            from .dense_centered_position_factory import CenteredFrozenPositionFactory
            if not isinstance(centered_position_factory,CenteredFrozenPositionFactory) or centered_norm_contract is None:
                raise ValueError('centered source factory cannot replace another position owner')
            centered_position_factory.validate_layer(canonical,layer,centered_causal_bucket,device)
        if centered_norm_contract is not None:
            from .dense_centered_norm_contract import centered_norm_checkpoint_identity
            if numerical_contract is not None or raw_affine_norm_profile is not None or centered_causal_bucket is None:
                raise ValueError('literal centered norm requires its distinct actual centered layer')
            centered_norm_checkpoint_identity(canonical,contract=centered_norm_contract,sequence_buckets=(tokens,))
        self.raw_projection_backward=None
        if raw_affine_norm_profile is not None:
            from .dense_raw_affine_profile import DenseRawAffineNormProfile
            if not isinstance(raw_affine_norm_profile,DenseRawAffineNormProfile) or numerical_contract is not None:
                raise ValueError('raw affine layer needs its distinct explicit norm-only profile')
            raw_affine_norm_profile.validate(canonical,tokens)
            if raw_affine_norm_profile.projection_backward_observations:
                self.raw_projection_backward=raw_affine_norm_profile.projection_backward_observations[layer]
        if numerical_contract == 'original_compiled_tt_pre_norm_replay':
            from .dense_native_layer_norm import require_fp32_nonaffine_caller
            from .dense_two_axis_resident_replay_attention import resident_replay_sequence_matches

            if (torch.device(device).type != 'xla' or not resident_replay_sequence_matches((tokens,))
                    or descriptor.head_dimension != 128
                    or descriptor.attention_heads != descriptor.kv_heads
                    or descriptor.block_norm_placement != 'sequential_pre_norm'
                    or descriptor.norm_kind != 'layer_norm' or descriptor.attention_qk_norm is not None
                    or descriptor.mlp_kind != 'swiglu' or descriptor.mlp_activation != 'silu'
                    or descriptor.gate_up_layout != 'separate'
                    or not descriptor.rope.uses_rope or descriptor.rope.rotary_dimension != descriptor.head_dimension
                    or {p.role for p in canonical.layers[layer].projections} != {'q','k','v','o','gate','up','down'}
                    or dropout_controller is not None or projection_output_contracts
                    or descriptor.local_attention_layers or descriptor.attention_window is not None
                    or fp32_split_position_contract is None or attention_execution_contract is None
                    or attention_execution_contract.algorithm != 'sdpa'
                    or attention_execution_contract.query_scale_operations
                    or attention_execution_contract.score_scale != descriptor.head_dimension**-.5
                    or not hasattr(block_contract, 'parallel') or block_contract.parallel
                    or block_contract.attention_norm == block_contract.mlp_norm):
                raise ValueError('compiled pre-norm requires its actual non-affine/sequential/full-position causal MHA contract')
            for norm in (canonical.layers[layer].input_norm, canonical.layers[layer].post_norm):
                if norm is None or norm.weight is not None or norm.bias is not None:
                    raise ValueError('compiled pre-norm requires actual absent affine state')
                require_fp32_nonaffine_caller(norm.native_caller)
        if numerical_contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay':
            from .dense_compiled_eager_attention import compiled_eager_sequence_matches
            # Full-state semantic validation is also required before constructing
            # the first layer; do not infer this contract from an affine shape.
            if (torch.device(device).type != 'xla' or not compiled_eager_sequence_matches(tokens)
                    or descriptor.block_norm_placement != 'sequential_pre_norm'
                    or descriptor.norm_kind != 'layer_norm' or descriptor.rope.uses_rope
                    or descriptor.mlp_kind != 'ordinary' or descriptor.mlp_activation != 'gelu_new'
                    or descriptor.attention_qk_norm is not None or fused_layout is not None
                    or dropout_controller is not None or projection_output_contracts
                    or mlp_activation_contract is not None or attention_execution_contract is None
                    or attention_execution_contract.algorithm != 'eager' or block_contract.parallel
                    or block_contract.attention_norm == block_contract.mlp_norm):
                raise ValueError('compiled affine layer requires its actual sequential affine/ordinary/eager contract')
        if numerical_contract == 'architecture_safe_compiled_tt_parallel_affine_replay':
            from .dense_compiled_attention import compiled_split_root_sequence_matches
            from .dense_batch_geometry import compiled_parallel_affine_scale_candidate
            from .dense_compiled_padded_attention import compiled_parallel_head_width
            if (torch.device(device).type != 'xla' or not compiled_split_root_sequence_matches(tokens)
                    or descriptor.block_norm_placement != 'parallel_pre_norm' or descriptor.norm_kind != 'layer_norm'
                    or not compiled_parallel_head_width(descriptor.head_dimension) or descriptor.attention_heads != descriptor.kv_heads
                    or descriptor.mlp_kind != 'ordinary' or descriptor.mlp_activation != 'gelu'
                    or descriptor.attention_qk_norm is not None or fused_layout is None
                    or not block_contract.parallel or block_contract.attention_norm == block_contract.mlp_norm
                    or attention_execution_contract is None or attention_execution_contract.algorithm != 'sdpa'
                    or attention_execution_contract.score_scale != descriptor.head_dimension**-.5
                    or attention_execution_contract.query_scale_operations or attention_execution_contract.position_provenance
                    or dropout_controller is not None or projection_output_contracts or mlp_activation_contract is not None
                    or interleaved_position_contract is not None or cached_position_contract is not None
                    or fp32_split_position_contract is not None or promoted_split_position_contract is not None
                    or partial_qkv_observation is not None or module_causal_bucket is not None
                    or centered_causal_bucket is not None or frozen_baddbmm_contract is not None
                    or {p.role for p in canonical.layers[layer].projections} != {'qkv','o','mlp_up','mlp_down'}
                    or any(type(p.logical_rank) is not int or p.logical_rank <= 0
                        or not compiled_parallel_affine_scale_candidate(p.lora_scale,batch_size)
                        for p in canonical.layers[layer].projections)):
                raise ValueError('compiled parallel layer requires its actual represented affine/fused-QKV/MHA contract')
        centered = centered_causal_bucket is not None
        if centered:
            from .dense_centered_parallel_layer import DenseCausalBucketContract, is_centered_parallel_state
            if (not isinstance(centered_causal_bucket,DenseCausalBucketContract)
                    or not is_centered_parallel_state(canonical) or centered_causal_bucket.tokens != tokens
                    or fused_layout is not None or interleaved_position_contract is not None
                    or cached_position_contract is not None or frozen_baddbmm_contract is not None
                    or promoted_split_position_contract is not None or fp32_split_position_contract is not None
                    or attention_mask_contract is not None or attention_execution_contract.algorithm != 'sdpa'):
                raise ValueError('centered layer needs its distinct actual full-causal bucket authority')
        from .dense_scaled_block import DenseScaledBlockContract
        scaled_block = isinstance(block_contract, DenseScaledBlockContract)
        from .dense_unscaled_rms_block import DenseUnscaledRMSBlockContract
        unscaled_rms=isinstance(block_contract,DenseUnscaledRMSBlockContract)
        # The single-batch typed projection or full-module graph keeps its
        # original RMS boundaries. The plain residual topology does not
        # certify a different rounded primal for those graphs.
        typed_input_dropout = batch_size == 1 and any(
            projection.lora_dropout_source_module is not None
            and projection.dora_magnitude is None
            and projection.lora_a is not None and projection.lora_a.dtype == torch.float32
            for projection in canonical.layers[layer].projections
        )
        # Verified compact BF16 endpoints leave the entire decoder frozen.
        # Their original decoder uses the unscaled fused RMS primal.
        typed_module_roots = (batch_size == 1 and bool(getattr(canonical, 'additional_parameter_names', ()))
                              and not getattr(canonical, 'compact_bf16_joint_endpoints', False))
        compiled_unscaled_rms = unscaled_rms and not (typed_input_dropout or typed_module_roots)
        module_qk = module_causal_bucket is not None
        from .dense_interleaved_position_observation import InterleavedPositionObservation
        interleaved=interleaved_position_contract is not None
        cached=cached_position_contract is not None
        frozen_score = frozen_baddbmm_contract is not None
        if cached:
            from .dense_cached_split_position_observation import CachedSplitPositionObservation
            from .dense_cached_split_attention import CachedSplitAttentionContract
            if (not isinstance(cached_position_contract,CachedSplitPositionObservation)
                    or not isinstance(attention_execution_contract,CachedSplitAttentionContract)
                    or interleaved or frozen_score or cosine is not None or sine is not None
                    or not descriptor.rope.uses_rope or descriptor.head_dimension%32
                    or cached_position_contract.fused_layout!=fused_layout
                    or (cached_position_contract.observed_tokens,cached_position_contract.head_dimension,
                        cached_position_contract.rotary_dimension,cached_position_contract.query_heads,
                        cached_position_contract.kv_heads)!=(tokens,descriptor.head_dimension,
                            descriptor.rope.rotary_dimension,descriptor.attention_heads,descriptor.kv_heads)
                    or dict(attention_execution_contract.position_provenance)!=cached_position_contract.provenance()
                    or attention_execution_contract.query_scale_operations!=cached_position_contract.query_scale_operations
                    or attention_execution_contract.key_scale_operations!=cached_position_contract.key_scale_operations):
                raise ValueError('cached position requires actual per-layer geometry/provenance and distinct scalar owners')
        if frozen_score:
            from .dense_baddbmm_observation import DenseBaddbmmAttentionObservation
            if (not isinstance(frozen_baddbmm_contract,DenseBaddbmmAttentionObservation)
                    or interleaved or cosine is not None or sine is not None
                    or (frozen_baddbmm_contract.physical_tokens,frozen_baddbmm_contract.query_heads,
                        frozen_baddbmm_contract.kv_heads,frozen_baddbmm_contract.head_dimension) != (
                            tokens,descriptor.attention_heads,descriptor.kv_heads,descriptor.head_dimension)
                    or frozen_baddbmm_contract.batch_size != batch_size
                    or frozen_baddbmm_contract.arithmetic != attention_execution_contract
                    or frozen_baddbmm_contract.mask_contract != attention_mask_contract):
                raise ValueError('actual frozen baddbmm layer observation differs from its bucket/raw-QK consumer')
        if interleaved and (not isinstance(interleaved_position_contract,InterleavedPositionObservation)
                or not descriptor.rope.uses_rope
                or (interleaved_position_contract.observed_tokens,interleaved_position_contract.head_dimension,
                    interleaved_position_contract.rotary_dimension,interleaved_position_contract.query_heads,
                    interleaved_position_contract.kv_heads)!=
                    (tokens,descriptor.head_dimension,descriptor.rope.rotary_dimension,
                     descriptor.attention_heads,descriptor.kv_heads)):
            raise ValueError('dense inline position differs from actual per-layer physical geometry')
        eager=False
        if attention_execution_contract is not None:
            from .dense_attention_semantics import DenseAttentionExecutionContract
            if not isinstance(attention_execution_contract,DenseAttentionExecutionContract):
                raise ValueError('dense attention needs an observed execution contract')
            eager=attention_execution_contract.algorithm=='eager'
            if eager:
                from .dense_eager_mask import DenseEagerMaskContract
                attention_execution_contract.requires_bounded_eager()
                if not isinstance(attention_mask_contract,DenseEagerMaskContract):
                    raise ValueError('dense eager attention requires its actual observed mask consumer')
                expected_window=descriptor.attention_window if layer in descriptor.local_attention_layers else None
                attention_mask_contract.require_geometry(tokens=tokens,expected_window=expected_window)
                if ((descriptor.rope.uses_rope or descriptor.head_dimension%32)
                        and not (interleaved or frozen_score or cached or functional_split)):
                    raise ValueError('dense eager position/untiled head geometry is not yet represented')
            else:
                attention_execution_contract.requires_streamed_sdpa()
        if not eager and attention_mask_contract is not None:
            raise ValueError('SDPA must not receive an eager mask contract')
        if interleaved and not eager:
            raise ValueError('inline mixed position currently requires its represented eager owner')
        if cached and not eager:
            raise ValueError('cached position requires its explicit eager owner')
        if interleaved and (dict(attention_execution_contract.position_provenance)!=interleaved_position_contract.provenance()
                or attention_execution_contract.query_scale_operations or attention_execution_contract.query_scale_phases
                or any(dtype!=torch.float32 for dtype in (attention_execution_contract.score_operand_dtype,
                    attention_execution_contract.score_output_dtype,attention_execution_contract.softmax_input_dtype,
                    attention_execution_contract.softmax_output_dtype))):
            raise ValueError('inline position must retain actual table/helper provenance and FP32 score boundaries')
        if interleaved and descriptor.head_dimension%32:
            from .dense_head_geometry import DenseHeadGeometry
            if not interleaved_position_contract.split_prefix_tail:
                raise ValueError('padded inline position must own its actual split/concat derivative')
            for heads in (descriptor.attention_heads,descriptor.kv_heads):
                DenseHeadGeometry.tiled(heads=heads,logical_dimension=descriptor.head_dimension)
        if frozen_score and descriptor.head_dimension%32:
            from .dense_head_geometry import DenseHeadGeometry
            for heads in (descriptor.attention_heads,descriptor.kv_heads):
                DenseHeadGeometry.tiled(heads=heads,logical_dimension=descriptor.head_dimension)
        observed_scale=(descriptor.head_dimension**-.5 if attention_execution_contract is None else
                        attention_execution_contract.score_scale)
        self.layer = canonical.layers[layer]
        from .dense_compiled_frozen_profile import compiled_frozen_profile_matches
        import os
        self.compiled_frozen_frontend = bool(frozen_score and raw_affine_norm_profile is None
            and compiled_frozen_profile_matches(canonical,
                frozen_score_observed=frozen_score,
                requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
                device=device,dropout_controller=dropout_controller,other_numerical_contract=numerical_contract))
        roles = {p.role for p in self.layer.projections}
        ordinary_mlp = descriptor.mlp_kind == 'ordinary'
        if mlp_activation_contract is not None:
            from .dense_mlp_activation_observation import DenseMappedActivationObservation
            mapping = canonical.mapping.layers[layer]
            if (not ordinary_mlp or not isinstance(mlp_activation_contract,DenseMappedActivationObservation)
                    or (mlp_activation_contract.mlp_path,mlp_activation_contract.up_path,
                        mlp_activation_contract.down_path,mlp_activation_contract.hidden_features,
                        mlp_activation_contract.intermediate_features) != (
                            mapping.mlp_path,mapping.projection('mlp_up').path,
                            mapping.projection('mlp_down').path,descriptor.hidden_size,descriptor.intermediate_size)):
                raise ValueError('dense mapped activation differs from its actual ordinary MLP roles/geometry')
            if raw_affine_norm_profile is not None and raw_affine_norm_profile.sdk_loss_forward:
                from .dense_compiled_rectifier_expression import (
                    represents_compiled_rectifier, compiled_rectifier_expression)
                if represents_compiled_rectifier(mlp_activation_contract.expression):
                    mlp_activation_contract = replace(mlp_activation_contract,
                        expression=compiled_rectifier_expression(mlp_activation_contract.expression))
            if (numerical_contract is None and raw_affine_norm_profile is None
                    and centered_causal_bucket is None and module_causal_bucket is None):
                import os
                from .dense_compiled_activation_expression import select_compiled_activation_expression
                expression = select_compiled_activation_expression(mlp_activation_contract.expression,
                    requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),device=device)
                if expression is not mlp_activation_contract.expression:
                    mlp_activation_contract = replace(mlp_activation_contract,expression=expression)
        separate_gated_mlp = (descriptor.mlp_kind == 'swiglu' and descriptor.mlp_activation == 'silu'
                             and descriptor.gate_up_layout == 'separate')
        fused_gated_mlp = (descriptor.mlp_kind == 'swiglu' and descriptor.mlp_activation == 'silu'
                          and descriptor.gate_up_layout == 'fused')
        from .dense_fused_gate_up_observation import DenseFusedGateUpObservation
        if (fused_gated_mlp and not isinstance(fused_mlp_contract,DenseFusedGateUpObservation)
                or not fused_gated_mlp and fused_mlp_contract is not None):
            raise ValueError('fused dense MLP requires its actual mapped training caller observation')
        gated_mlp = separate_gated_mlp or fused_gated_mlp
        mlp_roles = ({'mlp_up','mlp_down'} if ordinary_mlp else
                     {'gate_up','down'} if fused_gated_mlp else {'gate','up','down'})
        fused = roles == {'qkv','o'} | mlp_roles
        separate = roles == {'q','k','v','o'} | mlp_roles
        partial = roles in ({'q','kv','o'} | mlp_roles, {'qk','v','o'} | mlp_roles)
        if partial:
            from .dense_partial_qkv_observation import PartialQKVObservation
            from .dense_partial_qkv_backward_observation import PartialQKVBackwardObservation
            if (not isinstance(partial_qkv_observation,PartialQKVObservation)
                    or partial_qkv_observation.layout is None
                    or not isinstance(partial_backward_observation,PartialQKVBackwardObservation)
                    or set(partial_qkv_observation.layout.widths)!=roles-({'o'}|mlp_roles)
                    or set(partial_backward_observation.projection_order)!=set(partial_qkv_observation.layout.widths)
                    or (partial_qkv_observation.layout.query_heads,partial_qkv_observation.layout.kv_heads,
                        partial_qkv_observation.layout.head_dimension)!=(descriptor.attention_heads,
                            descriptor.kv_heads,descriptor.head_dimension)
                    or partial_qkv_observation.consumer_kind!='eager'
                    or partial_qkv_observation.score_geometry!='flattened_mqa'
                    or not eager or descriptor.rope.uses_rope or interleaved or cached or frozen_score
                    or fused_layout is not None):
                raise ValueError('partial dense execution requires actual layout/arrival/flattened-consumer proof')
        elif partial_qkv_observation is not None or partial_backward_observation is not None:
            raise ValueError('ordinary fused/separate owners cannot receive a partial projection contract')
        post_norm = descriptor.block_norm_placement == 'post_norm'
        represented_block = (isinstance(block_contract,DensePostNormBlockContract) if post_norm else
                             isinstance(block_contract,DenseBlockContract))
        local_attention = descriptor.attention_window is not None or descriptor.local_attention_layers
        if (not eager and not centered or scaled_block or unscaled_rms) and local_attention:
            raise NotImplementedError('selected dense attention owner does not represent the actual local-attention mask')
        if (scaled_block or unscaled_rms) and fused_gated_mlp and not module_qk:
            raise NotImplementedError('fused gated MLP and sequential RMS require a qualified ordinary training adjoint')
        if module_qk:
            from .dense_module_qk_observation import ModuleQKCausalBucket
            if (not isinstance(module_causal_bucket,ModuleQKCausalBucket)
                    or not isinstance(block_contract,DenseUnscaledRMSBlockContract)
                    or descriptor.norm_kind!='rms_norm' or descriptor.attention_qk_norm!='rms_norm'
                    or descriptor.block_norm_placement!='sequential_pre_norm'
                    or not fused or not fused_gated_mlp or centered or eager or interleaved or cached or frozen_score
                    or dropout_controller is not None or projection_output_contracts
                    or fp32_split_position_contract is not None or promoted_split_position_contract is not None
                    or not descriptor.rope.uses_rope or descriptor.rope.rotary_dimension!=descriptor.head_dimension
                    or module_causal_bucket.observation.tokens!=tokens
                    or module_causal_bucket.observation.batch_size!=batch_size
                    or module_causal_bucket.observation.fused_layout!=fused_layout
                    or module_causal_bucket.observation.hidden_dimension!=descriptor.hidden_size
                    or module_causal_bucket.observation.execution!=attention_execution_contract
                    or any(norm is None or norm.native_caller is None for norm in (
                        self.layer.input_norm,self.layer.post_norm,self.layer.query_norm,self.layer.key_norm))):
                raise ValueError('module QK layer needs complete actual unscaled RMS/fused/physical-bucket authority')
            # Bind actual frozen affine/cache words and the conditional score
            # domain BEFORE projection uploads or native program allocation.
            from .dense_module_causal_domain import module_causal_domain
            module_causal_domain(module_causal_bucket,self.layer.query_norm,self.layer.key_norm,cosine,sine)
        if (descriptor.moe is not None or not (ordinary_mlp or gated_mlp)
                or not (descriptor.norm_kind == 'layer_norm' or descriptor.norm_kind == 'rms_norm' and (scaled_block or unscaled_rms))
                or descriptor.attention_qk_norm is not None and not module_qk
                or descriptor.block_norm_placement not in ('parallel_pre_norm','sequential_pre_norm','post_norm')
                or not represented_block or not (fused or separate or partial)
                or descriptor.rope.kind not in ('standard','scaled','none','learned_absolute','sinusoidal_absolute')
                or (fused and (not isinstance(fused_layout,FusedQKVLayout)
                    or (fused_layout.query_heads,fused_layout.kv_heads,fused_layout.head_dimension)
                       != (descriptor.attention_heads,descriptor.kv_heads,descriptor.head_dimension)))
                or (separate and fused_layout is not None)
                or descriptor.head_dimension <= 0 or tokens <= 0 or tokens%32
                or attention_scale != observed_scale):
            raise ValueError('ordinary dense layer semantics/geometry are not represented')
        if block_contract.parallel != (descriptor.block_norm_placement == 'parallel_pre_norm'):
            raise ValueError('observed residual contract differs from architecture placement')
        from .dense_native_layer_norm import validate_native_norm_state
        for norm in (self.layer.input_norm, self.layer.post_norm):
            if norm is not None and (norm.weight is None or norm.native_caller is not None):
                # Validate actual typed absent-affine semantics BEFORE device
                # construction. Other native norm callers remain fail-closed.
                validate_native_norm_state(norm, hidden_width=descriptor.hidden_size)
        self.descriptor,self.contract = descriptor,block_contract
        self.post_norm = post_norm
        self.attention_execution_contract=attention_execution_contract
        self.attention_mask_contract=attention_mask_contract
        self.interleaved_position_contract=interleaved_position_contract
        self.cached_position_contract=cached_position_contract
        self.frozen_baddbmm_contract=frozen_baddbmm_contract
        self.mlp_activation_contract=mlp_activation_contract
        self.fused_mlp_contract=fused_mlp_contract
        self.partial_qkv_observation=partial_qkv_observation
        self.partial_backward_observation=partial_backward_observation
        self.fp32_split_position_contract=fp32_split_position_contract
        self.bf16_split_position_contract=bf16_split_position_contract
        self.promoted_split_position_contract=promoted_split_position_contract
        self.centered_causal_bucket=centered_causal_bucket
        self.module_causal_bucket=module_causal_bucket
        if promoted_split_position_contract is not None:
            from .dense_promoted_split_position import PromotedSplitPositionContract
            if (not isinstance(promoted_split_position_contract, PromotedSplitPositionContract)
                    or not (scaled_block or unscaled_rms) or eager or interleaved or cached or frozen_score
                    or fp32_split_position_contract is not None or not descriptor.rope.uses_rope
                    or promoted_split_position_contract.head_dimension != descriptor.head_dimension
                    or descriptor.rope.rotary_dimension != descriptor.head_dimension
                    or dict(attention_execution_contract.position_provenance) != promoted_split_position_contract.provenance()):
                raise ValueError('promoted position needs its distinct actual scaled-block/full SDPA consumer authority')
        if (scaled_block or unscaled_rms) and any(norm is None or norm.native_caller is None
                                for norm in (self.layer.input_norm, self.layer.post_norm)):
            raise ValueError('scaled RMS layer requires actual typed norm callers, not staged/fake affine operands')
        if fp32_split_position_contract is not None:
            from .dense_fp32_split_position import FP32SplitPositionContract
            if (not isinstance(fp32_split_position_contract,FP32SplitPositionContract)
                    or eager or interleaved or cached or frozen_score
                    or not descriptor.rope.uses_rope
                    or fp32_split_position_contract.head_dimension!=descriptor.head_dimension
                    or descriptor.rope.rotary_dimension!=descriptor.head_dimension):
                raise NotImplementedError('FP32 split position requires its observed full-width SDPA contract')
        self.batch_size,self.sequence_length = batch_size,tokens
        # Standard batched Linear keeps its actual outer result view before
        # LoRA scale/add. Centered replay owns its separate, explicit source
        # group bindings and retains the established flat constructor context.
        self.outer_result_reshape = batch_size > 1 and not centered
        tokens = batch_size*tokens
        self.tokens,self.device,self.layout,self.scale = tokens,torch.device(device),fused_layout,attention_scale
        self.query_heads,self.kv_heads,self.head_dimension = descriptor.attention_heads,descriptor.kv_heads,descriptor.head_dimension
        self.destinations = DenseDestinations(device,namespace=namespace)
        self.partial_words=None
        if partial:
            from .dense_partial_qkv_words import DensePartialQKVWords
            self.partial_words=DensePartialQKVWords(layout=partial_qkv_observation.layout,
                tokens=tokens,device=device,destinations=self.destinations)
        self.dropout_controller=dropout_controller
        self.residual_dropout={}
        from .dense_output_dropout import DenseOutputDropoutContract
        if (not isinstance(projection_output_contracts,tuple)
                or any(not isinstance(contract,DenseOutputDropoutContract) for contract in projection_output_contracts)
                or len({contract.output_role for contract in projection_output_contracts})!=len(projection_output_contracts)
                or any(contract.output_role not in roles for contract in projection_output_contracts)):
            raise ValueError('dense layer needs actual unique projection-output dropout contracts')
        self.output_dropout_contracts=projection_output_contracts
        self.output_dropout={}
        if block_contract.dropout_sites or any(contract.sites for contract in projection_output_contracts):
            from .dense_dropout import DenseDropoutController,DenseDropoutOwner
            from .dense_compiled_dropout import CompiledTTDropoutController
            from .dense_phased_dropout import PhasedDropoutController
            if type(dropout_controller) is PhasedDropoutController:
                roster={site.identity:site for site in dropout_controller.frame().plan.sites}

                def factory(site, *, device, destinations):
                    source=roster.get(site.identity)
                    if (source is None or source.api!='functional_dropout' or source.torch_dtype!=site.dtype
                            or source.probability!=site.probability
                            or source.shape!=(batch_size,self.sequence_length,descriptor.hidden_size)):
                        raise ValueError('residual dropout differs from its observed original phased site')
                    return dropout_controller.owner(source,device=device,destinations=destinations,flattened=True)
            elif isinstance(dropout_controller,DenseDropoutController):
                factory=(dropout_controller.owner if isinstance(dropout_controller,CompiledTTDropoutController)
                         else DenseDropoutOwner)
            else:
                raise ValueError('observed residual dropout needs a shared explicit step authority')
            self.residual_dropout={site.identity:factory(site,device=device,destinations=self.destinations)
                                   for site in block_contract.dropout_sites}
            self.output_dropout={contract.output_role:tuple(factory(site,device=device,destinations=self.destinations)
                for site in contract.sites) for contract in projection_output_contracts if contract.sites}
        shared_attention_contract=attention_execution_contract
        previous_attention_contract=(shared_frozen_from.attention_execution_contract
            if isinstance(shared_frozen_from,DenseOrdinaryLayer) else None)
        shared_mask_contract=attention_mask_contract
        previous_mask_contract=(shared_frozen_from.attention_mask_contract
            if isinstance(shared_frozen_from,DenseOrdinaryLayer) else None)
        if (shared_mask_contract is not None and shared_mask_contract.producer_sha256 is not None
                and shared_mask_contract.shares_frozen_semantics(previous_mask_contract)):
            # Full masks were independently observed for EACH bucket. Only
            # projections/norms are shared; masks/attention destinations are
            # bucket-private. Fixed Boolean-table identity remains unchanged.
            shared_attention_contract=replace(shared_attention_contract,eager_mask_provenance=())
            previous_attention_contract=replace(previous_attention_contract,eager_mask_provenance=())
            previous_mask_contract=shared_mask_contract
        if (interleaved or cached) and isinstance(shared_frozen_from,DenseOrdinaryLayer):
            current_position=dict(shared_attention_contract.position_provenance)
            previous_position=dict(previous_attention_contract.position_provenance)
            current_position.pop('observed_tokens',None)
            previous_position.pop('observed_tokens',None)
            if current_position!=previous_position or not current_position:
                raise ValueError('shared frozen layer differs in actual inline positional tables/helper')
            shared_attention_contract=replace(shared_attention_contract,position_provenance=tuple(current_position.items()))
            previous_attention_contract=replace(previous_attention_contract,position_provenance=tuple(previous_position.items()))
        if module_qk and isinstance(shared_frozen_from,DenseOrdinaryLayer):
            previous_bucket=shared_frozen_from.module_causal_bucket
            if previous_bucket is None or previous_bucket.semantic_identity()!=module_causal_bucket.semantic_identity():
                raise ValueError('shared frozen module QK layer changed actual norm/position/mask/GQA semantics')
            shared_attention_contract=replace(shared_attention_contract,position_provenance=())
            previous_attention_contract=replace(previous_attention_contract,position_provenance=())
        elif isinstance(shared_frozen_from,DenseOrdinaryLayer) and shared_frozen_from.module_causal_bucket is not None:
            raise ValueError('shared frozen module QK layer cannot lose its actual bucket owner')
        if shared_frozen_from is not None and (
                not isinstance(shared_frozen_from,DenseOrdinaryLayer)
                or shared_frozen_from.layer is not self.layer or shared_frozen_from.device!=self.device
                or shared_frozen_from.contract!=block_contract or shared_frozen_from.layout!=fused_layout
                or previous_attention_contract!=shared_attention_contract
                or previous_mask_contract!=shared_mask_contract
                or shared_frozen_from.output_dropout_contracts!=projection_output_contracts
                or shared_frozen_from.mlp_activation_contract!=mlp_activation_contract
                or shared_frozen_from.compiled_frozen_frontend!=self.compiled_frozen_frontend
                or shared_frozen_from.fused_mlp_contract!=fused_mlp_contract
                or shared_frozen_from.partial_qkv_observation!=partial_qkv_observation
                or shared_frozen_from.partial_backward_observation!=partial_backward_observation
                or shared_frozen_from.descriptor.semantic_fingerprint!=descriptor.semantic_fingerprint
                or shared_frozen_from.promoted_split_position_contract!=promoted_split_position_contract
                or shared_frozen_from.fp32_split_position_contract!=fp32_split_position_contract
                or shared_frozen_from.bf16_split_position_contract!=bf16_split_position_contract
                or shared_frozen_from.centered_norm_contract!=centered_norm_contract):
            raise ValueError('shared frozen layer must match the canonical layer, semantics and device')
        if shared_frozen_from is not None and centered and (
                shared_frozen_from.centered_causal_bucket is None or
                shared_frozen_from.centered_causal_bucket.semantic_identity()!=centered_causal_bucket.semantic_identity()):
            raise ValueError('shared frozen centered layer changed actual position/window semantics')
        if shared_frozen_from is not None and frozen_score:
            previous = shared_frozen_from.frozen_baddbmm_contract
            fields = ('query_heads','kv_heads','head_dimension','alpha','beta','producer_sha256')
            if previous is None or any(getattr(previous,name)!=getattr(frozen_baddbmm_contract,name) for name in fields):
                raise ValueError('shared frozen layer differs in actual baddbmm producer/scalar semantics')
        elif shared_frozen_from is not None and shared_frozen_from.frozen_baddbmm_contract is not None:
            raise ValueError('shared frozen baddbmm layer cannot lose its actual score owner')
        grouped_widths = {}
        if (separate or partial)and all(p.lora_a is not None for p in self.layer.projections
                if p.role in('q','k','v','qk','kv')):
            from tt_finetune.kernels.interleaved_matmul_contract import shared_lhs_projection_widths
            qkv = tuple(self.layer.projection(role) for role in (
                partial_qkv_observation.layout.projection_order if partial else ('q','k','v')))
            if (len({p.logical_rank for p in qkv}) != 1 or len({p.lora_scale for p in qkv}) != 1
                    or len({p.bias is not None for p in qkv}) != 1):
                raise ValueError('mixed separate-QKV rank/scale/bias grouping needs an explicit numerical contract')
            widths = shared_lhs_projection_widths(output_features=tuple(p.weight_out_in.shape[0] for p in qkv),
                logical_rank=qkv[0].logical_rank,scale=qkv[0].lora_scale,base_has_bias=qkv[0].bias is not None,
                outer_result_reshape=self.outer_result_reshape)
            grouped_widths = {p.role:dict(reference_base_width=w[0],reference_rank_width=w[1])
                              for p,w in zip(qkv,widths,strict=True)}
        elif separate or partial:
            # A real frozen K is still a source common-LHS base matmul. Only
            # present adapters contribute A matmuls to that compiler group.
            # Keep the established all-active branch above unchanged.
            qkv = tuple(self.layer.projection(role) for role in (
                partial_qkv_observation.layout.projection_order if partial else ('q','k','v')))
            active = tuple(p for p in qkv if p.lora_a is not None)
            literal = all(p.weight_out_in.dtype == torch.bfloat16 and p.source_storage_layout == 'out_in'
                and (p.lora_a is None or (p.lora_a.dtype == torch.bfloat16
                    and p.lora_b is not None and p.lora_b.dtype == torch.bfloat16))
                and all(getattr(p,name,None) is None for name in (
                    'dora_magnitude','ia3_scale','trainable_source_module','lora_dropout_source_module')) for p in qkv)
            if active and literal:
                if (len({p.logical_rank for p in active}) != 1 or len({p.lora_scale for p in active}) != 1
                        or len({p.bias is not None for p in qkv}) != 1):
                    raise ValueError('mixed separate-QKV rank/scale/bias grouping needs an explicit numerical contract')
                from tt_finetune.kernels.interleaved_matmul_contract import shared_lhs_projection_widths
                widths = shared_lhs_projection_widths(output_features=tuple(p.weight_out_in.shape[0] for p in qkv),
                    logical_rank=active[0].logical_rank,scale=active[0].lora_scale,
                    base_has_bias=qkv[0].bias is not None,adapter_active=tuple(p.lora_a is not None for p in qkv),
                    outer_result_reshape=self.outer_result_reshape)
                grouped_widths = {p.role:dict(reference_base_width=w[0],
                    reference_rank_width=w[1] if p.lora_a is not None else None)
                    for p,w in zip(qkv,widths,strict=True)}
        from .dense_compiled_dropout import uses_compiled_postnorm_profile
        from .dense_compiled_prenorm_profile import uses_compiled_prenorm_profile
        compiled_stochastic = uses_compiled_postnorm_profile(dropout_controller) or uses_compiled_prenorm_profile(dropout_controller)
        self.projections = {}
        for p in self.layer.projections:
            if not ordinary_mlp and p.role in mlp_roles:continue
            base_contract=(dropout_controller.linear_base_for(layer,p.role)
                if compiled_stochastic and self.device.type=='xla' else None)
            projection_owner,base_options=DenseProjectionOwner,{}
            if p.trainable_source_module is not None:
                from .dense_full_module_projection import DenseFullModuleProjection
                projection_owner,base_options=DenseFullModuleProjection,dict(
                    caller_shape=(self.batch_size,self.sequence_length,p.weight_out_in.shape[1]))
            elif p.lora_a is None:
                from .dense_single_path_projection import DenseSinglePathProjection
                projection_owner,base_options=DenseSinglePathProjection,dict(
                    caller_shape=(self.batch_size,self.sequence_length,p.weight_out_in.shape[1]))
            elif p.lora_dropout_source_module is not None and p.dora_magnitude is None:
                if base_contract is not None:
                    raise ValueError('LoRA coefficient dropout cannot replace an unobserved promoted base tape')
                from .dense_lora_input_dropout import DenseLoRAInputDropoutProjection
                projection_owner,base_options=DenseLoRAInputDropoutProjection,dict(
                    caller_shape=(self.batch_size,self.sequence_length,p.weight_out_in.shape[1]))
            elif p.dora_magnitude is not None:
                if base_contract is not None:
                    raise ValueError('DoRA promoted linear caller needs its separately observed precision tape')
                from .dense_dora_projection import DenseDoRAProjection
                projection_owner,base_options=DenseDoRAProjection,dict(
                    caller_shape=(self.batch_size,self.sequence_length,p.weight_out_in.shape[1]))
            elif base_contract is not None:
                from .dense_compiled_fp32_base_projection import DenseCompiledFP32BaseProjection
                projection_owner,base_options=DenseCompiledFP32BaseProjection,dict(base_contract=base_contract)
                if uses_compiled_prenorm_profile(dropout_controller) and p.role=='mlp_up':
                    from .dense_compiled_affine_caller import DenseCompiledAffineBaseProjection
                    projection_owner=DenseCompiledAffineBaseProjection
            elif compiled_stochastic and self.device.type=='xla' and p.role in ('mlp_up','mlp_down'):
                raise ValueError('compiled post-norm profile lacks its actual observed linear-base boundary')
            self.projections[p.role]=projection_owner(p,tokens=tokens,device=device,destinations=self.destinations,
                shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.projections[p.role],
                **grouped_widths.get(p.role,{}),**base_options)
        self.gated_mlp = None
        if gated_mlp:
            if fused_gated_mlp:
                from .dense_fused_gated_mlp import DenseFusedGatedMLP
                owner = DenseFusedGatedMLP
                observed = dict(observation=fused_mlp_contract)
            else:
                from .dense_gated_mlp import DenseGatedMLP
                owner, observed = DenseGatedMLP, {}
            self.gated_mlp = owner(canonical,layer=layer,tokens=tokens,device=device,
                namespace=namespace,destinations=self.destinations,
                **(dict(batch_size=self.batch_size,outer_result_reshape=self.outer_result_reshape)
                   if not fused_gated_mlp and not centered else
                   dict(batch_size=self.batch_size)if any(p.dora_magnitude is not None or p.lora_a is None or p.lora_dropout_source_module is not None for p in self.layer.projections)else{}),
                shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.gated_mlp,**observed)
        self.norms = {}
        self.native_norms = {}
        from .dense_compiled_dropout import uses_compiled_postnorm_profile, build_compiled_postnorm_norm
        for slot,norm in (('input',self.layer.input_norm),('post',self.layer.post_norm)):
            if norm is not None:
                if uses_compiled_prenorm_profile(dropout_controller) and self.device.type == 'xla':
                    self.native_norms[slot] = dropout_controller.build_norm(norm,
                        rows=tokens,device=device,destinations=self.destinations,prefix='compiled_prenorm_affine.'+slot,
                        linear_caller=slot==block_contract.mlp_norm,
                        shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.native_norms[slot])
                elif uses_compiled_postnorm_profile(dropout_controller) and self.device.type == 'xla':
                    self.native_norms[slot] = build_compiled_postnorm_norm(norm,controller=dropout_controller,
                        rows=tokens,device=device,destinations=self.destinations,prefix='compiled_postnorm_affine.'+slot,
                        shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.native_norms[slot])
                elif numerical_contract in ('architecture_safe_compiled_tt_affine_pre_norm_replay',
                        'architecture_safe_compiled_tt_parallel_affine_replay'):
                    from .dense_compiled_affine_norm import DenseCompiledAffineNorm
                    self.native_norms[slot] = DenseCompiledAffineNorm(norm, rows=tokens,
                        device=device, destinations=self.destinations,
                        prefix=('compiled_parallel_affine.' if numerical_contract ==
                            'architecture_safe_compiled_tt_parallel_affine_replay' else 'compiled_affine.')+slot,
                        join_gradient_source_retirement=(numerical_contract ==
                            'architecture_safe_compiled_tt_affine_pre_norm_replay'),
                        shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.native_norms[slot])
                elif self.compiled_frozen_frontend:
                    from .dense_compiled_affine_norm import DenseCompiledAffineNorm
                    self.native_norms[slot] = DenseCompiledAffineNorm(norm, rows=tokens,
                        device=device,destinations=self.destinations,prefix='compiled_frozen_affine.'+slot,
                        shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.native_norms[slot])
                elif raw_affine_norm_profile is not None:
                    self.native_norms[slot]=raw_affine_norm_profile.build(norm,rows=tokens,device=device,
                        destinations=self.destinations,prefix='raw_compiled_affine.'+slot)
                elif unscaled_rms_batch:
                    from .dense_unscaled_rms_batch import DenseBatchedUnscaledRMSNorm
                    self.native_norms[slot]=DenseBatchedUnscaledRMSNorm(norm.native_caller,norm.weight,
                        rows=tokens,batch_size=self.batch_size,sequence_length=self.sequence_length,
                        device=device,destinations=self.destinations,prefix='unscaled_batch_rms.'+slot)
                elif norm.native_caller is not None:
                    from .dense_native_layer_norm import build_native_norm
                    from .dense_unscaled_rms_batch import ORIGINAL_PRIMAL_CONTRACT
                    from .dense_compiled_module_position import CompiledModuleChunkPositionContract
                    literal_module = (module_qk and isinstance(module_causal_bucket.observation.position,
                        CompiledModuleChunkPositionContract))
                    if literal_module:
                        from .dense_module_causal_domain import _bounded_rms
                        _bounded_rms(norm.native_caller)
                    # Physical-row identity operands/checkpoints are bucket
                    # private even when immutable projection weights are shared.
                    self.native_norms[slot] = build_native_norm(norm,
                        rows=tokens,device=device,destinations=self.destinations,prefix='native_norm.'+slot,
                        **(dict(execution_contract='recorded_compiled_nonaffine', adjoint_boundary='caller',
                                **(dict(caller_batch_size=batch_size) if nonaffine_pre_norm_batch else {}))
                            if numerical_contract is not None else
                            dict(execution_contract=ORIGINAL_PRIMAL_CONTRACT)
                            if compiled_unscaled_rms and not module_qk else
                            dict(execution_contract=centered_norm_contract,
                                **(dict(caller_batch_size=batch_size) if centered_batch else {})) if centered_norm_contract is not None else
                            dict(execution_contract='recorded_caller_checkpoints',
                                **(dict(caller_batch_size=batch_size) if module_batch else {})) if literal_module else {}))
                elif shared_frozen_from is None:
                    from .segmented_resident_engine import stream_initialized_input

                    beta = torch.zeros_like(norm.weight) if norm.bias is None else norm.bias
                    self.norms[slot] = (
                        stream_initialized_input(f"dense.ordinary_norm.{slot}.weight", norm.weight, device),
                        stream_initialized_input(f"dense.ordinary_norm.{slot}.bias", beta, device),
                        norm.epsilon,
                    )
                else:
                    self.norms[slot] = shared_frozen_from.norms[slot]
        norm_slots=({block_contract.attention_post_norm,block_contract.mlp_post_norm} if post_norm else
                    {block_contract.attention_norm,block_contract.mlp_norm})
        if not norm_slots <= self.norms.keys() | self.native_norms.keys():
            raise ValueError('observed block consumes a missing normalization slot')
        if uses_compiled_prenorm_profile(dropout_controller) and self.device.type=='xla':
            self.projections['mlp_up'].bind_affine_caller(self.native_norms[block_contract.mlp_norm])
        if descriptor.rope.uses_rope and not interleaved and not frozen_score and not cached and not (
                centered and centered_causal_bucket.position is None):
            rotary = descriptor.rope.rotary_dimension
            shared_position_table = (affine_gated_batch or raw_gqa_batch or centered_batch or parallel_batch
                                     or module_batch or unscaled_rms_batch or nonaffine_pre_norm_batch or functional_split)
            position_tokens = self.sequence_length if shared_position_table else tokens
            if (rotary <= 0 or rotary%2 or cosine is None or sine is None
                    or cosine.shape != (1, position_tokens, rotary) or sine.shape != cosine.shape
                    or cosine.dtype != (centered_causal_bucket.table_dtype if centered else
                        module_causal_bucket.observation.position.table_dtype if module_qk else
                        promoted_split_position_contract.table_dtype if promoted_split_position_contract is not None
                        else torch.bfloat16 if fp32_split_position_contract is None else torch.float32)
                    or sine.dtype != cosine.dtype):
                raise ValueError('dense layer needs actual BF16 tables for its represented split-half position contract')
            # Module positions own their real per-head tables. Do not create
            # an unused second generic rotary upload beside those owners.
            if module_qk or centered_position_factory is not None or bf16_split_position_contract is not None:
                self.cosine, self.sine = None, None
            else:
                from .segmented_resident_engine import stream_initialized_input
                self.cosine = stream_initialized_input("dense.rotary.cosine", cosine, device)
                self.sine = stream_initialized_input("dense.rotary.sine", sine, device)
        else:
            if cosine is not None or sine is not None:
                raise ValueError('unrotated attention must not apply fake identity rotary tables')
            self.cosine = self.sine = None
        self.pending = None
        if cached:
            from .dense_cached_affine_norm import prepare_cached_affine_layer_norms
            prepare_cached_affine_layer_norms(self)
        self.generation = 0
        self.partial_rope = None
        self.logical_head_attention = None
        self.eager_attention = None
        from .dense_head_attention import observed_streamed_statistics_precision
        from .dense_source_math_gqa_attention import has_observed_source_math_gqa_call
        # This is a TT-native precision policy, not a replacement CPU oracle
        # or checkpoint layout. Preserve the established host-reference seam.
        statistics_precision=(observed_streamed_statistics_precision(attention_execution_contract)
                              if self.device.type=='xla' else 'sdk')
        from .dense_compiled_dropout import uses_compiled_postnorm_profile
        if uses_compiled_prenorm_profile(dropout_controller) and self.device.type == 'xla':
            if post_norm or self.cosine is not None or self.sine is not None:
                raise ValueError('compiled prenorm stochastic profile cannot replace a different numerical owner')
            self.logical_head_attention = dropout_controller.build_attention(query_heads=self.query_heads,
                kv_heads=self.kv_heads,logical_dimension=self.head_dimension,tokens=self.sequence_length,
                scale=attention_scale,cosine=None,sine=None,device=device,destinations=self.destinations,
                execution_contract=attention_execution_contract,statistics_precision='sdk')
        elif uses_compiled_postnorm_profile(dropout_controller) and self.device.type == 'xla':
            if not post_norm or self.cosine is not None or self.sine is not None:
                raise ValueError('compiled post-norm profile cannot replace an unrelated numerical owner')
            from .dense_two_axis_bf16_attention import compiled_bf16_attention_owner_class
            self.logical_head_attention = compiled_bf16_attention_owner_class()(query_heads=self.query_heads,
                kv_heads=self.kv_heads,logical_dimension=self.head_dimension,tokens=tokens,
                scale=attention_scale,cosine=None,sine=None,device=device,destinations=self.destinations,
                execution_contract=attention_execution_contract,statistics_precision='sdk')
        elif numerical_contract == 'original_compiled_tt_pre_norm_replay':
            from .dense_two_axis_resident_replay_attention import build_compiled_replay_attention
            self.logical_head_attention = build_compiled_replay_attention(numerical_contract=numerical_contract,
                query_heads=self.query_heads,
                kv_heads=self.kv_heads,logical_dimension=self.head_dimension,tokens=self.sequence_length,
                scale=attention_scale,cosine=cosine,sine=sine,device=device,destinations=self.destinations,
                execution_contract=attention_execution_contract,statistics_precision='sdk',
                fp32_split_contract=fp32_split_position_contract,
                replay_position_contract='bf16_heads',
                **(dict(batch_size=batch_size) if nonaffine_pre_norm_batch else {}))
        elif numerical_contract == 'architecture_safe_compiled_tt_parallel_affine_replay':
            from .dense_compiled_padded_attention import compiled_parallel_attention_owner_class
            from .dense_aligned_partial_position import aligned_partial_split_contract
            attention_owner = compiled_parallel_attention_owner_class(self.head_dimension)
            from .dense_two_axis_compiled_fp32_attention import parallel_attention_memory_owner_class
            attention_owner = parallel_attention_memory_owner_class(attention_owner)
            self.logical_head_attention = attention_owner(query_heads=self.query_heads,
                kv_heads=self.kv_heads,logical_dimension=self.head_dimension,
                tokens=self.sequence_length if parallel_batch else tokens,
                scale=attention_scale,cosine=cosine,sine=sine,device=device,destinations=self.destinations,
                execution_contract=attention_execution_contract,statistics_precision='sdk',
                loss_forward_contract='compiled_tt_split_root_scale',
                aligned_partial_split_contract=aligned_partial_split_contract(
                    logical_dimension=self.head_dimension,physical_dimension=(self.head_dimension+31)//32*32,
                    rotary_dimension=descriptor.rope.rotary_dimension),
                **(dict(batch_size=batch_size) if parallel_batch else {}))
        elif raw_affine_norm_profile is not None and raw_affine_norm_profile.sdk_loss_forward:
            from .dense_sdk_loss_forward_attention import DenseSDKLossForwardAttention
            raw_affine_norm_profile.validate_attention(layer,attention_execution_contract)
            attention_owner=DenseSDKLossForwardAttention
            if raw_affine_norm_profile.compiled_gqa_adjoint:
                from .dense_sdk_loss_compiled_gqa import DenseSDKLossCompiledGQA
                attention_owner=DenseSDKLossCompiledGQA
                if self.device.type=='xla':
                    # Preserve CPU semantic preflight; never use it as a
                    # device fallback when the requested compact owner rejects.
                    from .dense_two_axis_raw_gqa_attention import raw_gqa_attention_memory_owner_class
                    attention_owner=raw_gqa_attention_memory_owner_class()
            self.logical_head_attention=attention_owner(query_heads=self.query_heads,
                kv_heads=self.kv_heads,logical_dimension=self.head_dimension,
                tokens=self.sequence_length if raw_gqa_batch else tokens,
                scale=attention_scale,cosine=cosine,sine=sine,device=device,destinations=self.destinations,
                execution_contract=attention_execution_contract,statistics_precision='fp32-scratch-adjoint-v2',
                aligned_partial_split_contract=raw_affine_norm_profile.aligned_partial_position_contract,
                **(dict(batch_size=batch_size) if raw_gqa_batch else {}))
            if getattr(self.logical_head_attention,'checkpoint_bound_destination_lifetime',False):
                self.checkpoint_bound_destination_lifetime=True
        elif module_qk:
            from .dense_module_qk_head_attention import DenseModuleQKHeadAttention
            attention_owner=DenseModuleQKHeadAttention
            if self.device.type=='xla':
                # CPU structural preflight owns the observed CPU semantics,
                # not a compiled position/device owner. XLA never retries it.
                from .dense_two_axis_module_attention import module_attention_memory_owner_class
                attention_owner=module_attention_memory_owner_class()
            self.logical_head_attention=attention_owner(bucket=module_causal_bucket,
                query_norm=self.layer.query_norm,key_norm=self.layer.key_norm,cosine=cosine,sine=sine,
                device=device,destinations=self.destinations)
        elif centered:
            from .dense_promoted_interleaved_head_attention import DensePromotedInterleavedHeadAttention
            self.logical_head_attention = DensePromotedInterleavedHeadAttention(query_heads=self.query_heads,
                kv_heads=self.kv_heads, dimension=self.head_dimension, tokens=self.sequence_length,
                cosine=cosine, sine=sine, bucket_contract=centered_causal_bucket,
                execution_contract=attention_execution_contract, device=device, destinations=self.destinations,
                **(dict(batch_size=batch_size) if batch_size!=1 else {}),
                **(dict(centered_position_factory=centered_position_factory,canonical=canonical,layer_index=layer)
                    if centered_position_factory is not None else {}))
        elif promoted_split_position_contract is not None:
            from .dense_promoted_head_attention import DensePromotedHeadAttention
            self.logical_head_attention = DensePromotedHeadAttention(query_heads=self.query_heads,
                kv_heads=self.kv_heads, dimension=self.head_dimension, tokens=tokens,
                cosine=cosine, sine=sine, position_contract=promoted_split_position_contract,
                execution_contract=attention_execution_contract, device=device, destinations=self.destinations)
        elif eager:
            if numerical_contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay':
                from .dense_bounded_compiled_eager_attention import compiled_eager_attention_owner_class
                self.eager_attention = compiled_eager_attention_owner_class()(query_heads=self.query_heads,
                    kv_heads=self.kv_heads, dimension=self.head_dimension, tokens=self.sequence_length,
                    **(dict(batch_size=batch_size) if batch_size != 1 else {}),
                    contract=attention_execution_contract, mask_contract=attention_mask_contract,
                    device=device, destinations=self.destinations)
            elif partial:
                from .dense_flattened_mqa_layer_attention import DenseFlattenedMQALayerAttention
                self.eager_attention=DenseFlattenedMQALayerAttention(observation=partial_qkv_observation,
                    tokens=tokens,contract=attention_execution_contract,mask_contract=attention_mask_contract,
                    device=device,destinations=self.destinations,dropout_controller=dropout_controller)
            elif frozen_score:
                from .dense_baddbmm_layer_attention import DenseFrozenBaddbmmLayerAttention
                attention_owner=DenseFrozenBaddbmmLayerAttention
                if self.head_dimension%32 and not self.compiled_frozen_frontend:
                    from .dense_padded_baddbmm_layer_attention import DensePaddedFrozenBaddbmmLayerAttention
                    attention_owner=DensePaddedFrozenBaddbmmLayerAttention
                self.eager_attention=attention_owner(observation=frozen_baddbmm_contract,
                    tokens=self.sequence_length,device=device,destinations=self.destinations,dropout_controller=dropout_controller,
                    **(dict(compiled_frontend=True) if self.compiled_frozen_frontend else {}))
            elif cached:
                from .dense_cached_split_attention import DenseCachedSplitEagerAttention
                self.eager_attention=DenseCachedSplitEagerAttention(position=cached_position_contract,
                    tokens=tokens,contract=attention_execution_contract,mask_contract=attention_mask_contract,
                    device=device,destinations=self.destinations,dropout_controller=dropout_controller)
            elif interleaved:
                from .dense_interleaved_eager_attention import DenseInterleavedEagerAttention
                attention_owner=DenseInterleavedEagerAttention
                if self.head_dimension%32:
                    from .dense_padded_interleaved_eager_attention import DensePaddedInterleavedEagerAttention
                    attention_owner=DensePaddedInterleavedEagerAttention
                self.eager_attention=attention_owner(position=interleaved_position_contract,
                    tokens=self.sequence_length if shared_affine_batch else tokens,
                    contract=attention_execution_contract,mask_contract=attention_mask_contract,
                    device=device,destinations=self.destinations,dropout_controller=dropout_controller,
                    **(dict(batch_size=batch_size) if shared_affine_batch else {}))
            else:
                from .dense_eager_layer_attention import DenseEagerLayerAttention
                self.eager_attention=DenseEagerLayerAttention(query_heads=self.query_heads,kv_heads=self.kv_heads,
                    dimension=self.head_dimension,tokens=self.sequence_length if functional_split else tokens,
                    contract=attention_execution_contract,
                    mask_contract=attention_mask_contract,device=device,destinations=self.destinations,
                    dropout_controller=dropout_controller,host_attention_probe=host_attention_probe,
                    **(dict(batch_size=batch_size,split_position=(bf16_split_position_contract,cosine,sine))
                        if functional_split else {}))
        elif (unscaled_rms_batch or compiled_unscaled_rms and self.device.type=='xla'
                and numerical_contract is None and self.query_heads>self.kv_heads
                and fp32_split_position_contract is None and bf16_split_position_contract is None
                and descriptor.rope.rotary_dimension==self.head_dimension
                and attention_execution_contract is not None
                and attention_execution_contract.algorithm=='sdpa'
                and not attention_execution_contract.query_scale_operations
                and attention_mask_contract is None
                and has_observed_source_math_gqa_call(attention_execution_contract,
                    query_heads=self.query_heads,kv_heads=self.kv_heads)):
            # Actual OriginalTT source widens before GQA, retains FP32 QK/PV,
            # and reduces repeated adjoints before BF16 for every positive B.
            # The distinct canonical BF16 Flash owner remains unchanged.
            from .dense_source_math_gqa_attention import SOURCE_MATH_GQA_CONTRACT
            from .dense_unscaled_rms_batch import DenseBatchedUnscaledRMSAttention
            self.logical_head_attention=DenseBatchedUnscaledRMSAttention(batch_size=batch_size,
                query_heads=self.query_heads,kv_heads=self.kv_heads,logical_dimension=self.head_dimension,
                tokens=self.sequence_length,scale=attention_scale,cosine=cosine,sine=sine,device=device,
                destinations=self.destinations,execution_contract=attention_execution_contract,
                statistics_precision='fp32-scratch-adjoint-v2',
                source_execution_contract=SOURCE_MATH_GQA_CONTRACT)
            self.checkpoint_bound_destination_lifetime=True
        elif affine_gated_batch:
            from .dense_batched_affine_gated_attention import DenseBatchedTwoAxisAffineGatedAttention
            self.logical_head_attention=DenseBatchedTwoAxisAffineGatedAttention(batch_size=batch_size,
                query_heads=self.query_heads,kv_heads=self.kv_heads,logical_dimension=self.head_dimension,
                tokens=self.sequence_length,scale=attention_scale,cosine=cosine,sine=sine,
                device=device,destinations=self.destinations,execution_contract=attention_execution_contract,
                statistics_precision='fp32-scratch-adjoint-v2')
        elif (fp32_split_position_contract is not None or bf16_split_position_contract is not None
                or statistics_precision!='sdk' or descriptor.head_dimension%64 or (attention_execution_contract is not None
                and not attention_execution_contract.uses_existing_implicit_owner(descriptor.head_dimension))):
            from .dense_head_attention import DenseLogicalHeadAttention
            self.logical_head_attention = DenseLogicalHeadAttention(
                query_heads=self.query_heads,kv_heads=self.kv_heads,logical_dimension=self.head_dimension,
                tokens=self.sequence_length if postnorm_batch else tokens,
                scale=attention_scale,cosine=cosine,sine=sine,
                device=device,destinations=self.destinations,execution_contract=attention_execution_contract,
                statistics_precision=statistics_precision,fp32_split_contract=fp32_split_position_contract,
                bf16_split_contract=bf16_split_position_contract,
                **(dict(batch_size=batch_size) if postnorm_batch else {}))
        elif descriptor.rope.uses_rope and self.device.type == 'xla':
            from .dense_position import FullWidthPartialRope
            self.partial_rope = FullWidthPartialRope(cosine,sine,head_dimension=descriptor.head_dimension,
                device=device,destinations=self.destinations)

    @classmethod
    def from_model(cls,model,canonical,*,layer,tokens,device,cosine,sine,namespace=0,shared_frozen_from=None,
                   dropout_controller=None,external_mask_observations=None,mlp_activation_contract=None,
                   numerical_contract=None,raw_affine_norm_profile=None,four_norm_profile=None,
                   cached_key_scalar_precision=None,centered_norm_contract=None,batch_size=1,
                   centered_position_factory=None,affine_gated_batch_selection=None,scaled_rms_batch_selection=None,
                   shared_affine_batch_selection=None,unscaled_rms_batch_selection=None,
                   host_attention_probe=False,original_mask_inputs=None,attention_mask=None):
        if (original_mask_inputs is None) != (attention_mask is None):
            raise ValueError('A frame-bound original attention mask needs both observation and input words')
        if original_mask_inputs is not None and (numerical_contract is not None or
                canonical.architecture.norm_kind!='rms_norm' or canonical.architecture.block_norm_placement!='sequential_pre_norm'
                or canonical.architecture.attention_qk_norm is not None or batch_size!=1 or any(
                    value is not None for value in (raw_affine_norm_profile,four_norm_profile,cached_key_scalar_precision,
                        centered_norm_contract,centered_position_factory,affine_gated_batch_selection,
                        scaled_rms_batch_selection,shared_affine_batch_selection,unscaled_rms_batch_selection,
                        dropout_controller,mlp_activation_contract)) or external_mask_observations):
            raise ValueError('Unrepresented physical-frame binding for this original decoder')
        if centered_norm_contract is not None:
            from .dense_centered_norm_contract import centered_norm_checkpoint_identity
            centered_norm_checkpoint_identity(canonical,contract=centered_norm_contract,sequence_buckets=(tokens,))
        if numerical_contract not in (None, 'original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay',
                'original_tt_safe_streamed_branch_reported_checkpoints_v1',
                'architecture_safe_compiled_tt_affine_pre_norm_replay',
                'architecture_safe_compiled_tt_parallel_affine_replay'):
            raise ValueError('unknown dense layer numerical contract')
        if numerical_contract in ('architecture_safe_compiled_tt_affine_pre_norm_replay',
                'architecture_safe_compiled_tt_parallel_affine_replay'):
            from tt_finetune.integration.stable_layer_norm import StableLayerNorm
            for norm in (canonical.layers[layer].input_norm, canonical.layers[layer].post_norm):
                if norm is None or type(model.get_submodule(norm.path)) not in (torch.nn.LayerNorm, StableLayerNorm):
                    raise ValueError('compiled affine candidate requires actual standard/stable affine norm semantics')
        if numerical_contract in ('original_compiled_tt_branch_replay','original_tt_safe_streamed_branch_reported_checkpoints_v1') and canonical.architecture.block_norm_placement != 'branch_post_norm':
            raise NotImplementedError('compiled branch replay does not own this actual block semantic')
        from .dense_module_qk_rms_layer import is_module_qk_rms_state,DenseModuleQKRMSLayer
        if is_module_qk_rms_state(canonical):
            return DenseModuleQKRMSLayer.from_model(model,canonical,layer=layer,tokens=tokens,device=device,
                cosine=cosine,sine=sine,namespace=namespace,shared_frozen_from=shared_frozen_from,
                dropout_controller=dropout_controller,external_mask_observations=external_mask_observations,
                **(dict(batch_size=batch_size) if batch_size!=1 else {}))
        from .dense_centered_parallel_layer import is_centered_parallel_state, DenseCenteredParallelLayer
        if is_centered_parallel_state(canonical):
            return DenseCenteredParallelLayer.from_model(model, canonical, layer=layer, tokens=tokens, device=device,
                cosine=cosine, sine=sine, namespace=namespace, shared_frozen_from=shared_frozen_from,
                dropout_controller=dropout_controller, external_mask_observations=external_mask_observations,
                **(dict(batch_size=batch_size) if batch_size!=1 else {}),
                **(dict(centered_norm_contract=centered_norm_contract) if centered_norm_contract is not None else {}),
                **(dict(centered_position_factory=centered_position_factory) if centered_position_factory is not None else {}))
        if centered_norm_contract is not None:
            raise ValueError('literal centered norm cannot select an unrelated decoder path')
        if (canonical.architecture.norm_kind == 'rms_norm'
                and canonical.architecture.block_norm_placement == 'sequential_pre_norm'):
            from .dense_sequential_rms_state import observe_sequential_rms_block,DenseScaledBlockContract
            residual=observe_sequential_rms_block(model,canonical,layer)
            if isinstance(residual,DenseScaledBlockContract):
                from .dense_scaled_pre_norm_layer import DenseScaledPreNormLayer
                return DenseScaledPreNormLayer.from_model(model, canonical, layer=layer, tokens=tokens, device=device,
                    cosine=cosine, sine=sine, namespace=namespace, shared_frozen_from=shared_frozen_from,
                    dropout_controller=dropout_controller, external_mask_observations=external_mask_observations,
                    **(dict(original_mask_inputs=original_mask_inputs,attention_mask=attention_mask)
                        if original_mask_inputs is not None else {}),
                    **(dict(batch_size=batch_size,scaled_rms_batch_selection=scaled_rms_batch_selection)
                        if batch_size!=1 else {}))
        if original_mask_inputs is not None:
            raise ValueError('Explicit-mask scaled RMS requires the actual scaled residual block contract')
        if canonical.architecture.block_norm_placement == 'pre_post_norm':
            from .dense_pre_post_norm_layer import DensePrePostNormLayer
            return DensePrePostNormLayer.from_model(model, canonical, layer=layer, tokens=tokens, device=device,
                cosine=cosine, sine=sine, namespace=namespace, shared_frozen_from=shared_frozen_from,
                dropout_controller=dropout_controller, external_mask_observations=external_mask_observations,
                four_norm_profile=four_norm_profile,
                **(dict(batch_size=batch_size) if batch_size != 1 else {}))
        if canonical.architecture.block_norm_placement == 'branch_post_norm':
            from .dense_branch_norm_layer import DenseBranchNormLayer
            return DenseBranchNormLayer.from_model(model, canonical, layer=layer, tokens=tokens, device=device,
                cosine=cosine, sine=sine, namespace=namespace, shared_frozen_from=shared_frozen_from,
                **(dict(batch_size=batch_size) if batch_size != 1 else {}),
                dropout_controller=dropout_controller, **({'numerical_contract': numerical_contract}
                    if numerical_contract is not None else {}))
        observed = cls.observe_numerical_bindings(model, canonical, layer=layer, tokens=tokens,
            batch_size=batch_size, rotary_dtype=None if cosine is None else cosine.dtype,
            dropout_controller=dropout_controller, external_mask_observations=external_mask_observations,
            mlp_activation_contract=mlp_activation_contract, cached_key_scalar_precision=cached_key_scalar_precision,
            unscaled_rms_batch_selection=unscaled_rms_batch_selection)
        return cls(canonical, layer=layer, tokens=tokens, device=device, fused_layout=observed.fused_qkv,
            block_contract=observed.block, cosine=cosine, sine=sine, attention_scale=observed.attention.score_scale,
            namespace=namespace, shared_frozen_from=shared_frozen_from, attention_execution_contract=observed.attention,
            attention_mask_contract=observed.mask, dropout_controller=dropout_controller,
            projection_output_contracts=observed.projection_dropout,
            interleaved_position_contract=observed.interleaved_position, mlp_activation_contract=observed.mlp_activation,
            fused_mlp_contract=observed.fused_mlp, cached_position_contract=observed.cached_position,
            partial_qkv_observation=observed.partial_qkv, partial_backward_observation=observed.partial_qkv_backward,
            fp32_split_position_contract=observed.fp32_split_position,
            bf16_split_position_contract=observed.bf16_split_position, host_attention_probe=host_attention_probe,
            batch_size=batch_size, unscaled_rms_batch_selection=unscaled_rms_batch_selection,
            affine_gated_batch_selection=affine_gated_batch_selection,
            shared_affine_batch_selection=shared_affine_batch_selection, numerical_contract=numerical_contract,
            raw_affine_norm_profile=raw_affine_norm_profile)

    @staticmethod
    def observe_numerical_bindings(model, canonical, *, layer, tokens, batch_size=1, rotary_dtype=None,
                                   dropout_controller=None, external_mask_observations=None,
                                   mlp_activation_contract=None, cached_key_scalar_precision=None,
                                   unscaled_rms_batch_selection=None) -> DenseLayerBindings:
        from .dense_attention_semantics import observe_attention_execution_contract
        from .dense_block_observation import observe_dense_block_contract
        from .dense_phased_dropout import FunctionalForwardDropoutPlan, PhasedDropoutController
        from .dense_qkv_observation import observe_fused_qkv_layout
        if dropout_controller is None and any(isinstance(m,torch.nn.Dropout) and m.p > 0 for m in model.modules()):
            raise ValueError('ordinary dense candidate does not yet own actual training dropout masks')
        mapping = canonical.mapping.layers[layer]
        descriptor = canonical.architecture.for_layer(layer)
        if (descriptor.mlp_kind == 'ordinary' and mlp_activation_contract is None
                and descriptor.mlp_activation not in ('relu', 'gelu', 'gelu_pytorch_tanh', 'gelu_new')):
            # A label is only a missing-owner signal. Admission comes from the
            # ACTUAL up -> unary consumer -> down callable and its adjoint.
            # Existing qualified primitive owners/rounding remain unchanged.
            from .dense_mlp_activation_observation import observe_dense_mlp_activation
            mlp_activation_contract = observe_dense_mlp_activation(model, mapping)
        fused_mlp_contract=None
        if descriptor.mlp_kind=='swiglu' and descriptor.gate_up_layout=='fused':
            from .dense_fused_gate_up_observation import observe_dense_fused_gate_up
            fused_mlp_contract=observe_dense_fused_gate_up(model,mapping)
        attention = model.get_submodule(mapping.attention_path)
        fp32_split_position_contract=None
        if rotary_dtype == torch.float32:
            from .dense_fp32_split_position import observe_fp32_split_position
            fp32_split_position_contract=observe_fp32_split_position(attention,
                head_dimension=descriptor.head_dimension,rotary_dimension=descriptor.rope.rotary_dimension)
        # Inactive classification-head config dropout must not reject an
        # instantiated causal decoder. Include its actual functional attention
        # dropout attributes as well as the actual nn.Dropout modules above.
        for name in ('attention_dropout','dropout'):
            probability = getattr(attention,name,0)
            if dropout_controller is None and isinstance(probability,(int,float)) and probability > 0:
                raise ValueError('ordinary dense candidate does not yet own functional attention dropout masks')
        layout = None
        partial_observation=partial_backward=None
        partial_attributes={p.role:p.path.removeprefix(mapping.attention_path+'.')
                            for p in mapping.projections if p.role in ('q','kv','qk','v')}
        if set(partial_attributes) in ({'q','kv'},{'qk','v'}):
            from .dense_partial_qkv_observation import observe_partial_qkv_layout
            from .dense_partial_qkv_backward_observation import observe_partial_qkv_backward
            partial_observation=observe_partial_qkv_layout(attention,
                projection_attributes=partial_attributes,query_heads=descriptor.attention_heads,
                kv_heads=descriptor.kv_heads,head_dimension=descriptor.head_dimension,
                hidden_dimension=descriptor.hidden_size,rotary_dimension=descriptor.rope.rotary_dimension)
            if partial_observation.layout is None:
                raise ValueError(partial_observation.reason)
            partial_backward=observe_partial_qkv_backward(attention,
                projection_attributes=partial_attributes,hidden_dimension=descriptor.hidden_size)
        from .dense_cached_split_position_observation import observe_mapped_cached_split_position
        cached=observe_mapped_cached_split_position(model,canonical,layer=layer,tokens=tokens)
        if cached is not None:
            layout=cached.fused_layout
        elif any(p.role == 'qkv' for p in mapping.projections):
            projection = mapping.projection('qkv')
            observed = observe_fused_qkv_layout(attention,
                projection_attribute=projection.path.removeprefix(mapping.attention_path+'.'),
                query_heads=descriptor.attention_heads,kv_heads=descriptor.kv_heads,
                head_dimension=descriptor.head_dimension,hidden_dimension=descriptor.hidden_size,
                rotary_dimension=descriptor.rope.rotary_dimension,
                batch_size=(batch_size if descriptor.kv_heads < descriptor.attention_heads
                            and not descriptor.rope.uses_rope else 1))
            if observed.layout is None:
                raise ValueError(observed.reason)
            layout = observed.layout
        from .dense_interleaved_position_observation import observe_mapped_interleaved_position
        position=(None if cached is not None else
            observe_mapped_interleaved_position(model,canonical,layer=layer,tokens=tokens,fused_layout=layout))
        probe=dict(projection_attributes={p.role:p.path.removeprefix(mapping.attention_path+'.')
                                   for p in mapping.projections if p.role in ('qkv','q','k','v','qk','kv')},
            query_heads=descriptor.attention_heads,kv_heads=descriptor.kv_heads,
            head_dimension=descriptor.head_dimension,hidden_dimension=descriptor.hidden_size,
            rotary_dimension=descriptor.rope.rotary_dimension)
        site_namespace=f'decoder.layer.{layer}'
        from .dense_batch_geometry import projected_postnorm_batch_candidate
        postnorm_batch=projected_postnorm_batch_candidate(canonical,batch_size)
        if postnorm_batch:
            probe['_implicit_causal_batch']=batch_size
        if dropout_controller is not None:
            probe['dropout_namespace']=site_namespace+'.attention'
        if position is not None:
            probe['position_observation']=position
        if cached is not None:
            probe['cached_position_observation']=cached
        functional_split=(type(dropout_controller) is PhasedDropoutController
                          and type(dropout_controller.frame().plan) is FunctionalForwardDropoutPlan)
        bf16_split_position=None
        if functional_split:
            from .dense_bf16_split_position_observation import observe_bf16_split_position

            if (rotary_dtype!=torch.bfloat16 or external_mask_observations is None
                    or layer not in external_mask_observations or position is not None or cached is not None):
                raise ValueError('functional forward needs observed BF16 split-half tables/mask')
            bf16_split_position=observe_bf16_split_position(attention,
                head_dimension=descriptor.head_dimension,rotary_dimension=descriptor.rope.rotary_dimension)
            contract=external_mask_observations[layer][0]
            if dict(contract.position_provenance)!=bf16_split_position.provenance():
                raise ValueError('functional forward position differs from its actual mask consumer')
        else:
            contract = observe_attention_execution_contract(attention,**probe)
        mask_contract=None
        if contract.algorithm=='eager':
            from .dense_eager_mask import observe_eager_attention_mask,MissingEagerWhereMask
            try:
                if functional_split:
                    observed,mask_contract=external_mask_observations[layer]
                    mask_contract.require_geometry(tokens=tokens,expected_window=mask_contract.window)
                else:
                    observed,mask_contract=observe_eager_attention_mask(attention,**probe)
            except MissingEagerWhereMask:
                from .dense_external_mask import observe_dense_external_masks
                cache={} if external_mask_observations is None else external_mask_observations
                if not cache:
                    cache.update(observe_dense_external_masks(model,canonical,tokens=tokens,
                        dropout_controller=dropout_controller))
                if layer not in cache:
                    raise ValueError('external mask observation does not cover this mapped layer')
                observed,mask_contract=cache[layer]
                if mask_contract.table_tokens!=tokens or mask_contract.producer_sha256 is None:
                    raise ValueError('external mask must be observed at the actual physical bucket geometry')
            if observed!=contract:
                raise ValueError('eager consumer arithmetic changed across semantic probes')
            contract=replace(contract,eager_mask_provenance=tuple(mask_contract.provenance().items()))
        else:
            contract.requires_streamed_sdpa()
        if position is not None:
            contract=replace(contract,position_provenance=tuple(position.provenance().items()))
        if cached_key_scalar_precision is not None:
            from .dense_cached_split_attention import CachedSplitAttentionContract
            if cached is None or type(contract) is not CachedSplitAttentionContract:
                raise ValueError('cached key scalar precision requires its actual typed consumer')
            contract=replace(contract,key_scalar_precision=cached_key_scalar_precision)
            contract.requires_bounded_eager()
        output_contracts=[]
        if dropout_controller is not None:
            from .dense_output_dropout import observe_dense_output_dropout
            projection_roles={'qkv','q','k','v','qk','kv','o'}
            attention_projections={p.role:p for p in mapping.projections if p.role in projection_roles}
            output_contracts.append(observe_dense_output_dropout(attention,
                projection_attributes={role:p.path.removeprefix(mapping.attention_path+'.') for role,p in attention_projections.items()},
                projection_widths={role:p.output_features for role,p in attention_projections.items()},
                output_role='o',hidden_features=descriptor.hidden_size,namespace=site_namespace+'.attention',
                rotary_dimension=descriptor.rope.rotary_dimension,probability_site=contract.probability_dropout,
                **(dict(batch_size=batch_size) if postnorm_batch or functional_split else {})))
            if mapping.mlp_path and mapping.mlp_path!=mapping.path:
                mlp_projections={p.role:p for p in mapping.projections if p.role not in projection_roles}
                output_role='mlp_down' if descriptor.mlp_kind=='ordinary' else 'down'
                output_contracts.append(observe_dense_output_dropout(model.get_submodule(mapping.mlp_path),
                    projection_attributes={role:p.path.removeprefix(mapping.mlp_path+'.') for role,p in mlp_projections.items()},
                    projection_widths={role:p.output_features for role,p in mlp_projections.items()},
                    output_role=output_role,hidden_features=descriptor.hidden_size,namespace=site_namespace+'.mlp',
                    **(dict(batch_size=batch_size) if functional_split else {})))
        attention_return=None
        if cached is not None:
            from .dense_attention_return_observation import observe_dense_attention_return
            attention_return=observe_dense_attention_return(model,mapping,hidden_features=descriptor.hidden_size,
                rotary_dimension=descriptor.rope.rotary_dimension)
        elif partial_observation is not None:
            from .dense_attention_return_observation import observe_dense_attention_return
            attention_return=observe_dense_attention_return(model,mapping,hidden_features=descriptor.hidden_size,
                rotary_dimension=0,probability_site=contract.probability_dropout,
                output_dropout_contract=next((value for value in output_contracts if value.output_role=='o'),None),
                dropout_namespace=site_namespace+'.attention')
        observe_block=observe_dense_block_contract
        if descriptor.norm_kind=='rms_norm'and descriptor.block_norm_placement=='sequential_pre_norm':
            from .dense_unscaled_rms_block import observe_unscaled_rms_block
            def observe_block(model,mapping,*,dropout_namespace=None,**options):
                if dropout_namespace is not None:
                    raise ValueError('unscaled RMS needs its actual stochastic residual authority')
                return observe_unscaled_rms_block(model,mapping,**options)
            from .dense_attention_return_observation import observe_dense_attention_return
            attention_return=observe_dense_attention_return(model,mapping,hidden_features=descriptor.hidden_size,
                rotary_dimension=descriptor.rope.rotary_dimension)
        if descriptor.block_norm_placement=='post_norm':
            from .dense_post_norm_observation import observe_dense_post_norm_block_contract
            observe_block=observe_dense_post_norm_block_contract
        if unscaled_rms_batch_selection is not None:
            from .dense_unscaled_rms_block import observe_unscaled_rms_block as source_unscaled_observe
            def observe_block(actual_model,actual_mapping,*,hidden_features,attention_return_contract,dropout_namespace=None):
                if dropout_namespace is not None:raise ValueError('Unscaled RMS batch residual has no invented stochastic owner')
                return source_unscaled_observe(actual_model,actual_mapping,hidden_features=hidden_features,
                    attention_return_contract=attention_return_contract,batch_size=batch_size)
        block = observe_block(model, mapping, hidden_features=descriptor.hidden_size,
            dropout_namespace=None if dropout_controller is None else site_namespace+'.block',
            attention_return_contract=attention_return,
            **(dict(batch_size=batch_size, tokens=tokens) if postnorm_batch else {}))
        return DenseLayerBindings(block=block, attention=contract, mask=mask_contract, fused_qkv=layout,
            partial_qkv=partial_observation, partial_qkv_backward=partial_backward,
            projection_dropout=tuple(output_contracts), interleaved_position=position,
            cached_position=cached, fp32_split_position=fp32_split_position_contract,
            mlp_activation=mlp_activation_contract, fused_mlp=fused_mlp_contract,
            bf16_split_position=bf16_split_position)

    @classmethod
    def observe_frozen_baddbmm_model(cls,model,canonical,*,layer,tokens,frozen_inputs,dropout_controller=None):
        """Actual frozen layer metadata without constructing a CPU execution owner."""
        from .dense_baddbmm_observation import observe_dense_baddbmm_attention
        from .dense_nested_block_observation import observe_nested_dense_block_contract
        from .dense_mlp_activation_observation import observe_dense_mlp_activation
        from .dense_qkv_observation import observe_fused_qkv_layout
        mapping,descriptor = canonical.mapping.layers[layer],canonical.architecture.for_layer(layer)
        observation = observe_dense_baddbmm_attention(model,canonical,layer=layer,frozen_inputs=frozen_inputs)
        layout = None
        if any(p.role=='qkv' for p in mapping.projections):
            observed = observe_fused_qkv_layout(model.get_submodule(mapping.attention_path),
                projection_attribute=mapping.projection('qkv').path.removeprefix(mapping.attention_path+'.'),
                query_heads=descriptor.attention_heads,kv_heads=descriptor.kv_heads,
                head_dimension=descriptor.head_dimension,hidden_dimension=descriptor.hidden_size,rotary_dimension=0,
                **(dict(batch_size=frozen_inputs.batch_size) if frozen_inputs.batch_size!=1 else {}))
            if observed.layout is None:
                raise ValueError(observed.reason)
            layout = observed.layout
        block = observe_nested_dense_block_contract(model,mapping,hidden_features=descriptor.hidden_size,
            dropout_namespace=None if dropout_controller is None else f'decoder.layer.{layer}.block',
            **(dict(batch_size=frozen_inputs.batch_size) if frozen_inputs.batch_size!=1 else {}))
        activation = observe_dense_mlp_activation(model,mapping)
        return dict(fused_layout=layout,
            block_contract=block,cosine=None,sine=None,attention_scale=observation.arithmetic.score_scale,
            attention_execution_contract=observation.arithmetic,attention_mask_contract=observation.mask_contract,
            mlp_activation_contract=activation,frozen_baddbmm_contract=observation,
            **(dict(batch_size=frozen_inputs.batch_size) if frozen_inputs.batch_size!=1 else {}))

    @classmethod
    def from_frozen_baddbmm_model(cls,model,canonical,*,layer,tokens,device,frozen_inputs,
            namespace=0,shared_frozen_from=None,dropout_controller=None):
        metadata=cls.observe_frozen_baddbmm_model(model,canonical,layer=layer,tokens=tokens,
            frozen_inputs=frozen_inputs,dropout_controller=dropout_controller)
        return cls(canonical,layer=layer,tokens=tokens,device=device,namespace=namespace,
            shared_frozen_from=shared_frozen_from,dropout_controller=dropout_controller,**metadata)

    def refresh(self,current_logical_parameters):
        if self.pending is not None:
            raise RuntimeError('consume the dense layer backward before refreshing trainables')
        self._completed_bucket_scratch = None
        for projection in self.projections.values():
            projection.refresh(current_logical_parameters)
        if self.gated_mlp is not None:
            self.gated_mlp.refresh(current_logical_parameters)
        self.generation += 1

    def observe_completed_bucket_scratch(self, retired_tensors):
        """Record dormant DPS outputs joined by the actual layer backward."""
        from .dense_gated_mlp import DenseGatedMLP

        if getattr(self, 'compiled_replay_owner', None) is not None:
            return
        if self.pending is not None or self.generation <= 0:
            raise RuntimeError('Dense bucket scratch requires a completed backward generation')
        projections = list(self.projections.values())
        names = [name for name in self.destinations.values
                 if name.startswith('residual.') or name == 'inverse_rope']
        mlp = self.gated_mlp
        if type(mlp) is DenseGatedMLP and mlp.destinations is self.destinations:
            names.extend(mlp.bucket_scratch_names())
            projections.extend(mlp.projections.values())
        owners = tuple({id(owner): owner for owner in projections
                        if type(owner) is DenseProjectionOwner
                        and owner.destinations is self.destinations}.values())
        for owner in owners:
            names.extend(owner.bucket_scratch_names())
        if any(owner.pending is not None for owner in owners) or (
                type(mlp) is DenseGatedMLP and mlp.pending is not None):
            raise RuntimeError('Dense bucket scratch requires consumed projection and MLP checkpoints')
        completed = {id(value) for value in retired_tensors}
        entries = []
        for name in dict.fromkeys(names):
            leaf = self.destinations.values.get(name)
            if leaf is None:
                continue
            if id(leaf) not in completed:
                raise RuntimeError('Dense bucket scratch did not join the completed backward boundary')
            entries.append((name, ref(leaf), leaf._version))
        self._completed_bucket_scratch = (self.generation, tuple(entries)) if entries else None

    def completed_bucket_scratch(self):
        receipt = getattr(self, '_completed_bucket_scratch', None)
        if receipt is None:
            return (), ()
        generation, entries = receipt
        if self.pending is not None or self.generation != generation:
            raise RuntimeError('Dense bucket scratch completion is stale')
        names, leaves = [], []
        for name, leaf_ref, version in entries:
            leaf = leaf_ref()
            if leaf is None or self.destinations.values.get(name) is not leaf or leaf._version != version:
                raise RuntimeError('Dense bucket scratch changed after its completed backward boundary')
            names.append(name)
            leaves.append(leaf)
        return tuple(names), tuple(leaves)

    def release_completed_bucket_scratch(self, names, leaves):
        self.destinations.release_after_boundary(names, retired_tensors=leaves)
        self._completed_bucket_scratch = None

    def _add(self,left,right,name):
        if self.device.type == 'cpu':
            return left+right
        from .dense_compiled_dropout import uses_compiled_postnorm_profile
        from .dense_compiled_prenorm_profile import uses_compiled_prenorm_profile
        if uses_compiled_postnorm_profile(self.dropout_controller) or uses_compiled_prenorm_profile(self.dropout_controller):
            return self.dropout_controller.add(left,right)
        from tt_finetune.kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
        return build_tt_lang_exact_residual_add(rows=self.tokens,columns=self.descriptor.hidden_size)(
            left,right,self.destinations.buffer('residual.'+name,left.shape))

    def _expression(self,tree,values,name,frame=None):
        if tree[0] == 'add':
            return self._add(self._expression(tree[1],values,name+'l',frame),
                self._expression(tree[2],values,name+'r',frame),name)
        if tree[0]=='dropout':
            return self.residual_dropout[tree[1]].apply(self._expression(tree[2],values,name+'d',frame),frame)
        if tree[0]=='scalar':
            from .dense_scaled_block import apply_bf16_scalar_phase
            return apply_bf16_scalar_phase(self._expression(tree[3],values,name+'s',frame),
                operation=tree[1], scalar=tree[2], destinations=self.destinations, name=name+'.forward')
        return values[tree[0]]

    def _expression_adjoint(self,tree,gradient,frame,*,stop=None,name='expression_adjoint'):
        # A sequential residual is one SHARED graph node, not two independently
        # rounded dropout derivatives. Accumulate its downstream branches
        # BEFORE traversing its mask. This distinction matters in BF16.
        if stop is not None and tree==stop:
            return {'mlp_source':gradient}
        if tree[0]=='dropout':
            from .dense_compiled_dropout_selection import apply_owned_dropout
            return self._expression_adjoint(tree[2],apply_owned_dropout(self.residual_dropout[tree[1]],gradient,frame,backward=True),
                                            frame,stop=stop,name=name+'d')
        if tree[0]=='scalar':
            from .dense_scaled_block import apply_bf16_scalar_phase
            value=apply_bf16_scalar_phase(gradient,operation=tree[1],scalar=tree[2],
                destinations=self.destinations,name=name+'.backward')
            return self._expression_adjoint(tree[3],value,frame,stop=stop,name=name+'s')
        if tree[0]=='add':
            left=self._expression_adjoint(tree[1],gradient,frame,stop=stop,name=name+'l')
            right=self._expression_adjoint(tree[2],gradient,frame,stop=stop,name=name+'r')
            if left.keys() & right.keys():
                raise ValueError('residual derivative has an unrepresented repeated consumer')
            return left | right
        return {tree[0]:gradient}

    def _drop_output(self,role,value,frame,*,backward=False):
        owners=self.output_dropout.get(role,())
        for owner in reversed(owners) if backward else owners:
            from .dense_compiled_dropout_selection import apply_owned_dropout
            value=apply_owned_dropout(owner,value,frame,backward=backward)
        return value

    def _activation_forward(self,source):
        if self.numerical_contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay':
            from .dense_compiled_affine_replay import compiled_gelu_forward
            return compiled_gelu_forward(source)
        if self.mlp_activation_contract is None:
            return ordinary_activation_forward(source,kind=self.descriptor.mlp_activation)
        return self.mlp_activation_contract.expression.forward(source,destinations=self.destinations)

    def _activation_backward(self,checkpoint,gradient):
        if self.numerical_contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay':
            from .dense_compiled_affine_replay import compiled_gelu_backward
            return compiled_gelu_backward(checkpoint,gradient)
        if self.mlp_activation_contract is None:
            return ordinary_activation_backward(checkpoint,gradient)
        return self.mlp_activation_contract.expression.backward(checkpoint,gradient)

    def _partial_projection_forward(self, source):
        layout=self.partial_qkv_observation.layout
        results={role:self.projections[role].forward(source) for role in layout.projection_order}
        semantic=self.partial_words.split(results,name='partial.qkv.forward')
        return tuple(semantic[role].reshape(1,self.tokens,
            self.query_heads if role=='q' else self.kv_heads,self.head_dimension) for role in ('q','k','v'))

    def _partial_projection_backward(self, dq, dk, dv):
        results=self.partial_words.join(dq.reshape(self.tokens,-1),dk.reshape(self.tokens,-1),
            dv.transpose(1,2).reshape(self.tokens,-1),name='partial.qkv.backward')
        accumulated,named=None,{}
        for role in self.partial_backward_observation.projection_order:
            accumulated,values=self.projections[role].backward(results[role],accumulated=accumulated,
                adapter_gradient_first=self.partial_backward_observation.adapter_first(role))
            named.update(values)
        return accumulated,named

    @torch.no_grad()
    def _norm_forward(self,slot,source):
        if slot in self.native_norms:
            return self.native_norms[slot].forward(source)
        weight,bias,epsilon=self.norms[slot]
        return frozen_layer_norm_forward(source,weight,bias,epsilon=epsilon)

    def _norm_backward(self,slot,saved,gradient):
        if slot in self.native_norms:
            return self.native_norms[slot].backward(saved,gradient)
        return frozen_layer_norm_backward(saved,gradient)

    def _split_fused_qkv(self,value):
        from .dense_fused_qkv_words import selected_qkv_words
        owner=selected_qkv_words(self)
        return self.layout.split(value) if owner is None else owner.split(value)

    def _join_fused_qkv(self,query,key,value):
        from .dense_fused_qkv_words import selected_qkv_words
        owner=selected_qkv_words(self)
        return self.layout.join(query,key,value) if owner is None else owner.join(query,key,value)

    def forward(self,hidden,*,save_backward=True,defer_affine_source_retirement=False):
        owner = getattr(self, 'compiled_replay_owner', None)
        if (type(defer_affine_source_retirement) is not bool
                or (defer_affine_source_retirement and not getattr(
                    owner, 'defer_forward_affine_source_retirement', False))):
            raise ValueError('deferred affine source needs its enclosing replay retirement')
        if defer_affine_source_retirement:
            return self._forward(hidden, save_backward=save_backward,
                defer_affine_source_retirement=True)
        if (self.device.type == 'xla'
                and getattr(owner, 'completed_forward_norm_sources', False)):
            from .dense_completed_norm_sources import CompletedNormSources
            with CompletedNormSources(self.native_norms.values()) as sources:
                return self._forward(hidden, save_backward=save_backward,
                    completed_norm_sources=sources)
        return self._forward(hidden, save_backward=save_backward)

    def _forward(self,hidden,*,save_backward=True,completed_norm_sources=None,
                 defer_affine_source_retirement=False):
        if self.pending is not None or self.generation == 0:
            raise RuntimeError('dense layer requires an idle lifetime and current parameters')
        if hidden.shape != (self.tokens,self.descriptor.hidden_size):
            raise ValueError('dense hidden input does not match its physical bucket')
        if self.post_norm:
            return self._forward_post_norm(hidden,save_backward=save_backward)
        norms = {}
        frame=None if not (self.residual_dropout or self.output_dropout) else self.dropout_controller.frame(training=save_backward)
        def norm(slot,source):
            if defer_affine_source_retirement:
                output,saved = self.native_norms[slot].forward(source,
                    defer_source_retirement=True)
            elif completed_norm_sources is None:
                output,saved = self._norm_forward(slot,source)
            else:
                output,saved = self.native_norms[slot].forward(source,
                    completed_sources=completed_norm_sources)
            norms[slot] = saved
            return output
        normalized = norm(self.contract.attention_norm,hidden)
        if self.partial_words is not None:
            q,k,v=self._partial_projection_forward(normalized)
        elif self.layout is not None:
            fused = self.projections['qkv'].forward(normalized)
            q,k,v = self._split_fused_qkv(fused.reshape(self.batch_size,self.sequence_length,-1))
        else:
            q = self.projections['q'].forward(normalized).reshape(self.batch_size,self.sequence_length,self.query_heads,self.head_dimension)
            k = self.projections['k'].forward(normalized).reshape(self.batch_size,self.sequence_length,self.kv_heads,self.head_dimension)
            v = self.projections['v'].forward(normalized).reshape(self.batch_size,self.sequence_length,self.kv_heads,self.head_dimension)
        context = _AttentionContext()
        context.training=save_backward
        attention_owner = _UnrotatedAttention
        if self.eager_attention is not None:
            attention_owner=self.eager_attention
            head=attention_owner.forward(context,q,k,v.transpose(1,2),self.scale)
        elif self.logical_head_attention is not None:
            attention_owner = self.logical_head_attention
            head = attention_owner.forward(context,q,k,v.transpose(1,2),self.scale)
        elif self.descriptor.rope.uses_rope:
            from tt_finetune.kernels.native_partial_attention_autograd import NativePartialStreamedAttentionFunction
            attention_owner = NativePartialStreamedAttentionFunction
            head = attention_owner.forward(context,q,k,v.transpose(1,2),self.cosine,self.sine,
                self.destinations.buffer('inverse_rope',((self.query_heads+self.kv_heads)*self.tokens,
                                                        self.head_dimension)),self.scale,self.partial_rope)
        else:
            head = attention_owner.forward(context,q,k,v.transpose(1,2),self.scale)
        head = head.transpose(1,2).reshape(self.tokens,-1)
        attention = self.projections['o'].forward(head)
        attention=self._drop_output('o',attention,frame)
        source = self._expression(self.contract.mlp_source_tree,dict(input=hidden,attention=attention),'mlp_source',frame)
        from .dense_compiled_prenorm_profile import uses_compiled_prenorm_profile
        affine_caller=None
        if uses_compiled_prenorm_profile(self.dropout_controller) and self.device.type=='xla':
            slot=self.contract.mlp_norm
            affine_caller,norms[slot]=self.native_norms[slot].forward_for_linear(source)
            post=affine_caller.bf16
        else:
            post = normalized if self.contract.mlp_norm == self.contract.attention_norm else norm(self.contract.mlp_norm,source)
        activation = None
        if self.gated_mlp is None:
            up = (self.projections['mlp_up'].forward_from_affine(affine_caller)
                if affine_caller is not None else self.projections['mlp_up'].forward(post))
            product,activation = self._activation_forward(up)
            mlp = self.projections['mlp_down'].forward(product)
        else:
            mlp = self.gated_mlp.forward(post,save_backward=save_backward)
        mlp=self._drop_output('mlp_down' if self.gated_mlp is None else 'down',mlp,frame)
        from .dense_unscaled_rms_block import DenseUnscaledRMSBlockContract
        if isinstance(self.contract,DenseUnscaledRMSBlockContract):
            # The actual unscaled block reuses THIS same residual object in
            # norm2 and the outer addition, rather than recomputing its tree.
            left,right=self.contract.output_tree[1:]
            values={'mlp':mlp}
            output=self._add(source if left==self.contract.mlp_source_tree else values[left[0]],
                source if right==self.contract.mlp_source_tree else values[right[0]],'output')
        else:
            output = self._expression(self.contract.output_tree,dict(input=hidden,attention=attention,mlp=mlp),'output',frame)
        self.pending = dict(norms=norms,activation=activation,attention=context,attention_owner=attention_owner,
                            generation=self.generation)
        if frame is not None:
            self.pending['dropout_frame']=frame
        if not save_backward:
            self.pending = None
            for projection in self.projections.values():
                projection.pending = None
        return output

    @torch.no_grad()
    def backward(self,gradient,*,parallel_projection_adjoints=None):
        if getattr(self, 'compiled_replay_owner', None) is not None:
            if parallel_projection_adjoints is not None:
                raise RuntimeError('bound replay alone owns parallel projection handoffs')
            return self.compiled_replay_owner.backward_layer(self, gradient)
        saved = self.pending
        if saved is None or saved['generation'] != self.generation:
            raise RuntimeError('dense layer backward needs its unchanged saved forward')
        if gradient.shape != (self.tokens,self.descriptor.hidden_size):
            raise ValueError('dense layer gradient differs from its physical bucket')
        if parallel_projection_adjoints is not None:
            from .dense_compiled_parallel_replay import ParallelProjectionAdjoint
            if (not self.contract.parallel or self.post_norm or self.gated_mlp is not None
                    or self.contract.mlp_norm == self.contract.attention_norm
                    or set(parallel_projection_adjoints) != {'o','mlp_down'}
                    or any(not isinstance(h, ParallelProjectionAdjoint)
                        or h.projection is not self.projections[role]
                        for role,h in parallel_projection_adjoints.items())):
                raise ValueError('parallel layer needs its actual typed O/down adjoint owners')
        if self.post_norm:
            return self._backward_post_norm(saved,gradient)
        from .dense_scaled_block import DenseScaledBlockContract
        from .dense_unscaled_rms_block import DenseUnscaledRMSBlockContract
        if (self.residual_dropout or self.output_dropout or self.module_causal_bucket is not None
                or isinstance(self.contract, (DenseScaledBlockContract,DenseUnscaledRMSBlockContract))):
            return self._backward_dropout(saved,gradient)
        named = {}
        def projection(role,dy,accumulated=None):
            owner = (parallel_projection_adjoints[role]
                if parallel_projection_adjoints is not None and role in parallel_projection_adjoints
                else self.projections[role])
            observed=getattr(self,'raw_projection_backward',None)
            options=({'adapter_gradient_first':observed.adapter_first(role)}
                if observed is not None and role in observed.projection_order else {})
            dx,values = owner.backward(dy,accumulated=accumulated,**options)
            named.update(values)
            return dx
        if self.gated_mlp is None:
            product_gradient = projection('mlp_down',gradient)
            up_gradient = self._activation_backward(saved['activation'],product_gradient)
            post_gradient = projection('mlp_up',up_gradient)
        else:
            post_gradient,mlp_gradients = self.gated_mlp.backward(gradient)
            named.update(mlp_gradients)
        shared_norm = self.contract.mlp_norm == self.contract.attention_norm
        if shared_norm:
            residual = gradient
        else:
            mlp_dx = self._norm_backward(self.contract.mlp_norm,saved['norms'][self.contract.mlp_norm],post_gradient)
            residual = gradient if self.contract.parallel else self._add(gradient,mlp_dx,'backward_residual')
        head_gradient = projection('o',residual)
        dq,dk,dv,*_ = saved['attention_owner'].backward(saved['attention'],
            head_gradient.reshape(self.batch_size,self.sequence_length,self.query_heads,self.head_dimension).transpose(1,2))
        if self.partial_words is not None:
            normalized_gradient,values=self._partial_projection_backward(dq,dk,dv)
            named.update(values)
        elif self.layout is not None:
            fused_gradient = self.layout.join(dq,dk,dv.transpose(1,2)).reshape(self.tokens,-1)
            normalized_gradient = projection('qkv',fused_gradient)
        else:
            normalized_gradient = None
            # Preserve branch arrival BF16 boundaries, not dX_v+dX_k+dX_q
            # after separately pre-grouping base+adapter derivatives.
            observed=getattr(self,'raw_projection_backward',None)
            order=('v','k','q') if observed is None else observed.projection_order
            values=dict(v=dv.transpose(1,2),k=dk,q=dq)
            for role in order:
                normalized_gradient = projection(role,values[role].reshape(self.tokens,-1),normalized_gradient)
        if shared_norm:
            normalized_gradient = self._add(post_gradient,normalized_gradient,'backward_shared_norm')
        attention_dx = self._norm_backward(self.contract.attention_norm,saved['norms'][self.contract.attention_norm],normalized_gradient)
        # This explicit evolving contract still needs native/reference layer
        # qualification; CPU shape/finite diagnostics must not imply exactness.
        if self.contract.parallel and not shared_norm:
            residual = self._add(gradient,mlp_dx,'backward_parallel_mlp')
        dx = self._add(residual,attention_dx,'backward_input')
        self.pending = None
        return dx,named

    def _post_norm_mlp_tree(self):
        """Name the shared first-normalized hidden, never traverse it twice."""
        stop=('norm',self.contract.attention_post_norm,self.contract.attention_residual_tree)
        def replace_node(tree):
            if tree==stop:
                return ('attention_hidden',)
            if tree[0]=='add':
                return ('add',replace_node(tree[1]),replace_node(tree[2]))
            if tree[0]=='dropout':
                return ('dropout',tree[1],replace_node(tree[2]))
            return tree
        return replace_node(self.contract.output_tree[2])

    def _forward_post_norm(self,hidden,*,save_backward):
        """Distinct observed post-residual graph; accepted pre-norm code above is unchanged."""
        norms={}
        frame=None if not (self.residual_dropout or self.output_dropout) else self.dropout_controller.frame(training=save_backward)
        def norm(slot,source):
            output,saved=self._norm_forward(slot,source)
            norms[slot]=saved
            return output
        if self.partial_words is not None:
            q,k,v=self._partial_projection_forward(hidden)
        elif self.layout is not None:
            fused=self.projections['qkv'].forward(hidden)
            q,k,v=self.layout.split(fused.reshape(1,self.tokens,-1))
        else:
            frame_shape=(self.batch_size,self.sequence_length)
            q=self.projections['q'].forward(hidden).reshape(*frame_shape,self.query_heads,self.head_dimension)
            k=self.projections['k'].forward(hidden).reshape(*frame_shape,self.kv_heads,self.head_dimension)
            v=self.projections['v'].forward(hidden).reshape(*frame_shape,self.kv_heads,self.head_dimension)
        context=_AttentionContext()
        context.training=save_backward
        attention_owner=_UnrotatedAttention
        if self.eager_attention is not None:
            attention_owner=self.eager_attention
            head=attention_owner.forward(context,q,k,v.transpose(1,2),self.scale)
        elif self.logical_head_attention is not None:
            attention_owner=self.logical_head_attention
            head=attention_owner.forward(context,q,k,v.transpose(1,2),self.scale)
        elif self.descriptor.rope.uses_rope:
            from tt_finetune.kernels.native_partial_attention_autograd import NativePartialStreamedAttentionFunction
            attention_owner=NativePartialStreamedAttentionFunction
            head=attention_owner.forward(context,q,k,v.transpose(1,2),self.cosine,self.sine,
                self.destinations.buffer('inverse_rope',((self.query_heads+self.kv_heads)*self.tokens,
                                                        self.head_dimension)),self.scale,self.partial_rope)
        else:
            head=attention_owner.forward(context,q,k,v.transpose(1,2),self.scale)
        head=head.transpose(1,2).reshape(self.tokens,-1)
        attention=self._drop_output('o',self.projections['o'].forward(head),frame)
        attention_residual=self._expression(self.contract.attention_residual_tree,
            dict(input=hidden,attention=attention),'post_norm_attention_residual',frame)
        attention_hidden=norm(self.contract.attention_post_norm,attention_residual)
        activation=None
        if self.gated_mlp is None:
            up=self.projections['mlp_up'].forward(attention_hidden)
            product,activation=self._activation_forward(up)
            mlp=self.projections['mlp_down'].forward(product)
        else:
            mlp=self.gated_mlp.forward(attention_hidden,save_backward=save_backward)
        mlp=self._drop_output('mlp_down' if self.gated_mlp is None else 'down',mlp,frame)
        residual=self._expression(self._post_norm_mlp_tree(),dict(attention_hidden=attention_hidden,mlp=mlp),
            'post_norm_mlp_residual',frame)
        output=norm(self.contract.mlp_post_norm,residual)
        self.pending=dict(norms=norms,activation=activation,attention=context,attention_owner=attention_owner,
                          generation=self.generation)
        if frame is not None:
            self.pending['dropout_frame']=frame
        if not save_backward:
            self.pending=None
            for projection in self.projections.values():
                projection.pending=None
        return output

    def _backward_post_norm(self,saved,gradient):
        """Differentiate BOTH post norms before either residual branch splits.

        The first normalized hidden has two consumers (residual and MLP).
        Their BF16 gradients join once before its norm derivative. No host
        autograd, parameter replay or extra attention recomputation occurs.
        """
        from .dense_compiled_dropout import uses_compiled_postnorm_profile
        ordered_arrivals=uses_compiled_postnorm_profile(self.dropout_controller)
        if ordered_arrivals and (self.gated_mlp is not None or self.partial_words is not None or self.layout is not None):
            raise ValueError('compiled post-norm adjoint arrivals require represented separate QKV and direct MLP consumers')
        frame=saved.get('dropout_frame')
        residual_gradient=self._norm_backward(self.contract.mlp_post_norm,saved['norms'][self.contract.mlp_post_norm],gradient)
        edges=self._expression_adjoint(self._post_norm_mlp_tree(),residual_gradient,frame)
        if edges.keys()!={'attention_hidden','mlp'}:
            raise ValueError('post-norm MLP residual derivative is incomplete')
        named={}
        def projection(role,dy,accumulated=None):
            options=dict(accumulated=accumulated)
            if ordered_arrivals:
                options['adapter_gradient_first']=True
            dx,values=self.projections[role].backward(dy,**options)
            named.update(values)
            return dx
        if self.gated_mlp is None:
            product_gradient=projection('mlp_down',self._drop_output('mlp_down',edges['mlp'],frame,backward=True))
            up_gradient=self._activation_backward(saved['activation'],product_gradient)
            mlp_dx=projection('mlp_up',up_gradient,edges['attention_hidden'] if ordered_arrivals else None)
        else:
            mlp_dx,values=self.gated_mlp.backward(self._drop_output('down',edges['mlp'],frame,backward=True))
            named.update(values)
        joined=mlp_dx if ordered_arrivals else self._add(edges['attention_hidden'],mlp_dx,'post_norm_backward_mlp_join')
        attention_residual_gradient=self._norm_backward(self.contract.attention_post_norm,saved['norms'][self.contract.attention_post_norm],joined)
        attention_edges=self._expression_adjoint(self.contract.attention_residual_tree,attention_residual_gradient,frame)
        if attention_edges.keys()!={'input','attention'}:
            raise ValueError('post-norm attention residual derivative is incomplete')
        head_gradient=projection('o',self._drop_output('o',attention_edges['attention'],frame,backward=True))
        dq,dk,dv,*_=saved['attention_owner'].backward(saved['attention'],
            head_gradient.reshape(self.batch_size,self.sequence_length,self.query_heads,self.head_dimension).transpose(1,2))
        if self.partial_words is not None:
            attention_dx,values=self._partial_projection_backward(dq,dk,dv)
            named.update(values)
        elif self.layout is not None:
            attention_dx=projection('qkv',self.layout.join(dq,dk,dv.transpose(1,2)).reshape(self.tokens,-1))
        else:
            # Actual original post-norm autograd arrives at this shared input
            # as residual,V-adapter,V-base,K-adapter,K-base,Q-adapter,Q-base.
            # Preserve the consumer node; do not first sum QKV separately.
            attention_dx=attention_edges['input'] if ordered_arrivals else None
            for role,dy in (('v',dv.transpose(1,2)),('k',dk),('q',dq)):
                attention_dx=projection(role,dy.reshape(self.tokens,-1),attention_dx)
        dx=attention_dx if ordered_arrivals else self._add(attention_edges['input'],attention_dx,'post_norm_backward_input')
        self.pending=None
        return dx,named

    def _backward_dropout(self,saved,gradient):
        """Represented residual dropout DAG; original zero-drop code unchanged."""
        frame=saved.get('dropout_frame')
        sequential=not self.contract.parallel
        edges=self._expression_adjoint(self.contract.output_tree,gradient,frame,
            stop=self.contract.mlp_source_tree if sequential else None,name='output_adjoint')
        required={'mlp','mlp_source'} if sequential else {'input','attention','mlp'}
        if edges.keys()!=required:
            raise ValueError('dropout residual derivative does not own the shared MLP source')
        named={}
        from .dense_compiled_prenorm_profile import uses_compiled_prenorm_profile
        compiled_prenorm = uses_compiled_prenorm_profile(self.dropout_controller)
        def projection(role,dy,accumulated=None):
            options = {'adapter_gradient_first':True} if compiled_prenorm else {}
            dx,values=self.projections[role].backward(dy,accumulated=accumulated,**options)
            named.update(values)
            return dx
        if self.gated_mlp is None:
            product_gradient=projection('mlp_down',self._drop_output('mlp_down',edges['mlp'],frame,backward=True))
            up_gradient=self._activation_backward(saved['activation'],product_gradient)
            post_gradient=projection('mlp_up',up_gradient)
        else:
            post_gradient,values=self.gated_mlp.backward(self._drop_output('down',edges['mlp'],frame,backward=True))
            named.update(values)
        shared_norm=self.contract.mlp_norm==self.contract.attention_norm
        if sequential:
            mlp_dx=self._norm_backward(self.contract.mlp_norm,saved['norms'][self.contract.mlp_norm],post_gradient)
            joined=self._add(edges['mlp_source'],mlp_dx,'backward_residual')
            source_edges=self._expression_adjoint(self.contract.mlp_source_tree,joined,frame,name='source_adjoint')
            if source_edges.keys()!={'input','attention'}:
                raise ValueError('sequential dropout source derivative is incomplete')
            residual,attention_gradient=source_edges['input'],source_edges['attention']
        else:
            residual,attention_gradient=edges['input'],edges['attention']
            if not shared_norm:
                mlp_dx=self._norm_backward(self.contract.mlp_norm,saved['norms'][self.contract.mlp_norm],post_gradient)
                residual=self._add(residual,mlp_dx,'backward_parallel_mlp')
        head_gradient=projection('o',self._drop_output('o',attention_gradient,frame,backward=True))
        dq,dk,dv,*_=saved['attention_owner'].backward(saved['attention'],
            head_gradient.reshape(self.batch_size,self.sequence_length,self.query_heads,self.head_dimension).transpose(1,2))
        if self.partial_words is not None:
            normalized_gradient,values=self._partial_projection_backward(dq,dk,dv)
            named.update(values)
        elif self.layout is not None:
            normalized_gradient=projection('qkv',self.layout.join(dq,dk,dv.transpose(1,2)).reshape(self.tokens,-1))
        else:
            normalized_gradient=None
            for role,dy in (('v',dv.transpose(1,2)),('k',dk),('q',dq)):
                normalized_gradient=projection(role,dy.reshape(self.tokens,-1),normalized_gradient)
        if shared_norm:
            normalized_gradient=self._add(post_gradient,normalized_gradient,'backward_shared_norm')
        attention_dx=self._norm_backward(self.contract.attention_norm,saved['norms'][self.contract.attention_norm],normalized_gradient)
        dx=self._add(residual,attention_dx,'backward_input')
        self.pending=None
        return dx,named

    def rebind(self,boundary,extra=(),*,observe_completed_bucket_scratch=False):
        """Retire ALL lazy tensors, including hidden attention/activation state."""
        tensors = [v for v in (self.cosine,self.sine) if v is not None]
        if self.partial_rope is not None:
            tensors.extend(self.partial_rope.tensors)
        if self.logical_head_attention is not None:
            tensors.extend(self.logical_head_attention.tensors)
        retire_eager_layer_scratch = getattr(
            self.eager_attention, 'completed_layer_destination_cache_retirement', False)
        rebind_eager = (self.numerical_contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay'
                or self.interleaved_position_contract is not None or self.frozen_baddbmm_contract is not None
                or self.cached_position_contract is not None
                or retire_eager_layer_scratch
                or bool(getattr(getattr(self,'eager_attention',None),'split_positions',())))
        if rebind_eager:
            tensors.extend(self.eager_attention.tensors)
        tensors.extend((*self.destinations.values.values(),*extra))
        if self.gated_mlp is not None:
            tensors.extend(self.gated_mlp.boundary_tensors())
        for norm in self.norms.values():
            tensors.extend(norm[:2])
        for owner in self.native_norms.values():
            tensors.extend(owner.boundary_tensors())
        for owner in self.projections.values():
            if getattr(owner,'typed_projection_checkpoint',False):
                tensors.extend(owner.boundary_tensors())
                continue
            tensors.extend(v for v in (owner.weight,owner.bias,owner.a,owner.b) if v is not None)
            if owner.pending is not None:
                p = owner.pending
                tensors.extend((p.source,p.rank_hidden,p.lora_a,p.lora_b))
        if self.pending is not None:
            tensors.extend(self.pending['attention'].saved_tensors)
            a = self.pending['activation']
            if a is not None:
                if self.mlp_activation_contract is None:
                    tensors.extend(v for v in (a.source,a.tanh) if v is not None)
                else:
                    tensors.extend((a.source,*(value for _index,value in a.saved)))
            for slot,norm in self.pending['norms'].items():
                tensors.extend(norm.tensors if slot in self.native_norms else
                               (norm.normalized_fp32,norm.reciprocal_std_fp32,norm.weight))
        unique = tuple({id(v):v for v in tensors}.values())
        leaves = tuple(boundary(unique))
        if len(unique) != len(leaves) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a,b in zip(unique,leaves)):
            raise ValueError('dense layer boundary changed its tensor contract')
        mapping = dict(zip(map(id,unique),leaves))
        rebind = lambda value:None if value is None else mapping[id(value)]
        self.cosine,self.sine = rebind(self.cosine),rebind(self.sine)
        if self.partial_rope is not None:
            self.partial_rope.rebind(mapping)
        if self.logical_head_attention is not None:
            self.logical_head_attention.rebind(mapping)
        if rebind_eager:
            self.eager_attention.rebind(mapping)
        if self.gated_mlp is not None:
            # Rebind before the shared destination dictionary is mutated.
            self.gated_mlp.rebind_leaves(mapping)
        for owner in self.native_norms.values():
            owner.rebind_leaves(mapping)
        if self.gated_mlp is None:
            self.destinations.values.update({n:rebind(v) for n,v in self.destinations.values.items()})
        self.norms.update({n:(rebind(w),rebind(b),e) for n,(w,b,e) in self.norms.items()})
        for owner in self.projections.values():
            if getattr(owner,'typed_projection_checkpoint',False):
                owner.rebind_leaves(mapping)
                continue
            owner.weight,owner.bias,owner.a,owner.b = map(rebind,(owner.weight,owner.bias,owner.a,owner.b))
            if owner.pending is not None:
                p = owner.pending
                owner.pending = replace(p,source=rebind(p.source),rank_hidden=rebind(p.rank_hidden),
                    lora_a=rebind(p.lora_a),lora_b=rebind(p.lora_b))
        if self.pending is not None:
            context = self.pending['attention']
            context.saved_tensors = tuple(map(rebind,context.saved_tensors))
            a = self.pending['activation']
            if a is not None:
                if self.mlp_activation_contract is None:
                    self.pending['activation'] = replace(a,source=rebind(a.source),tanh=rebind(a.tanh))
                else:
                    self.pending['activation'] = replace(a,source=rebind(a.source),
                        saved=tuple((index,rebind(value)) for index,value in a.saved))
            self.pending['norms'] = {n:(v.rebind(lambda values:tuple(map(rebind,values))) if n in self.native_norms else
                replace(v,normalized_fp32=rebind(v.normalized_fp32),
                reciprocal_std_fp32=rebind(v.reciprocal_std_fp32),weight=rebind(v.weight)))
                for n,v in self.pending['norms'].items()}
        # All live projections, checkpoints, positions and extra outputs have
        # completed the SAME preexisting boundary. Only opted-in typed owners
        # release cache references; saved aliases remain strongly referenced.
        release_attention_boundary_scratch((self.logical_head_attention,getattr(self,'eager_attention',None)),retired_tensors=leaves)
        from .dense_compiled_prenorm_profile import uses_compiled_prenorm_batch
        if (getattr(self,'checkpoint_bound_destination_lifetime',False)
                or getattr(self.logical_head_attention,'completed_layer_destination_cache_retirement',False)):
            self.destinations.release_all_after_boundary(retired_tensors=leaves)
        elif retire_eager_layer_scratch or uses_compiled_prenorm_batch(
                self.dropout_controller, batch_size=self.batch_size, sequence_length=self.sequence_length):
            # As in the phased chain, retain one-time ThreeFry state targets.
            # All other cache entries are scratch. Saved backward tensors
            # own their references independently of the destination cache.
            scratch = tuple(name for name, value in self.destinations.values.items()
                            if value.dtype != torch.int32 or tuple(value.shape) != (32, 32))
            self.destinations.release_after_boundary(scratch, retired_tensors=leaves)
        if observe_completed_bucket_scratch:
            self.observe_completed_bucket_scratch(leaves)
        return tuple(map(rebind,extra))
