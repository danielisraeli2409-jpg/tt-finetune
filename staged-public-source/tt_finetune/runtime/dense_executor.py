"""Explicit variable-role dense executor construction, NOT default admission.

Reuses the public resident checkpoint/export interface and existing clip/AdamW
owner. Construction is not qualification: attention, input and whole-workflow
acceptance require their own emitted evidence. No checkpoint-name dispatch.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from collections import Counter
from types import SimpleNamespace

import torch

from .dense_buckets import BucketedDenseTrainingEngine
from .dense_causal_edges import dense_bucketed_causal_host_edges
from .dense_ordinary_layer import DenseOrdinaryLayer
from .dense_packed_state import pack_dense_adapters
from .dense_state import collect_dense_state
from .descriptor_cache import resolve_descriptor_bundle
from .execution_planner import ResidentQualification
from .execution_runtime import ResidentCausalLMExecutor, _bundle_sha256, _rotary_owner
from .streamed_executor import streamed_data_geometry
from .dense_score_discovery import observes_frozen_baddbmm_stack


def dense_input_semantics_provenance(host_edges):
    """Small observed input trees; no frozen weight copy or execution claim."""
    def literals(value):
        if isinstance(value, torch.dtype):
            return str(value)
        if isinstance(value, (tuple, list)):
            return tuple(literals(item) for item in value)
        return value
    return {sequence: dict(tree=literals(plan.tree), hidden_size=plan.hidden_size,
        lookups=[dict(path=path, shape=tuple(weight.shape), dtype=str(weight.dtype),
                      runtime_token_indices=indices is None) for path, weight, indices in plan.lookups],
        **(dict(native_input_norms=[dict(path=path,epsilon=epsilon,
            contract='actual_bf16_frozen_affine_norm_owned_identity_decomposed_adjoint_v1',
            model_affine_dtype='torch.bfloat16',algorithm_identity='privately_owned_row_scale_offset',
            normalization_input='private_raw_word_copy',numerical_accepted=False)
            for path,_weight,_bias,epsilon,kind in plan.norms if kind=='native'])
            if any(kind=='native' for _,_,_,_,kind in plan.norms) else {}),
        scope='actual_input_probe_not_evolving_execution_proof')
        for sequence, plan in sorted(host_edges.plans.items())}


def dense_native_input_norm_provenance(host_edges, sequence_buckets):
    """Include native INPUT ownership even without a special output contract.

    Normalization is an observed input semantic, not a softcap/output feature.
    Preserve legacy documents when no native input norm was observed. This
    records configured owners, not their execution or numerical acceptance.
    """
    plans = getattr(host_edges, 'plans', {})
    if not any(kind == 'native' for plan in plans.values()
               for _path,_weight,_bias,_epsilon,kind in getattr(plan, 'norms', ())):
        return None
    for sequence in sequence_buckets:
        host_edges.plan_for(sequence)
    return dense_input_semantics_provenance(host_edges)


def configured_compiled_activation_provenance(engine):
    """Only actual selected literal owners; absent chains keep legacy metadata."""
    from .dense_compiled_activation_expression import DenseCompiledActivationExpression
    result=[]
    for index,owner in enumerate(getattr(getattr(engine,'chain',None),'layers',())):
        expression=getattr(getattr(owner,'mlp_activation_contract',None),'expression',None)
        if isinstance(expression,DenseCompiledActivationExpression):
            result.append(dict(layer_index=index,actual_expression=expression.provenance()))
    return result


def configured_dense_gradient_norm_provenance(engine):
    """Actual constructed owner selection, NOT execution/accuracy acceptance."""
    owner = getattr(getattr(engine, 'update_engine', None), 'clip_owner', None)
    if owner is None:
        return None
    from .source_typed_gradient_clip import SourceTypedGradientClip
    if isinstance(owner,SourceTypedGradientClip):return owner.provenance()
    from .dense_mixed_lane_update import MixedSourceTypedGradientClip
    if isinstance(owner,MixedSourceTypedGradientClip):return owner.provenance()
    return dict(reduction_contract=owner.norm_reduction_contract,
        gradient_layout_sha256=owner.gradient_layout_sha256,
        native_grouped_norms=owner.native_grouped_norms,
        dense_staged_norms=owner.dense_staged_norms,
        norm_batches=owner.norm_batches, spilled_norm_roles=owner.spilled_norm_roles,
        spilled_norm_workspace_bytes=owner.spilled_norm_workspace_bytes,
        configured_child_programs_NOT_measured=owner.physical_programs,
        numerical_accepted=False, selection_NOT_execution_proof=True)


def configured_streamed_statistics_provenance(engine):
    """Report instantiated precision owners, not geometry-based execution proof.

    Only the initial constructed SDPA chain is described. Lazy buckets and
    executed binary/resource identities still require their own runtime evidence.
    Eager checkpoint documents and existing CPU/default SDPA reports are intact.
    """
    from .dense_head_attention import DenseLogicalHeadAttention
    layers = getattr(getattr(engine, 'chain', None), 'layers', ())
    replay = getattr(engine, 'compiled_replay_owner', None)
    if replay is not None:
        from .dense_centered_compiled_replay import CenteredCompiledReplay
        if isinstance(replay,CenteredCompiledReplay):
            profile=getattr(engine,'centered_compiled_profile',None)
            if profile is None or profile.replay is not replay:
                raise ValueError('centered replay provenance lost the actual engine profile')
            return dict(backward_owner='library_original_compiled_TT_centered_shared_norm_replay',
                configured_centered_replay=profile.provenance(),
                owner_provenance_scope='configured_typed_owners_and_live_counters_NOT_binary_proof')
        from .dense_cached_affine_replay import DenseCachedAffineReplay
        if isinstance(replay, DenseCachedAffineReplay):
            from .dense_cached_split_attention import DenseCachedSplitEagerAttention, COMPILED_CACHED_REPLAY_CONTRACTS
            if not layers or any(type(layer.eager_attention) is not DenseCachedSplitEagerAttention
                    or layer.logical_head_attention is not None
                    or getattr(layer.gated_mlp, 'cached_affine_replay_owner', None) is not replay
                    or layer.attention_execution_contract.key_scalar_precision not in COMPILED_CACHED_REPLAY_CONTRACTS
                    for layer in layers):
                raise ValueError('cached replay provenance requires every actual typed eager/checkpoint owner')
            # The attention backward itself is unchanged owned_bounded_eager.
            return dict(configured_cached_affine_replay=replay.provenance(),
                owner_provenance_scope='initial_constructed_chain_plus_live_replay_counters_NOT_binary_proof')
        from .dense_affine_gated_replay import DenseAffineGatedReplay,affine_gated_provenance
        if isinstance(replay,DenseAffineGatedReplay):
            return affine_gated_provenance(engine)
        from .dense_scaled_rms_replay import ScaledRMSReplay
        if isinstance(replay,ScaledRMSReplay):
            from .dense_scaled_rms_profile import scaled_rms_provenance
            return scaled_rms_provenance(engine)
        from .dense_module_compiled_replay import DenseModuleCompiledReplay
        if isinstance(replay,DenseModuleCompiledReplay):
            from .dense_module_qk_head_attention import DenseModuleQKHeadAttention
            if not layers or any(not isinstance(layer.logical_head_attention,DenseModuleQKHeadAttention)
                    or not layer.logical_head_attention.sdk_loss_forward
                    or not getattr(layer.logical_head_attention,'module_joint_bound',False)
                    or getattr(layer,'compiled_replay_owner',None) is not replay
                    or layer.eager_attention is not None for layer in layers):
                raise ValueError('compiled module provenance requires its actual complete typed SDK/joint owners')
            return dict(backward_owner='library_original_compiled_TT_module_joint_replay',
                configured_original_contract_attention=[dict(layer_index=i,**layer.logical_head_attention.provenance())
                    for i,layer in enumerate(layers)],configured_module_replay=replay.provenance(),
                owner_provenance_scope='initial_constructed_chain_only_not_executed_binary_proof')
        from .dense_compiled_parallel_replay import DenseCompiledParallelReplay
        if isinstance(replay, DenseCompiledParallelReplay):
            from .dense_compiled_attention import DenseCompiledAttention
            if not layers or any(not isinstance(layer.logical_head_attention, DenseCompiledAttention)
                    or layer.eager_attention is not None for layer in layers):
                raise ValueError('compiled parallel provenance requires its actual SDPA owners')
            return dict(backward_owner='library_architecture_safe_compiled_TT_parallel_affine_replay',
                configured_original_contract_attention=[dict(layer_index=i, **layer.logical_head_attention.provenance())
                    for i,layer in enumerate(layers)],
                configured_parallel_replay=replay.provenance(),
                owner_provenance_scope='initial_constructed_chain_only_not_executed_binary_proof')
        from .dense_compiled_affine_replay import DenseCompiledAffineReplay
        if isinstance(replay, DenseCompiledAffineReplay):
            from .dense_eager_layer_attention import DenseEagerLayerAttention
            if not layers or any(not isinstance(layer.eager_attention, DenseEagerLayerAttention)
                    or layer.logical_head_attention is not None for layer in layers):
                raise ValueError('compiled affine replay provenance requires its actual eager owners')
            return dict(backward_owner='library_architecture_safe_compiled_TT_affine_pre_norm_replay',
                configured_original_contract_attention=[dict(layer_index=i,**(
                    layer.eager_attention.provenance() if hasattr(layer.eager_attention,'provenance') else dict(
                    owner_class=type(layer.eager_attention).__module__+'.'+type(layer.eager_attention).__qualname__,
                    execution_contract=layer.eager_attention.contract.provenance(),
                    physical_plan=vars(layer.eager_attention.plan).copy(),
                    saved_forward_contract='actual_FP32_softmax_and_BF16_PV_probability')))
                    for i,layer in enumerate(layers)],
                owner_provenance_scope='initial_constructed_chain_only_not_executed_binary_proof')
        from .dense_compiled_attention import DenseCompiledAttention
        if not layers or not all(isinstance(layer.logical_head_attention, DenseCompiledAttention) for layer in layers):
            raise ValueError('compiled replay provenance cannot mislabel mixed attention owners')
        return dict(backward_owner='library_original_compiled_TT_branch_replay',
            configured_original_contract_attention=[dict(layer_index=i, **layer.logical_head_attention.provenance())
                for i, layer in enumerate(layers)],
            owner_provenance_scope='initial_constructed_chain_only_not_executed_binary_proof')
    from .dense_compiled_bf16_attention import DenseCompiledBF16Attention
    compiled_bf16 = [dict(layer_index=i, **layer.logical_head_attention.provenance())
        for i, layer in enumerate(layers)
        if isinstance(getattr(layer, 'logical_head_attention', None), DenseCompiledBF16Attention)]
    if compiled_bf16:
        if len(compiled_bf16) != len(layers):
            raise ValueError('compiled BF16 adjoint provenance cannot mislabel mixed attention owners')
        return dict(backward_owner='native_compiled_BF16_score_FP32_softmax_probability_PV_adjoint',
            configured_original_contract_attention=compiled_bf16,
            owner_provenance_scope='initial_constructed_chain_only_not_executed_binary_proof')
    selected = []
    for index, layer in enumerate(layers):
        owner = getattr(layer, 'logical_head_attention', None)
        if (not isinstance(owner, DenseLogicalHeadAttention)
                or owner.device.type != 'xla'
                or owner.statistics_precision == 'sdk'):
            continue
        selected.append(dict(layer_index=index,
            owner_class=f'{type(owner).__module__}.{type(owner).__qualname__}',
            statistics_precision=owner.statistics_precision,
            physical_plan=vars(owner.plan).copy(),
            logical_head_dimension=owner.query_geometry.logical_dimension,
            saved_forward_contract=getattr(owner,'configured_saved_forward_contract',
                'q_k_v_actual_bf16_output_actual_fp32_lse'),
            **(dict(explicit_loss_and_adjoint_forward=owner.provenance())
                if getattr(owner,'sdk_loss_forward',False) else {}),
            kernel_builder=getattr(owner,'configured_attention_kernel_builder',
                'tt_finetune.kernels.tt_lang_explicit_scale_sdpa.build_tt_lang_explicit_scale_sdpa')))
    if not selected:
        return {}
    return dict(backward_owner=('owned_fp32_statistics_streamed' if len(selected)==len(layers)
                               else 'mixed_instantiated_attention_owners'),
        configured_streamed_statistics=selected,
        **(dict(configured_forward_checkpoint_lifetime=engine.forward_checkpoint_lifetime.provenance())
           if getattr(engine,'forward_checkpoint_lifetime',None) is not None else {}),
        owner_provenance_scope='initial_constructed_chain_only_not_executed_binary_proof')


def dense_rotary_provider(model, canonical):
    """Actual shared rotary module and logical width; no fake/padded tables."""
    descriptor = canonical.architecture
    if observes_frozen_baddbmm_stack(model,canonical):
        return None  # Actual unrotated score is fully observed before admission.
    if not descriptor.rope.uses_rope:
        return None
    from .dense_module_qk_rms_layer import is_module_qk_rms_state
    if is_module_qk_rms_state(canonical):
        # There are NO shared split-half tables. Each layer's actual two-input
        # module/table/outer mask is observed by preflight and its typed owner.
        # None/None is absence of a shared producer, never identity RoPE.
        return lambda sequence:(None,None)
    from .dense_centered_parallel_layer import is_centered_parallel_state
    if is_centered_parallel_state(canonical):
        # Per-layer actual consumption (including NoPE) is observed separately;
        # this is ONLY the existing real shared producer, never a fused guess.
        rotary = _rotary_owner(model, canonical.mapping.decoder_path)
        @torch.no_grad()
        def centered_tables(sequence):
            hidden=torch.zeros(1, sequence, descriptor.hidden_size, dtype=torch.bfloat16)
            positions=torch.arange(sequence).reshape(1, -1)
            values=tuple(v.detach().cpu().contiguous() for v in rotary(hidden, positions))
            if (len(values)!=2 or values[0].dtype!=values[1].dtype or
                    any(v.shape!=(1,sequence,descriptor.head_dimension)
                        or v.dtype not in (torch.bfloat16,torch.float32) for v in values)):
                raise ValueError('actual centered shared position producer differs from full physical geometry')
            return values
        return centered_tables
    import inspect
    from .dense_bf16_split_position_observation import actual_split_helper
    indexed = []
    for layer in canonical.mapping.layers:
        try:
            parameters=inspect.signature(actual_split_helper(model.get_submodule(layer.attention_path))).parameters
            indexed.append('position_ids' in parameters
                and parameters['position_ids'].default is inspect.Parameter.empty)
        except (ValueError, TypeError):
            indexed.append(False)
    if (any(indexed) and descriptor.norm_kind == 'rms_norm'
            and descriptor.block_norm_placement == 'sequential_pre_norm'):
        if not all(indexed):
            raise ValueError('indexed per-layer position requires complete distinct scaled RMS layer ownership')
        from .dense_promoted_split_position import observe_indexed_layer_tables
        def per_layer_tables(sequence):
            for layer in canonical.mapping.layers:
                observe_indexed_layer_tables(model, layer, tokens=sequence,
                    hidden_features=descriptor.hidden_size, head_dimension=descriptor.head_dimension)
            # Absence of SHARED tables; every layer captures its own producer.
            # This never inserts identity RoPE or chooses an arbitrary first layer.
            return None, None
        return per_layer_tables
    from .dense_position import observes_split_half_pairing
    if not all(observes_split_half_pairing(model.get_submodule(layer.attention_path),
               rotary_dimension=descriptor.rope.rotary_dimension) for layer in canonical.mapping.layers):
        # Inline frozen tables are per-layer, not a shared rotary nn.Module.
        # Each complete physical caller must be observed before allocation;
        # None/None is absence of SHARED split-half tables, not identity RoPE.
        from .dense_interleaved_position_observation import observe_mapped_interleaved_position
        from .dense_cached_split_position_observation import observe_mapped_cached_split_position
        def inline_tables(sequence):
            for index in range(len(canonical.layers)):
                cached = observe_mapped_cached_split_position(model,canonical,layer=index,tokens=sequence)
                if cached is not None:
                    continue
                if observe_mapped_interleaved_position(model,canonical,layer=index,tokens=sequence) is None:
                    raise ValueError('mixed inline/shared positional owners are not represented')
            return None,None
        return inline_tables
    rotary = _rotary_owner(model, canonical.mapping.decoder_path)

    @torch.no_grad()
    def tables(sequence):
        hidden = torch.zeros(1, sequence, descriptor.hidden_size, dtype=torch.bfloat16)
        positions = torch.arange(sequence).reshape(1, -1)
        values = tuple(value.detach().cpu().contiguous() for value in rotary(hidden, positions))
        expected = (1, sequence, descriptor.rope.rotary_dimension)
        if (len(values) != 2 or values[0].dtype!=values[1].dtype or any(value.shape != expected
                                   or value.dtype not in (torch.bfloat16,torch.float32)
                                   for value in values)):
            raise ValueError('dense rotary provider differs from actual logical geometry/dtype')
        if values[0].dtype==torch.float32:
            from .dense_fp32_split_position import observe_fp32_split_position
            for layer in canonical.mapping.layers:
                observe_fp32_split_position(model.get_submodule(layer.attention_path),
                    head_dimension=descriptor.head_dimension,rotary_dimension=descriptor.rope.rotary_dimension)
        return values

    return tables


def validate_dense_plan(canonical, plan,*,global_observation=None,module_observations=None,functional_output=None,
                        functional_forward=None,promoted_ordinal=None,promoted_sequence=None):
    """Reject stale discovery, different targets or rank before any TT build."""
    from .dense_module_qk_rms_layer import is_module_qk_rms_state
    module_qk=is_module_qk_rms_state(canonical)
    if module_qk:
        from .dense_module_qk_observation import ModuleQKCausalBucket
        if (not isinstance(module_observations,dict)
                or set(module_observations)!=set(range(len(canonical.layers)))):
            raise NotImplementedError('heterogeneous/module QK admission needs EVERY actual physical layer owner')
        for index,layer in enumerate(canonical.layers):
            cosine,sine,bucket=module_observations[index]
            d=canonical.architecture.for_layer(index)
            if (not isinstance(bucket,ModuleQKCausalBucket)
                    or bucket.observation.batch_size!=plan.batch_size
                    or (bucket.observation.fused_layout.query_heads,bucket.observation.fused_layout.kv_heads,
                        bucket.observation.fused_layout.head_dimension)!=(d.attention_heads,d.kv_heads,d.head_dimension)
                    or any(norm is None or norm.native_caller is None
                        for norm in (layer.input_norm,layer.post_norm,layer.query_norm,layer.key_norm))
                    or layer.query_norm.path!=bucket.observation.query_norm_path
                    or layer.key_norm.path!=bucket.observation.key_norm_path
                    or layer.query_norm.native_caller!=bucket.observation.query_caller
                    or layer.key_norm.native_caller!=bucket.observation.key_caller):
                raise ValueError('module QK plan differs from actual per-layer norm/geometry authority')
    elif module_observations is not None:
        raise ValueError('non-module plan cannot borrow module QK admission authority')
    if canonical.architecture.layer_geometries and not module_qk:
        raise NotImplementedError('heterogeneous dense metadata requires per-layer execution owners before native admission')
    if canonical.mapping.functional_tied_head_source_sha256 is not None:
        if not module_qk or functional_output is None:
            raise NotImplementedError('functional tied head discovery requires actual outer caller ownership before native admission')
        from .dense_functional_tied_causal_edges import validate_functional_output_contracts
        validate_functional_output_contracts(canonical,functional_output,batch_size=plan.batch_size)
    elif functional_output is not None:
        raise ValueError('ordinary output cannot borrow functional tied head authority')
    norms = [canonical.final_norm] + [norm for layer in canonical.layers for norm in (
        layer.input_norm, layer.post_norm, layer.query_norm, layer.key_norm,
        *(value for _, value in layer.block_norms))]
    from .dense_native_layer_norm import validate_native_norm_state
    for norm in norms:
        if norm is not None and (norm.native_caller is not None or norm.weight is None):
            from .dense_rms_norm_caller import DenseRMSNormCaller
            width = (norm.native_caller.hidden_width if isinstance(norm.native_caller, DenseRMSNormCaller)
                else canonical.architecture.hidden_size)
            validate_native_norm_state(norm,hidden_width=width)
    if any(norm is not None and (norm.native_caller is not None or norm.weight is None)
           for layer in canonical.layers for norm in (layer.query_norm,layer.key_norm)) and (
                canonical.architecture.block_norm_placement != 'branch_post_norm' and not module_qk):
        raise NotImplementedError('native Q/K normalization has no represented owner')
    from .dense_batch_geometry import compiled_dense_batch_candidate,projected_postnorm_batch_candidate
    from .dense_compiled_dropout_selection import verify_functional_forward_geometry
    from .dense_ordinal_affine_engine import verify_promoted_ordinal_geometry

    promoted_batch = verify_promoted_ordinal_geometry(promoted_ordinal,canonical,plan.batch_size,promoted_sequence)
    postnorm_batch=projected_postnorm_batch_candidate(canonical,plan.batch_size)
    if (not (compiled_dense_batch_candidate(canonical,plan.batch_size)
             or postnorm_batch and global_observation is not None or promoted_batch
             or verify_functional_forward_geometry(functional_forward,canonical,plan.batch_size,
                   plan.sequence_geometry.physical_sequence_length))
            or canonical.architecture.semantic_fingerprint != plan.architecture.semantic_fingerprint
            or bool(canonical.global_projections)!=(global_observation is not None)):
        raise ValueError('dense plan must own this actual represented batch architecture and all global semantics')
    actual_tokens=plan.batch_size*plan.sequence_length
    if (plan.logical_tokens!=actual_tokens
            or plan.physical_tokens!=plan.sequence_geometry.planned_projection_rows(plan.batch_size)):
        raise ValueError('dense plan token geometry differs from its actual batch/sequence')
    if global_observation is not None:
        from .dense_global_causal_edges import validate_global_observation
        validate_global_observation(canonical,global_observation,
            **(dict(batch_size=plan.batch_size) if postnorm_batch else {}))
    module_roster=getattr(canonical,'trainable_roster',None)
    typed_ia3=getattr(plan,'adapter_kind','lora')in('ia3','modules')
    from .dense_state import frozen_projection_only
    targets = tuple(p for p in canonical.projections if typed_ia3 or
                    ((module_roster is None or p.logical_rank is not None) and not frozen_projection_only(p)))
    ranks = {projection.logical_rank for projection in targets}
    if typed_ia3:
        from .dense_state import bind_dense_trainable_plan
        bind_dense_trainable_plan(canonical,plan)
        if ranks!={None}or plan.physical_rank is not None:
            raise ValueError('Typed IA3 plan must not invent logical or physical LoRA rank')
    elif (ranks != {plan.rank} or isinstance(plan.rank, bool) or plan.rank <= 0
            or plan.physical_rank != (plan.rank + 31) // 32 * 32):
        raise ValueError('dense plan must match every actual logical/physical adapter rank')
    actual = Counter((projection.role, projection.weight_out_in.shape[1], projection.weight_out_in.shape[0])
                     for projection in targets)
    planned = Counter()
    for target in (plan.projection_targets if typed_ia3 else plan.lora_targets):
        key = (target.role, target.input_features, target.output_features)
        if key in planned or isinstance(target.instances, bool) or target.instances <= 0:
            raise ValueError('dense plan targets must be unique actual projection geometries')
        planned[key] = target.instances
    if actual != planned:
        raise ValueError('dense plan targets differ from the actual variable-role adapters')


def preflight_dense_layers(model, canonical, *, rotary_provider=None,dropout_controller=None,
                           tokens=32,external_mask_observations=None,frozen_block_inputs=None,
                           frozen_score_observations=None,batch_size=1):
    """Small actual-consumer observation; never device execution/acceptance."""
    if frozen_block_inputs is not None or observes_frozen_baddbmm_stack(model,canonical):
        if frozen_score_observations is not None and (type(frozen_score_observations) is not dict or frozen_score_observations):
            raise ValueError('frozen preflight observations require an empty explicit layer map')
        if rotary_provider is not None:
            raise ValueError('actual frozen-score stack must not acquire rotary tables')
        from dataclasses import replace
        from .dense_frozen_block_inputs import observe_dense_frozen_block_inputs
        frozen = (observe_dense_frozen_block_inputs(model,canonical,tokens=tokens,
            **(dict(batch_size=batch_size) if batch_size!=1 else {}))
            if frozen_block_inputs is None else frozen_block_inputs)
        if frozen.batch_size!=batch_size or frozen.tokens!=tokens:
            raise ValueError('frozen preflight changed actual physical batch/sequence geometry')
        contracts=[]
        for index in range(len(canonical.layers)):
            if batch_size==1:
                owner=DenseOrdinaryLayer.from_frozen_baddbmm_model(model,canonical,layer=index,
                    tokens=tokens,device='cpu',frozen_inputs=frozen,dropout_controller=dropout_controller)
                observation=owner.frozen_baddbmm_contract
            else:
                metadata=DenseOrdinaryLayer.observe_frozen_baddbmm_model(model,canonical,layer=index,
                    tokens=tokens,frozen_inputs=frozen,dropout_controller=dropout_controller)
                observation=metadata['frozen_baddbmm_contract']
            contracts.append(replace(observation.arithmetic,
                eager_mask_provenance=tuple(observation.mask_contract.provenance().items())))
            if frozen_score_observations is not None:
                frozen_score_observations[index]=observation
        return tuple(contracts)
    cosine, sine = (None, None) if rotary_provider is None else rotary_provider(tokens)
    contracts=[]
    external_masks={} if external_mask_observations is None else external_mask_observations
    from .dense_batch_geometry import projected_postnorm_batch_candidate
    postnorm_batch=projected_postnorm_batch_candidate(canonical,batch_size)
    from .dense_module_qk_rms_layer import is_module_qk_rms_state
    if is_module_qk_rms_state(canonical) and not external_masks:
        from .dense_module_qk_observation import observe_module_qk_causal_buckets
        external_masks.update(observe_module_qk_causal_buckets(model,canonical,tokens=tokens,batch_size=batch_size))
    if is_module_qk_rms_state(canonical) and batch_size!=1:
        # Actual HOST module/mask/residual/MLP observations, not a CPU attention
        # implementation masquerading as the selected XLA compact owner.
        from .dense_module_qk_rms_layer import bind_module_qk_rms_state
        from .dense_module_causal_domain import module_causal_domain,actual_finite_causal_pattern
        bound=bind_module_qk_rms_state(model,canonical,tokens=tokens,observations=external_masks,
                                      batch_size=batch_size)
        for index,layer in enumerate(bound.layers):
            cosine,sine,bucket=external_masks[index]
            module_causal_domain(bucket,layer.query_norm,layer.key_norm,cosine,sine,
                                 mask_pattern=actual_finite_causal_pattern(bucket))
            contracts.append(bucket.observation.execution)
        return tuple(contracts)
    for index in range(len(canonical.layers)):
        if canonical.architecture.for_layer(index).block_norm_placement == 'pre_post_norm':
            # The actual XLA owner may use two-axis softcap. A complete CPU
            # training owner would select a different, query-only workspace
            # merely to return its observed contract, incorrectly applying
            # that unselected implementation's scratch guard to preflight.
            from .dense_pre_post_norm_layer import DensePrePostNormLayer
            observed = DensePrePostNormLayer.observe_model(model, canonical,
                layer=index, tokens=tokens, cosine=cosine,
                dropout_controller=dropout_controller, external_mask_observations=external_masks)
            contracts.append(observed['attention_contract'])
            continue
        owner=DenseOrdinaryLayer.from_model(model, canonical, layer=index, tokens=tokens,
            device='cpu', cosine=cosine, sine=sine,dropout_controller=dropout_controller,
            external_mask_observations=external_masks,
            **(dict(batch_size=batch_size) if postnorm_batch else {}))
        contracts.append(owner.attention_execution_contract)
    return tuple(contracts)


def validate_dense_attention_buckets(contracts, sequence_buckets,*,per_bucket_contracts=None):
    """Reject actual eager context overflow BEFORE descriptors/device allocation.

    Tiny consumer probes establish semantics, not permission to enlarge the
    original mask table. Check tokenized physical buckets, not a configured
    maximum that may never occur. Existing SDPA admission remains unchanged.
    """
    for index,contract in enumerate(contracts):
        if contract.algorithm != 'eager':
            continue
        from .dense_softcap_attention import DenseSoftcapAttentionContract
        if isinstance(contract, DenseSoftcapAttentionContract):
            contract.requires_softcap_eager()
        else:
            contract.requires_bounded_eager()
        provenance=dict(contract.eager_mask_provenance)
        if provenance.get('producer_kind')=='actual_generated_bucket':
            for tokens in sequence_buckets:
                observed=None if per_bucket_contracts is None else per_bucket_contracts.get(tokens)
                if observed is None or len(observed)!=len(contracts):
                    raise ValueError('generated eager masks require actual full per-layer physical bucket observations')
                actual=dict(observed[index].eager_mask_provenance)
                if isinstance(contract, DenseSoftcapAttentionContract):
                    if not isinstance(observed[index], DenseSoftcapAttentionContract):
                        raise ValueError('softcap physical bucket lost its typed actual consumer')
                    observed[index].requires_softcap_eager()
                    from dataclasses import replace
                    if replace(contract, eager_mask_provenance=(), position_provenance=()) != replace(
                            observed[index], eager_mask_provenance=(), position_provenance=()):
                        raise ValueError('softcap consumer differs across actual physical buckets')
                if (actual.get('validated_physical_tokens')!=tokens or actual.get('table_tokens')!=tokens
                        or actual.get('producer_sha256')!=provenance.get('producer_sha256')):
                    raise ValueError('generated eager mask authority differs from the actual physical bucket')
            continue
        ceiling=dict(contract.eager_mask_provenance).get('table_tokens')
        if type(ceiling) is not int or ceiling <= 0:
            raise ValueError('dense eager physical buckets require an actual observed mask context ceiling')
        if any(type(tokens) is not int or tokens <= 0 or tokens > ceiling for tokens in sequence_buckets):
            raise ValueError('dense eager actual physical bucket exceeds the observed mask context ceiling')


def build_dense_executor(model, *, plan, decoder_path, device, data_report,
                         cache_root, runtime_source_hash,dropout_seed=None,
                         frozen_rotary_compile_options=None,frozen_storage_policy=None,
                         fp32_position_materializer=None,
                         centered_position_materializer=None, four_norm_position_materializer=None,
                         affine_gated_position_materializer=None,execution_reserved_bytes=0,
                         softcap_workspace_pressure=None, public_bf16_loss_pressure=None,
                         variable_layerwise=False):
    if getattr(model,'_tt_source_fp32_selection',None)is not None:
        raise ValueError('This version trains BF16 base models only')
    if (not isinstance(runtime_source_hash, str) or len(runtime_source_hash) != 64
            or any(character not in '0123456789abcdef' for character in runtime_source_hash)):
        raise ValueError('dense executor requires a recorded runtime source SHA256')
    plan.require_admitted()
    if next(model.parameters()).device.type != 'cpu':
        raise ValueError('dense executor requires the host model before device transfer')
    device = torch.device(device)
    from .dense_compiled_dropout_selection import (
        requested_compiled_dropout_schedule,observe_compiled_dropout_controller)
    compiled_dropout_schedule=requested_compiled_dropout_schedule()
    from native_engine.source_rng import selected_true_batch
    pending_compiled_prenorm_batch = compiled_dropout_schedule is not None and selected_true_batch()
    if compiled_dropout_schedule is not None and device.type != 'xla':
        raise ValueError('compiled dropout replay has no CPU execution fallback')
    sequence_geometry=plan.sequence_geometry
    buckets, initial_sequence = streamed_data_geometry(data_report, context_ceiling=plan.sequence_length,
        pad_to_multiple_of=sequence_geometry.pad_to_multiple_of)
    from .dense_trainable_bridge import requires_dense_module_state,collect_dense_module_state
    if frozen_storage_policy is not None:
        from .native_frozen_storage_plan import SourceFrozenStoragePlan
        if not isinstance(frozen_storage_policy,SourceFrozenStoragePlan)or frozen_storage_policy.model is not model:
            raise ValueError('Frozen storage executor requires its exact original model policy')
        frozen_storage_policy.validate()
    module_trainables=requires_dense_module_state(model)or(frozen_storage_policy is not None and frozen_storage_policy.reduced)
    collect=collect_dense_module_state if module_trainables else collect_dense_state
    canonical = collect(model,allow_projection_expressions=
        (getattr(model,'_tt_dense_projection_expressions',False)is True or
         frozen_storage_policy is not None and frozen_storage_policy.reduced),
        allow_lora_input_dropout=getattr(model,'_tt_native_lora_input_dropout_candidate',False)is True)
    # HOST probes discover unchanged architecture/shape/precision semantics.
    # They cannot execute or numerically validate compressed device storage.
    uncompressed_canonical=canonical
    if frozen_storage_policy is not None and frozen_storage_policy.reduced:
        from .native_frozen_storage_plan import bind_canonical_frozen_storage
        canonical=bind_canonical_frozen_storage(canonical,model,frozen_storage_policy)
    discovery_model=canonical.geometry_discovery_model if module_trainables else model
    from .dense_state import bind_dense_trainable_plan
    plan=bind_dense_trainable_plan(canonical,plan)
    if getattr(model, '_tt_native_frame_layers', None) is not None:
        from .dense_frame_layerwise import build_frame_executor
        if not variable_layerwise or module_trainables or frozen_storage_policy or compiled_dropout_schedule:
            raise ValueError("Frame-bound attention requires the admitted dense Layerwise configuration")
        return build_frame_executor(model, canonical, plan=plan, device=device, decoder_path=decoder_path,
            buckets=buckets, initial=initial_sequence, cache_root=cache_root, runtime_source_hash=runtime_source_hash)
    if getattr(model,'_tt_dense_phased_sequential_owned',False):
        from .dense_promoted_executor import build_promoted_executor
        from .dense_phased_sequential_observation import observe_phased_sequential_profile
        from .dense_phased_sequential_engine import PhasedSequentialTrainingEngine
        observed_buckets=tuple(sorted(set(data_report['bucketing']['planned_physical_sequence_buckets'])))
        return build_promoted_executor(model,canonical,plan=plan,decoder_path=decoder_path,
            device=device,buckets=observed_buckets,initial_sequence=initial_sequence,cache_root=cache_root,
            runtime_source_hash=runtime_source_hash,dropout_seed=dropout_seed,
            profile_factory=observe_phased_sequential_profile,engine_type=PhasedSequentialTrainingEngine)
    if getattr(model,'_tt_dense_mixed_parallel_owned',False):
        from functools import partial
        from .dense_promoted_executor import build_promoted_executor
        from .dense_mixed_parallel_profile import observe_mixed_parallel_profile
        from .dense_mixed_parallel_chain import MixedParallelLayerChain
        from .dense_mixed_parallel_engine import MixedParallelTrainingEngine
        observed_buckets=tuple(sorted(set(data_report['bucketing']['planned_physical_sequence_buckets'])))
        layerwise_budget = getattr(model, '_tt_native_mixed_layerwise_budget_bytes', None)
        profile_factory = observe_mixed_parallel_profile
        if layerwise_budget is not None:
            profile_factory = partial(profile_factory, layerwise_budget_bytes=layerwise_budget)
        return build_promoted_executor(model,canonical,plan=plan,decoder_path=decoder_path,
            device=device,buckets=observed_buckets,initial_sequence=initial_sequence,cache_root=cache_root,
            runtime_source_hash=runtime_source_hash,dropout_seed=dropout_seed,
            profile_factory=profile_factory,chain_type=MixedParallelLayerChain,
            engine_type=MixedParallelTrainingEngine)
    if getattr(model,'_tt_dense_promoted_stochastic_owned',False):
        from .dense_promoted_executor import build_promoted_executor
        # Declared boundaries can include unused context ceilings. This typed
        # owner stages quadratic FP32 inputs and must reserve/observe only the
        # actual tokenized physical bucket plan, not hypothetical boundaries.
        observed_buckets=tuple(sorted(set(data_report['bucketing']['planned_physical_sequence_buckets'])))
        profile_factory=None
        if getattr(model,'_tt_dense_promoted_functional',False):
            from .dense_promoted_functional_profile import observe_promoted_functional_ordinal_profile

            profile_factory=observe_promoted_functional_ordinal_profile
        return build_promoted_executor(model,canonical,plan=plan,decoder_path=decoder_path,
            device=device,buckets=observed_buckets,initial_sequence=initial_sequence,cache_root=cache_root,
            runtime_source_hash=runtime_source_hash,dropout_seed=dropout_seed,profile_factory=profile_factory)
    from .dense_module_qk_rms_layer import is_module_qk_rms_state,bind_module_qk_rms_state
    module_qk=is_module_qk_rms_state(canonical)
    module_buckets={}
    functional_outputs={}
    if module_qk:
        from .dense_module_qk_observation import observe_module_qk_causal_buckets
        for sequence in buckets:
            module_buckets[sequence]=observe_module_qk_causal_buckets(discovery_model,canonical,tokens=sequence,
                batch_size=plan.batch_size)
        canonical=bind_module_qk_rms_state(discovery_model,canonical,tokens=initial_sequence,
            observations=module_buckets[initial_sequence],batch_size=plan.batch_size)
        if canonical.mapping.functional_tied_head_source_sha256 is not None:
            from .dense_functional_tied_output import observe_functional_tied_output
            functional_outputs={sequence:observe_functional_tied_output(model,canonical,tokens=sequence,
                batch_size=plan.batch_size)
                for sequence in buckets}
    from .dense_centered_parallel_layer import is_centered_parallel_state
    centered_parallel=is_centered_parallel_state(canonical)
    sequential_rms=(canonical.architecture.norm_kind=='rms_norm'
                and canonical.architecture.block_norm_placement=='sequential_pre_norm' and not module_qk)
    scaled_rms=False
    if sequential_rms:
        from .dense_sequential_rms_state import bind_sequential_rms_state,DenseScaledBlockContract
        canonical,residual_contracts=bind_sequential_rms_state(discovery_model,canonical)
        scaled_rms=all(isinstance(contract,DenseScaledBlockContract)for contract in residual_contracts)
    discovery_canonical=canonical
    if frozen_storage_policy is not None and frozen_storage_policy.reduced:
        from dataclasses import replace
        # Preserve every actual typed norm/QK observation attached above. Only
        # storage-specific projection routing is absent from the HOST probe.
        discovery_canonical=replace(canonical,
            layers=tuple(replace(layer,projections=original.projections)
                for layer,original in zip(canonical.layers,uncompressed_canonical.layers,strict=True)),
            global_projections=uncompressed_canonical.global_projections,
            frozen_storage_policy=None)
    # Paired evolving globals require complete actual caller observation.
    # No absent-final-norm or global guard is relaxed without this authority.
    from .dense_batch_geometry import projected_postnorm_batch_candidate
    postnorm_batch=projected_postnorm_batch_candidate(canonical,plan.batch_size)
    global_host=None
    if canonical.global_projections:
        from .dense_global_causal_edges import dense_global_causal_host_edges
        global_host=dense_global_causal_host_edges(canonical,model,
            sequence_buckets=buckets,initial_sequence=initial_sequence,
            dropout_namespace='decoder.input',
            **(dict(batch_size=plan.batch_size) if postnorm_batch else {}))
        for sequence in buckets:
            global_host.plan_for(sequence)
    functional=getattr(model,'_tt_dense_functional_forward',None)
    functional_controller=None if functional is None else functional[0]
    if functional is not None and (buckets!=(initial_sequence,) or device.type!='xla'
            or module_trainables or compiled_dropout_schedule is not None or variable_layerwise):
        raise ValueError('functional forward owner requires its single fixed Direct compilation geometry')
    validate_dense_plan(canonical, plan,global_observation=(
        None if global_host is None else global_host.plans[initial_sequence]),
        functional_forward=functional_controller,
        **(dict(module_observations=module_buckets[initial_sequence],
            functional_output=tuple(functional_outputs.values()) if functional_outputs else None) if module_qk else {}))
    if decoder_path != canonical.mapping.decoder_path:
        raise ValueError('dense executor decoder path differs from the observed stack')
    rotary = dense_rotary_provider(discovery_model, canonical)
    from .training_dropout import instantiated_has_training_dropout
    dropout_controller=functional_controller
    if dropout_controller is None and instantiated_has_training_dropout(model):
        from .dense_dropout import DenseDropoutController
        dropout_controller=DenseDropoutController(seed=dropout_seed)
    if postnorm_batch and (global_host.plans[initial_sequence].dropout_sites
            or compiled_dropout_schedule is not None or dropout_controller is None):
        raise ValueError('projected batched post-norm requires the original residual-only SplitMix clock')
    # Tiny actual-consumer probes precede TT descriptors and device allocation.
    # Never replace the checkpoint's eager precision/dropout/local semantics
    # with default Flash merely because its projection shapes happen to fit.
    per_bucket_contracts={}
    external_masks=module_buckets
    frozen_inputs={};frozen_score_observations={}
    if functional is not None:
        masks=functional[1]
        if set(masks)!=set(range(len(canonical.layers))) or any(
                mask.table_tokens!=initial_sequence for _,mask in masks.values()):
            raise ValueError('functional forward needs the actual attention mask consumer of every layer')
        attention_contracts=tuple(masks[i][0] for i in range(len(canonical.layers)))
        per_bucket_contracts[initial_sequence]=attention_contracts
        external_masks={initial_sequence:masks}
    elif module_qk:
        for sequence in buckets:
            per_bucket_contracts[sequence]=preflight_dense_layers(discovery_model,discovery_canonical,rotary_provider=rotary,
                dropout_controller=dropout_controller,tokens=sequence,
                external_mask_observations=module_buckets[sequence],batch_size=plan.batch_size)
        attention_contracts=per_bucket_contracts[initial_sequence]
    elif observes_frozen_baddbmm_stack(model,canonical):
        from .dense_frozen_block_inputs import observe_dense_frozen_block_inputs
        for sequence in buckets:
            frozen_inputs[sequence]=observe_dense_frozen_block_inputs(model,canonical,tokens=sequence,
                **(dict(batch_size=plan.batch_size) if plan.batch_size!=1 else {}))
            frozen_score_observations[sequence]={}
            per_bucket_contracts[sequence]=preflight_dense_layers(discovery_model,discovery_canonical,
                dropout_controller=dropout_controller,tokens=sequence,frozen_block_inputs=frozen_inputs[sequence],
                frozen_score_observations=frozen_score_observations[sequence],
                **(dict(batch_size=plan.batch_size) if plan.batch_size!=1 else {}))
        attention_contracts=per_bucket_contracts[initial_sequence]
    else:
        initial_external_masks={}
        attention_contracts=preflight_dense_layers(discovery_model, discovery_canonical, rotary_provider=rotary,
            dropout_controller=dropout_controller,external_mask_observations=initial_external_masks,
            **(dict(batch_size=plan.batch_size) if postnorm_batch else {}))
        if sequential_rms:
            for sequence in buckets:
                per_bucket_contracts[sequence]=(attention_contracts if sequence==32 else
                    preflight_dense_layers(discovery_model,discovery_canonical,rotary_provider=rotary,
                        dropout_controller=dropout_controller,tokens=sequence))
        if initial_external_masks:
            for sequence in buckets:
                masks=initial_external_masks if sequence==32 else {}
                per_bucket_contracts[sequence]=(attention_contracts if sequence==32 else
                    preflight_dense_layers(discovery_model,discovery_canonical,rotary_provider=rotary,dropout_controller=dropout_controller,
                        tokens=sequence,external_mask_observations=masks))
                external_masks[sequence]=masks
        if centered_parallel and plan.batch_size!=1:
            from .dense_centered_parallel_layer import observe_centered_causal_buckets
            # Observe the actual batched decoder/masks and shared per-S tables.
            # The small B1 projection probes above establish helper semantics;
            # their mask observations cannot authorize a different batch.
            external_masks={sequence:observe_centered_causal_buckets(model,canonical,
                tokens=sequence,batch_size=plan.batch_size) for sequence in buckets}
    validate_dense_attention_buckets(attention_contracts, buckets,per_bucket_contracts=per_bucket_contracts)
    import os
    from .dense_cached_split_attention import (
        CachedSplitAttentionContract,select_cached_attention_precision,cached_key_scalar_identity)
    cached_key_precision=select_cached_attention_precision(
        per_bucket_contracts if set(per_bucket_contracts)==set(buckets) else {},
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),device=device)
    from .dense_cached_affine_norm import select_cached_affine_norm_precision
    cached_key_precision=select_cached_affine_norm_precision(canonical,model=model,
        precision=cached_key_precision,
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
        device=device,sequence_buckets=buckets,batch_size=plan.batch_size,
        base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None))
    from .dense_cached_affine_replay import select_cached_affine_replay_precision
    cached_key_precision=select_cached_affine_replay_precision(canonical,model=model,
        precision=cached_key_precision,dropout_controller=dropout_controller,
        base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None))
    cached_key_identity=None
    if cached_key_precision is not None:
        from dataclasses import replace
        cached_key_identity=cached_key_scalar_identity(per_bucket_contracts,precision=cached_key_precision)
        per_bucket_contracts={sequence:tuple(replace(contract,key_scalar_precision=cached_key_precision)
            for contract in contracts) for sequence,contracts in per_bucket_contracts.items()}
        attention_contracts=tuple(replace(contract,key_scalar_precision=cached_key_precision)
            if type(contract) is CachedSplitAttentionContract else contract for contract in attention_contracts)
    # CPU constructor observations remain intact. The XLA module path owns a
    # distinct frozen compiler-constant profile for EACH actual layer/bucket.
    if module_qk and device.type == 'xla':
        from .dense_compiled_module_position import compiled_module_qk_buckets
        external_masks = {sequence: compiled_module_qk_buckets(model, module_buckets[sequence])
            for sequence in buckets}
    from .dense_numerical_contracts import (select_dense_numerical_contract, admit_compiled_parallel_memory,
        admit_compiled_affine_memory)
    from .streamed_compiled_replay import original_attention_family_for_plan
    reference_attention_family=(original_attention_family_for_plan(plan)
        if canonical.architecture.block_norm_placement=='branch_post_norm' else None)
    numerical = select_dense_numerical_contract(canonical, attention_contracts=attention_contracts,
        sequence_buckets=buckets, device=device, batch_size=plan.batch_size, dropout_controller=dropout_controller,
        **({'reference_attention_family':reference_attention_family} if reference_attention_family is not None else {}))
    if module_trainables and numerical.contract is not None:
        raise NotImplementedError('Trainable module state needs binding to the selected source-qualified replay; existing frozen replay is not silently replaced')
    from .dense_batch_geometry import (compiled_affine_gated_batch_candidate,compiled_scaled_rms_batch_candidate,compiled_unscaled_rms_batch_candidate,
        compiled_raw_affine_gqa_batch_candidate,compiled_four_norm_batch_candidate,compiled_centered_batch_candidate,
        compiled_frozen_batch_candidate,compiled_shared_affine_batch_candidate,compiled_module_qk_batch_candidate)
    pending_module_batch=(plan.batch_size!=1 and module_qk
        and compiled_module_qk_batch_candidate(canonical,plan.batch_size))
    if pending_module_batch:
        from .dense_two_axis_module_attention import module_attention_memory_owner_class,DenseTwoAxisModuleAttention
        if device.type!='xla' or module_attention_memory_owner_class() is not DenseTwoAxisModuleAttention:
            raise NotImplementedError('module QK batch needs its actual selected XLA two-axis owner')
    pending_shared_batch=(plan.batch_size!=1 and compiled_shared_affine_batch_candidate(canonical,plan.batch_size))
    pending_affine_gated_batch=(plan.batch_size!=1 and compiled_affine_gated_batch_candidate(canonical,plan.batch_size))
    pending_scaled_rms_batch=(plan.batch_size!=1 and scaled_rms and compiled_scaled_rms_batch_candidate(canonical,plan.batch_size))
    pending_unscaled_rms_batch=(plan.batch_size!=1 and sequential_rms and not scaled_rms
        and compiled_unscaled_rms_batch_candidate(canonical,plan.batch_size))
    pending_raw_gqa_batch=(plan.batch_size!=1 and compiled_raw_affine_gqa_batch_candidate(canonical,plan.batch_size))
    pending_four_norm_batch=(plan.batch_size!=1 and compiled_four_norm_batch_candidate(canonical,plan.batch_size))
    pending_centered_batch=(plan.batch_size!=1 and compiled_centered_batch_candidate(canonical,plan.batch_size))
    pending_frozen_batch=(plan.batch_size!=1 and bool(frozen_inputs)
        and compiled_frozen_batch_candidate(canonical,plan.batch_size))
    if plan.batch_size != 1 and functional is None and not postnorm_batch and not pending_compiled_prenorm_batch and not pending_affine_gated_batch and not pending_scaled_rms_batch and not pending_unscaled_rms_batch and not pending_raw_gqa_batch and not pending_four_norm_batch and not pending_centered_batch and not pending_frozen_batch and not pending_shared_batch and not pending_module_batch and (
            numerical.batch_size != plan.batch_size or numerical.contract not in (
            'architecture_safe_compiled_tt_affine_pre_norm_replay','original_compiled_tt_branch_replay',
            'original_compiled_tt_pre_norm_replay',
            'original_tt_safe_streamed_branch_reported_checkpoints_v1',
            'architecture_safe_compiled_tt_parallel_affine_replay')):
        raise NotImplementedError('true dense batches require their represented affine/eager or bounded branch numerical owner')
    compiled_parallel_memory = admit_compiled_parallel_memory(canonical, numerical,
        base_estimated_device_bytes=getattr(plan, 'estimated_device_bytes', None))
    from .dense_compact_affine_memory import public_compact_affine_requested, admit_compact_affine_memory
    compact_affine_requested = device.type == 'xla' and public_compact_affine_requested(numerical)
    # The public owner is genuinely two-axis; the legacy quadratic admission
    # is retained for low-level legacy execution only. Its replacement needs
    # the actual packed state and is bound below, before any device engine.
    compiled_affine_memory = (None if compact_affine_requested else
        admit_compiled_affine_memory(canonical, numerical,
            base_estimated_device_bytes=getattr(plan, 'estimated_device_bytes', None)))
    from .dense_resident_replay_memory import admit_compact_resident_replay_memory
    compact_replay_memory = (admit_compact_resident_replay_memory(canonical, numerical,
        base_estimated_device_bytes=getattr(plan, 'estimated_device_bytes', None))
        if numerical.contract in ('original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay') else None)
    if numerical.contract=='original_tt_safe_streamed_branch_reported_checkpoints_v1':
        from .dense_safe_streamed_branch import admit_safe_branch_memory
        compact_replay_memory=admit_safe_branch_memory(canonical,numerical,
            base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None))
    from .dense_compiled_frozen_profile import compiled_frozen_profile_matches,admit_compiled_frozen_memory
    compiled_frozen_frontend=bool(frozen_inputs and compiled_frozen_profile_matches(canonical,
        frozen_score_observed=bool(frozen_inputs),
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),device=device,
        dropout_controller=dropout_controller,other_numerical_contract=numerical.contract))
    from .dense_two_axis_frozen_score_attention import (
        compiled_frozen_score_attention_owner_class,DenseTwoAxisFrozenScoreAttention)
    compact_frozen_frontend=compiled_frozen_frontend and (
        compiled_frozen_score_attention_owner_class() is DenseTwoAxisFrozenScoreAttention)
    if pending_frozen_batch and not compact_frozen_frontend:
        raise NotImplementedError('actual frozen batches require their observed original-TT bounded numerical owner')
    compiled_frozen_memory=(admit_compiled_frozen_memory(canonical,sequence_buckets=buckets,
        batch_size=plan.batch_size,base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None))
        if compiled_frozen_frontend and not compact_frozen_frontend else None)
    if compiled_frozen_frontend:
        # Reobserve ONLY static full-prefix operands under the selected numerical
        # contract. Public BF16 tables and actual consumer semantics stay intact.
        # One bucket-private recipe is shared by all matching attention layers;
        # actual TT materialization is deferred to the owned engine constructor.
        from .dense_frozen_block_inputs import observe_dense_frozen_block_inputs
        for sequence,old in tuple(frozen_inputs.items()):
            fresh=observe_dense_frozen_block_inputs(model,canonical,tokens=sequence,capture_compiled_products=True,
                **(dict(batch_size=plan.batch_size) if plan.batch_size!=1 else {}))
            before,after=old.provenance(),fresh.provenance()
            after.pop('compiled_static_FP32_products',None)
            if before!=after:raise ValueError('compiled frozen product changed public prefix semantics')
            frozen_inputs[sequence]=fresh
    if compact_frozen_frontend:
        from dataclasses import replace
        from .dense_compiled_frozen_bias import actual_product_for
        observed={sequence:tuple(replace(value,compiled_frozen_product=actual_product_for(frozen_inputs[sequence],value.bias))
            for _,value in sorted(frozen_score_observations[sequence].items())) for sequence in buckets}
        compiled_frozen_memory=admit_compiled_frozen_memory(canonical,sequence_buckets=buckets,
            batch_size=plan.batch_size,base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None),
            attention_observations=observed)
    from .dense_centered_norm_contract import select_centered_norm_contract,centered_norm_checkpoint_identity
    centered_norm_contract=select_centered_norm_contract(canonical,
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
        sequence_buckets=buckets,device=device,batch_size=plan.batch_size,
        other_numerical_contract=numerical.contract,dropout_controller=dropout_controller)
    import os
    from .dense_raw_affine_profile import select_raw_affine_norm_profile
    raw_affine_profile=select_raw_affine_norm_profile(canonical,
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
        sequence_buckets=buckets,device=device,other_numerical_contract=numerical.contract,
        dropout_controller=dropout_controller,attention_contracts=attention_contracts,batch_size=plan.batch_size)
    if raw_affine_profile is not None:
        raw_affine_profile=raw_affine_profile.with_projection_backward(model)
    if pending_raw_gqa_batch and (raw_affine_profile is None
            or raw_affine_profile.batch_size!=plan.batch_size
            or not raw_affine_profile.compact_gqa_geometry or not raw_affine_profile.compiled_gqa_adjoint):
        raise NotImplementedError('true raw GQA batches require their actual observed bounded numerical profile')
    frozen_rotary_audit={}
    if numerical.contract in ('original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay',
            'original_tt_safe_streamed_branch_reported_checkpoints_v1'):
        from .dense_compiled_rotary import compiled_scalar_rotary_provider
        observed_rotary=rotary
        rotary = compiled_scalar_rotary_provider(model, canonical, rotary, sequence_buckets=buckets)
        from .compiled_fp32_rotary_materialization import bind_dense_fp32_rotary_placement
        rotary,frozen_rotary_audit=bind_dense_fp32_rotary_placement(model,canonical,observed_rotary,rotary,
            device=device,numerical_contract=numerical.contract,compile_options=frozen_rotary_compile_options,
            sequence_buckets=buckets,memory_admission=compact_replay_memory,batch_size=plan.batch_size,
            materializer=fp32_position_materializer)
    output_contract=None
    softcap_audit=dict(frozen_rotary_audit)
    if compiled_parallel_memory is not None:
        softcap_audit['dense_compiled_parallel_memory'] = compiled_parallel_memory
    if compiled_affine_memory is not None:
        softcap_audit['dense_compiled_affine_memory'] = compiled_affine_memory
    if compiled_frozen_memory is not None:
        softcap_audit['dense_compiled_frozen_frontend'] = compiled_frozen_memory
        softcap_audit['dense_compiled_frozen_bias_identity']={str(sequence):[
            dict(table=index,**product.identity()) for index,product in value.compiled_products]
            for sequence,value in frozen_inputs.items()}
    if functional_outputs:
        output_contract=tuple(functional_outputs.values())
        softcap_audit['dense_functional_tied_output']=[value.provenance() for value in output_contract]
    if (sequential_rms or centered_parallel)and not module_trainables:
        from .dense_scalar_causal_edges import observe_dense_scalar_output,observe_dense_head_output
        output_contract=(observe_dense_head_output(model,canonical)if sequential_rms
                         else observe_dense_scalar_output(model,canonical))
        softcap_audit['dense_scalar_output']=output_contract.provenance()
    if (canonical.architecture.norm_kind=='rms_norm'
            and canonical.architecture.block_norm_placement=='pre_post_norm'):
        from .dense_softcap_attention import DenseSoftcapAttentionContract
        from .dense_softcap_causal_edges import observe_dense_softcap_output
        if not attention_contracts or not all(isinstance(contract,DenseSoftcapAttentionContract)
                                              for contract in attention_contracts):
            raise ValueError('public four-norm execution requires all actual typed softcap consumers')
        output_contract=observe_dense_softcap_output(model,canonical)
        softcap_audit['dense_softcap_output']=output_contract.provenance()
        policy=getattr(model,'_tt_native_attention_backend_policy',None)
        if policy is not None:
            softcap_audit['dense_attention_backend_policy']=policy
    from .dense_four_norm_profile import select_four_norm_profile
    four_norm_profile=select_four_norm_profile(canonical,
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
        sequence_buckets=buckets,device=device,other_numerical_contract=numerical.contract,
        dropout_controller=dropout_controller,
        **(dict(batch_size=plan.batch_size) if plan.batch_size != 1 else {}))
    if pending_four_norm_batch and (four_norm_profile is None or four_norm_profile.batch_size != plan.batch_size):
        raise NotImplementedError('true four-boundary batches require the actual bounded literal numerical profile')
    if four_norm_profile is not None and raw_affine_profile is not None:
        raise ValueError('four-norm and raw-affine numerical profiles cannot share one engine')
    compact_softcap_memory=None
    if four_norm_profile is not None:
        from .dense_two_axis_softcap_attention import configured_softcap_memory_policy,CANDIDATE_POLICY
        if configured_softcap_memory_policy()==CANDIDATE_POLICY:
            from .dense_softcap_attention_memory import admit_compact_softcap_memory
            compact_softcap_memory=admit_compact_softcap_memory(canonical,sequence_buckets=buckets,
                batch_size=plan.batch_size,contracts=per_bucket_contracts,masks=external_masks,
                numerical_profile=four_norm_profile,base_estimated_device_bytes=plan.estimated_device_bytes,
                execution_reserved_bytes=execution_reserved_bytes)
    from .dense_scaled_rms_profile import select_scaled_rms_profile
    scaled_rms_selection=select_scaled_rms_profile(canonical,
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
        sequence_buckets=buckets,device=device,batch_size=plan.batch_size,
        output_contract=output_contract,attention_contracts=per_bucket_contracts.get(initial_sequence,attention_contracts),
        base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None),other_numerical_contract=numerical.contract,
        dropout_controller=dropout_controller)if scaled_rms else None
    if scaled_rms_selection is not None and (four_norm_profile is not None or raw_affine_profile is not None):
        raise ValueError('scaled RMS profile cannot share another numerical selection')
    if pending_scaled_rms_batch and scaled_rms_selection is None:
        raise NotImplementedError('true scaled RMS batches require their actual observed bounded numerical profile')
    unscaled_rms_batch_selection=None
    if pending_unscaled_rms_batch:
        from .dense_unscaled_rms_batch import (configured_unscaled_rms_batch_policy,CANDIDATE_POLICY,
            select_unscaled_rms_batch_profile)
        if configured_unscaled_rms_batch_policy()!=CANDIDATE_POLICY:
            raise NotImplementedError('Unscaled RMS batches require their distinct original typed numerical policy')
        unscaled_rms_batch_selection=select_unscaled_rms_batch_profile(canonical,
            requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),device=device,
            batch_size=plan.batch_size,sequence_buckets=buckets,residual_contracts=residual_contracts,
            output_contract=output_contract,attention_contracts=per_bucket_contracts.get(initial_sequence,attention_contracts),
            other_numerical_contract=numerical.contract,dropout_controller=dropout_controller)
        if unscaled_rms_batch_selection is None:
            raise NotImplementedError('Actual unscaled RMS batch needs its independently observed norm/residual/attention owner')
    from .dense_affine_gated_profile import select_affine_gated_profile,compiled_affine_gated_rotary_provider
    affine_gated_selection=select_affine_gated_profile(canonical,
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
        sequence_buckets=buckets,device=device,batch_size=plan.batch_size,
        attention_contracts=per_bucket_contracts.get(initial_sequence,attention_contracts),
        base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None),
        other_numerical_contract=numerical.contract,dropout_controller=dropout_controller)
    if pending_affine_gated_batch and affine_gated_selection is None:
        raise NotImplementedError('true affine gated batches require their actual observed compact numerical profile')
    if affine_gated_selection is not None:
        if scaled_rms_selection is not None or four_norm_profile is not None or raw_affine_profile is not None:
            raise ValueError('affine gated profile cannot share another numerical selection')
        rotary=compiled_affine_gated_rotary_provider(model,affine_gated_selection,rotary,device=device,
            materialize=affine_gated_position_materializer)
    from .dense_centered_compiled_replay import select_centered_replay
    centered_replay_selection=select_centered_replay(canonical,norm_contract=centered_norm_contract,
        device=device,sequence_buckets=buckets,batch_size=plan.batch_size,output_contract=output_contract,
        base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None),
        reference_attention_family=(original_attention_family_for_plan(plan) if centered_norm_contract is not None else None))
    if pending_centered_batch and (centered_replay_selection is None
            or centered_replay_selection.batch_size!=plan.batch_size
            or centered_replay_selection.attention_memory_policy is None):
        raise NotImplementedError('true centered batches require their actual bounded literal replay selection')
    if centered_replay_selection is not None and centered_replay_selection.attention_memory_policy is None:
        from dataclasses import replace
        from .dense_centered_frozen_position import compile_centered_frozen_position
        frozen=compile_centered_frozen_position(model,centered_replay_selection,rotary,
            device=device,materialize=centered_position_materializer)
        centered_replay_selection=replace(centered_replay_selection,frozen_position=frozen)
    module_host=None
    if module_trainables:
        from .dense_module_causal_edges import dense_module_causal_host_edges
        module_host=dense_module_causal_host_edges(canonical,model,sequence_buckets=buckets,
            initial_sequence=initial_sequence,batch_size=plan.batch_size)
    host_edges = module_host if module_host is not None else global_host if global_host is not None else dense_bucketed_causal_host_edges(canonical, model,
        sequence_buckets=buckets, initial_sequence=initial_sequence,
        **(dict(batch_size=plan.batch_size) if plan.batch_size != 1 else {}),
        dropout_namespace=None if dropout_controller is None else 'decoder.input',
        **(dict(output_contract=output_contract) if output_contract is not None else {}))
    from .dense_adjacent_input_affine import select_adjacent_input_affine
    adjacent_input_selection=(select_adjacent_input_affine(host_edges,canonical)
        if compiled_frozen_frontend else None)
    compiled_linear_memory=None
    if compiled_dropout_schedule is not None:
        if dropout_controller is None or any(value is not None for value in (
                numerical.contract,raw_affine_profile,four_norm_profile,scaled_rms_selection,
                affine_gated_selection,centered_replay_selection)):
            raise ValueError('compiled dropout replay cannot share another numerical replay profile')
        input_sites=tuple(site for sequence in buckets for site in host_edges.plan_for(sequence).dropout_sites)
        dropout_controller=observe_compiled_dropout_controller(model,canonical,seed=dropout_seed,
            schedule=compiled_dropout_schedule,sequence_buckets=buckets,batch_size=plan.batch_size,
            input_sites=input_sites, observed_true_batch=pending_compiled_prenorm_batch)
        from .dense_compiled_linear_base import admit_compiled_linear_memory
        from .dense_compiled_prenorm_profile import uses_compiled_prenorm_profile
        if uses_compiled_prenorm_profile(dropout_controller):
            dropout_controller.select_probability_checkpoint_storage(
                execution_reserved_bytes=execution_reserved_bytes)
        compiled_linear_memory=admit_compiled_linear_memory(dropout_controller.linear_bases,
            base_estimated_device_bytes=plan.estimated_device_bytes,
            **(dict(additional_profile_resident_bytes=dropout_controller.additional_resident_bytes())
               if uses_compiled_prenorm_profile(dropout_controller) else {}))
    if output_contract is not None:
        # Instantiate every physical input plan before descriptor allocation.
        # Its actual scalar/dtype tree belongs to this new checkpoint identity.
        for sequence in buckets:
            host_edges.plan_for(sequence)
        softcap_audit['dense_input_semantics']=dense_input_semantics_provenance(host_edges)
    native_input_norm_metadata = dense_native_input_norm_provenance(host_edges,buckets)
    if native_input_norm_metadata is not None:
        softcap_audit['dense_input_semantics'] = native_input_norm_metadata
    # A shared affine/interleaved contract must observe the ACTUAL physical
    # attention consumer, not the default S32 constructor probe. Keep all
    # previously selected owners and CPU/AUTO admission unchanged.
    if (device.type=='xla' and os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto')=='original_tt'
            and len(buckets)==1 and numerical.contract is None and canonical.lm_head_bias is not None
            and canonical.architecture.norm_kind=='layer_norm'
            and canonical.architecture.block_norm_placement=='parallel_pre_norm'
            and canonical.architecture.mlp_activation=='gelu_new' and initial_sequence not in per_bucket_contracts):
        per_bucket_contracts[initial_sequence]=preflight_dense_layers(discovery_model,discovery_canonical,
            rotary_provider=rotary,dropout_controller=dropout_controller,tokens=initial_sequence)
    from .dense_shared_affine_profile import select_shared_affine_profile
    shared_affine_selection=select_shared_affine_profile(canonical,model=model,
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
        sequence_buckets=buckets,device=device,batch_size=plan.batch_size,
        attention_contracts=per_bucket_contracts.get(initial_sequence,attention_contracts),
        output_contract=getattr(getattr(host_edges,'output_edges',None),'contract',None),
        base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None),
        other_numerical_contract=numerical.contract,dropout_controller=dropout_controller)
    if pending_shared_batch and (shared_affine_selection is None or shared_affine_selection.batch_size!=plan.batch_size):
        raise NotImplementedError('true shared-affine batches require their actual observed bounded profile')
    if shared_affine_selection is not None and any(value is not None for value in (
            affine_gated_selection,scaled_rms_selection,four_norm_profile,raw_affine_profile)):
        raise ValueError('shared affine profile cannot share another numerical selection')
    if module_trainables:
        from .dense_trainable_bridge import pack_dense_module_state
        clip_order=None
        if len({value.dtype for value in canonical.logical_state().values()})>1:
            from .dense_source_clip_order import observe_source_clip_order
            clip_order=observe_source_clip_order(canonical.logical_state())
            softcap_audit['dense_source_clip_scalar_order']=clip_order
        packed=pack_dense_module_state(canonical,sequence_length=initial_sequence,batch_size=plan.batch_size,
            **(dict(source_norm_parameter_order=clip_order['source_norm_parameter_order'],
                source_identity=runtime_source_hash)if clip_order is not None else {}))
    else:packed = pack_dense_adapters(canonical, sequence_length=initial_sequence, batch_size=plan.batch_size,
        functional_forward=functional_controller,
        **(dict(global_observation=global_host.plan_for(initial_sequence)) if postnorm_batch else {}))
    from .streamed_memory import verify_dense_gradient_window
    verify_dense_gradient_window(model, packed)
    parameters = dict(model.named_parameters())
    logical = packed.logical_state()
    equal = {name: torch.equal(value.contiguous().view(torch.uint8),
                              parameters[name].detach().contiguous().view(torch.uint8))
             for name, value in logical.items()}
    if not equal or set(equal) != set(canonical.parameter_order) or not all(equal.values()):
        raise RuntimeError('dense packing changed actual logical PEFT bytes/ownership')
    plural_state=packed.abi_version=='plural_typed_matrix_parameters_v1'
    geometry=(None if plural_state else SimpleNamespace(admitted=True, optimizer_state_rows=packed.trainable_pages.shape[0],
        optimizer_gradient_prefix_pages=packed.gradient_plan.scratch_pages,
        optimizer_gradient_pages=packed.gradient_plan.gradient_pages))
    if compact_affine_requested:
        compiled_affine_memory = admit_compact_affine_memory(canonical,numerical,packed=packed,plan=plan)
        softcap_audit['dense_compiled_affine_memory'] = compiled_affine_memory
    if compiled_parallel_memory is not None and numerical.attention_memory_policy is not None:
        from .dense_parallel_training_memory import admit_parallel_training_memory
        compiled_parallel_memory = admit_parallel_training_memory(canonical,numerical,packed=packed,plan=plan,
            attention_memory=compiled_parallel_memory,host_edges=host_edges)
        softcap_audit['dense_compiled_parallel_memory'] = compiled_parallel_memory
    if shared_affine_selection is not None:
        from .public_attention_memory_policy import public_attention_memory_report
        if public_attention_memory_report() is not None:
            from dataclasses import replace
            from .dense_shared_affine_memory import admit_shared_affine_training_memory
            memory=admit_shared_affine_training_memory(canonical,shared_affine_selection,packed=packed,plan=plan)
            shared_affine_selection=replace(shared_affine_selection,physical_memory=memory,
                additional_reserved_bytes=memory['estimated_device_bytes']-plan.estimated_device_bytes)
    if compact_frozen_frontend:
        from .dense_frozen_training_memory import admit_frozen_training_memory,observe_frozen_training_expressions
        compiled_frozen_memory=admit_frozen_training_memory(canonical,packed=packed,plan=plan,
            attention_memory=compiled_frozen_memory,host_edges=host_edges,
            activation_expressions=observe_frozen_training_expressions(model,canonical))
        softcap_audit['dense_compiled_frozen_frontend']=compiled_frozen_memory
    from .public_attention_memory_policy import public_attention_memory_report
    update_workspace=None
    if device.type=='xla' and public_attention_memory_report() is not None:
        from .packed_update_memory import dense_packed_update_workspace
        from .execution_planner import HardwareCapabilities
        if variable_layerwise and packed.abi_version == 'dense_adapters_v1':
            from .public_training_memory_policy import bind_variable_layerwise_adamw_storage

            if len(buckets) < 2:
                raise ValueError('Variable Layerwise optimizer needs multiple validated physical buckets')
            bind_variable_layerwise_adamw_storage(packed.trainable_pages.shape[0])
        update_workspace=dense_packed_update_workspace(packed)
        update_memory=update_workspace.provenance()
        # This is only a necessary owned-buffer check, NOT a complete engine
        # admission estimate. Do not label the architectural logical-state
        # estimate as a physical peak or silently add serial private phases.
        budget=HardwareCapabilities().dram_bytes
        if estimated_memory_rejected(update_memory['known_owner_reserve_bytes'],budget):
            raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: packed update buffers alone exceed device budget; NOT measured hardware capacity')
        softcap_audit['dense_packed_update_workspace']=dict(update_memory,device_budget_bytes=budget)
        if module_qk:
            if len(buckets)!=1:
                raise NotImplementedError('complete module replay admission requires one actual physical bucket')
            from .dense_two_axis_module_attention import module_attention_memory_owner_class,DenseTwoAxisModuleAttention
            if module_attention_memory_owner_class() is not DenseTwoAxisModuleAttention:
                raise ValueError('complete module memory admission requires its actual two-axis owner')
            from .dense_module_training_memory import admit_module_training_memory
            softcap_audit['dense_module_owned_memory']=admit_module_training_memory(
                canonical,packed=packed,plan=plan,buckets=external_masks[initial_sequence],budget_bytes=budget)
    if softcap_workspace_pressure is not None and compact_softcap_memory is None:
        raise ValueError('softcap workspace retry requires the original complete packed owner')
    if compact_softcap_memory is not None:
        from .dense_softcap_attention_memory import admit_softcap_engine_memory
        compact_softcap_memory=admit_softcap_engine_memory(canonical,four_norm_profile,
            packed=packed,plan=plan,attention_memory=compact_softcap_memory,
            **(dict(loss_workspace_pressure=softcap_workspace_pressure) if softcap_workspace_pressure is not None else {}))
        if compact_softcap_memory.get('replay_checkpoint_schedule') is not None:
            four_norm_profile.physical_memory = compact_softcap_memory
        from .dense_four_norm_rotary_materialization import bind_four_norm_rotary_placement
        rotary,four_norm_rotary_audit=bind_four_norm_rotary_placement(model,canonical,rotary,four_norm_profile,
            device=device,compile_options=frozen_rotary_compile_options,memory_admission=compact_softcap_memory,
            materialize=four_norm_position_materializer)
        softcap_audit.update(four_norm_rotary_audit)
    if compact_replay_memory is not None and numerical.contract in (
            'original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay'):
        # The compact ATTENTION estimate alone omitted the real packed update,
        # global replay bank and public loss. Bind physical packing before any
        # engine/device upload; leave safe local replay and numerical owners alone.
        from .dense_global_replay_memory import admit_global_replay_memory
        compact_replay_memory=admit_global_replay_memory(canonical,numerical,
            packed=packed,plan=plan,attention_memory=compact_replay_memory)
    if affine_gated_selection is not None and affine_gated_selection.attention_memory_policy is not None:
        from dataclasses import replace
        from .dense_affine_gated_attention_memory import admit_affine_gated_replay_memory
        memory=admit_affine_gated_replay_memory(canonical,affine_gated_selection,packed=packed,plan=plan)
        affine_gated_selection=replace(affine_gated_selection,physical_memory=memory,
            additional_reserved_bytes=memory['estimated_device_bytes']-plan.estimated_device_bytes)
    if (device.type=='xla' and public_attention_memory_report() is not None
            and raw_affine_profile is not None and raw_affine_profile.compiled_gqa_adjoint):
        from .dense_two_axis_raw_gqa_attention import raw_gqa_attention_memory_owner_class, DenseTwoAxisRawSDKGQA
        if raw_gqa_attention_memory_owner_class() is DenseTwoAxisRawSDKGQA:
            from .dense_raw_gqa_memory import admit_raw_gqa_memory
            softcap_audit['dense_raw_gqa_owned_memory']=admit_raw_gqa_memory(canonical,raw_affine_profile,
                packed=packed,plan=plan)
            if softcap_audit['dense_raw_gqa_owned_memory'].get('replay_checkpoint_schedule') is not None:
                from dataclasses import replace
                raw_affine_profile=replace(raw_affine_profile,
                    physical_memory=softcap_audit['dense_raw_gqa_owned_memory'])
            from .segmented_resident_engine import symbolic_raw_gqa_initialization
            frozen = symbolic_raw_gqa_initialization(model, canonical, rotary, raw_affine_profile,
                compile_options=frozen_rotary_compile_options,
                memory_admission=softcap_audit['dense_raw_gqa_owned_memory'])
            if frozen is not None:
                rotary, raw_affine_profile, initialization_audit = frozen
                softcap_audit.update(initialization_audit)
            else:
                from .dense_raw_rotary_materialization import bind_raw_gqa_rotary_placement
                rotary,raw_rotary_audit=bind_raw_gqa_rotary_placement(model,canonical,rotary,raw_affine_profile,
                    device=device,compile_options=frozen_rotary_compile_options,
                    memory_admission=softcap_audit['dense_raw_gqa_owned_memory'])
                softcap_audit.update(raw_rotary_audit)
                from .dense_raw_frozen_affine import bind_raw_gqa_affine_placement
                raw_affine_profile,raw_affine_audit=bind_raw_gqa_affine_placement(canonical,raw_affine_profile,
                    device=device,compile_options=frozen_rotary_compile_options,
                    memory_admission=softcap_audit['dense_raw_gqa_owned_memory'])
                softcap_audit.update(raw_affine_audit)
    if scaled_rms_selection is not None and scaled_rms_selection.attention_memory_policy is not None:
        from dataclasses import replace
        from .dense_scaled_rms_memory import admit_scaled_rms_memory
        memory=admit_scaled_rms_memory(canonical,scaled_rms_selection,packed=packed,plan=plan)
        scaled_rms_selection=replace(scaled_rms_selection,physical_memory=memory,
            additional_reserved_bytes=memory['estimated_device_bytes']-plan.estimated_device_bytes)
        softcap_audit['dense_scaled_rms_owned_memory']=memory
    if unscaled_rms_batch_selection is not None:
        from dataclasses import replace
        from .dense_unscaled_rms_batch import admit_unscaled_rms_batch_memory
        memory=admit_unscaled_rms_batch_memory(canonical,unscaled_rms_batch_selection,packed=packed,plan=plan)
        unscaled_rms_batch_selection=replace(unscaled_rms_batch_selection,physical_memory=memory)
        softcap_audit['dense_unscaled_rms_batch_memory']=memory
    centered_position_factory=None
    if centered_replay_selection is not None and centered_replay_selection.attention_memory_policy is not None:
        from dataclasses import replace
        from .dense_centered_replay_memory import admit_centered_replay_memory
        from .public_training_memory_policy import choose_centered_training_storage,ordinal_storage_geometry
        centered_replay_selection,memory=choose_centered_training_storage(
            selection=centered_replay_selection,geometry=ordinal_storage_geometry(canonical,buckets,plan.batch_size),
            evaluate=lambda candidate:admit_centered_replay_memory(canonical,candidate,packed=packed,plan=plan,
                attention_buckets=external_masks))
        centered_replay_selection=replace(centered_replay_selection,physical_memory=memory,
            additional_reserved_bytes=memory['estimated_device_bytes']-plan.estimated_device_bytes)
        # No TT table factory or decoder upload before real packed admission.
        # Keep the actual frozen module and its trig ancestry unchanged.
        from .dense_centered_frozen_position import compile_centered_frozen_position
        frozen=compile_centered_frozen_position(model,centered_replay_selection,rotary,
            device=device,materialize=centered_position_materializer)
        centered_replay_selection=replace(centered_replay_selection,frozen_position=frozen)
        if memory.get('shared_literal_position_sources',False):
            from .dense_centered_position_factory import CenteredFrozenPositionFactory
            centered_position_factory=CenteredFrozenPositionFactory(centered_replay_selection,
                device=device,attention_buckets=external_masks)
        softcap_audit['dense_centered_owned_memory']=memory
    # Storage selection above may change the optimizer's private range plan.
    # Bind its FINAL metadata before creating the owner; retain bind_owner's
    # independent ABI/shape checks after construction.
    if update_workspace is not None:
        update_workspace=dense_packed_update_workspace(packed)
        softcap_audit['dense_packed_update_workspace']=dict(
            update_workspace.provenance(),device_budget_bytes=budget)
    from .dense_projection_expression import dense_projection_expression_memory
    projection_memory=dense_projection_expression_memory(canonical,sequences=buckets,batch_size=plan.batch_size)
    if projection_memory is not None:
        from .execution_planner import HardwareCapabilities
        baseline=max([plan.estimated_device_bytes]+[item['estimated_device_bytes']for item in softcap_audit.values()
            if isinstance(item,dict)and type(item.get('estimated_device_bytes'))is int])
        estimated=baseline+projection_memory['additional_conservative_reserve_bytes']
        budget=HardwareCapabilities().dram_bytes
        if estimated_memory_rejected(estimated,budget):
            raise MemoryError('DEVELOPMENT_MEMORY_EXCLUSION: typed projection physical workspace estimate exceeds development budget; NOT measured hardware OOM')
        projection_memory.update(existing_engine_reserve_bytes=baseline,estimated_device_bytes=estimated,
            development_budget_bytes=budget)
        softcap_audit['dense_projection_expression_workspace']=projection_memory
    if plural_state:
        from .dense_mixed_packed_state import mixed_update_policy_bundle
        descriptor=mixed_update_policy_bundle(cache_root,packed)
    elif packed.trainable_pages.dtype==torch.float32 or packed.abi_version=='typed_matrix_parameters_v1':
        from .dense_typed_state import typed_update_policy_bundle
        descriptor=typed_update_policy_bundle(cache_root,packed)
    else:descriptor = resolve_descriptor_bundle(cache_root, geometry, generate=True)
    # Bind global edges before public batch preparation; the engine creates
    # and binds their ONE packed optimizer authority. Ordinary paths retain
    # their existing construction/transfer order exactly.
    global_edges=None if global_host is None and module_host is None else host_edges.to(device,packed=packed,
        dropout_controller=dropout_controller)
    engine = BucketedDenseTrainingEngine(packed, model=model, descriptor_bundle=descriptor,
        device=device, sequence_buckets=buckets, max_seq_length=sequence_geometry.physical_sequence_length,
        rotary_provider=rotary,dropout_controller=dropout_controller,external_mask_observations=external_masks,
        tiled_parameter_prefix=variable_layerwise and packed.abi_version == 'dense_adapters_v1',
        **(dict(frozen_block_inputs=frozen_inputs) if frozen_inputs else {}),
        **(dict(global_edges=global_edges) if global_edges is not None else {}),
        **(dict(numerical_contract=numerical.contract) if numerical.contract is not None else {}),
        **(dict(raw_affine_norm_profile=raw_affine_profile) if raw_affine_profile is not None else {}),
        **(dict(four_norm_profile=four_norm_profile) if four_norm_profile is not None else {}),
        **(dict(scaled_rms_selection=scaled_rms_selection) if scaled_rms_selection is not None else {}),
        **(dict(unscaled_rms_batch_selection=unscaled_rms_batch_selection)if unscaled_rms_batch_selection is not None else{}),
        **(dict(affine_gated_selection=affine_gated_selection) if affine_gated_selection is not None else {}),
        **(dict(shared_affine_selection=shared_affine_selection) if shared_affine_selection is not None else {}),
        **(dict(centered_norm_contract=centered_norm_contract) if centered_norm_contract is not None else {}),
        **(dict(centered_position_factory=centered_position_factory) if centered_position_factory is not None else {}),
        **(dict(cached_key_scalar_precision=cached_key_precision) if cached_key_precision is not None else {}))
    if (numerical.contract=='original_tt_safe_streamed_branch_reported_checkpoints_v1'
            and (frozen_rotary_audit.get('dense_frozen_rotary_compile_contract',{}).get('selected_producer')
                =='actual_TT_FP32_module' or packed.shape.batch_size>1)):
        # The already-validated actual CPU-constant-disabled compiler contract
        # selects this boundary. Short/legacy callers keep their exact old
        # adjoint roots. Batched safe callers need the same completed MLP edges
        # independently of placement. No checkpoint/S/step selection or scratch.
        softcap_audit['dense_entry_mlp_adjoint_device_leaves']=\
            engine.compiled_replay_owner.bind_entry_mlp_adjoint_device_leaves(frozen_rotary_compile_options)
    if sequence_geometry.padding:
        engine.logical_sequence_ceiling=sequence_geometry.logical_sequence_length
        engine.sequence_padding_multiple = sequence_geometry.pad_to_multiple_of
    if update_workspace is not None:
        softcap_audit['dense_packed_update_workspace'].update(update_workspace.bind_owner(engine.update_engine))
    module_joint=None
    if (module_qk and device.type=='xla' and len(buckets)==1
            and all(type(p.logical_rank)is int and p.logical_rank > 0 and p.lora_scale==1. for p in canonical.projections)):
        from .dense_module_compiled_replay import DenseModuleCompiledReplay
        module_joint=DenseModuleCompiledReplay(engine)
        engine.compiled_replay_owner=module_joint
        engine.compiled_backward_recompute=True
    centered_profile=None
    if centered_replay_selection is not None:
        from .dense_centered_compiled_replay import CenteredCompiledProfile
        centered_profile=CenteredCompiledProfile(engine,centered_replay_selection)
    streamed_statistics_audit = configured_streamed_statistics_provenance(engine)
    compiled_activation_audit = configured_compiled_activation_provenance(engine)
    gradient_norm_audit = configured_dense_gradient_norm_provenance(engine)
    instantiated_backward_owner = streamed_statistics_audit.pop('backward_owner', None)
    if numerical.attention_memory_policy is not None and numerical.contract in (
            'original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay',
            'original_tt_safe_streamed_branch_reported_checkpoints_v1'):
        from .dense_two_axis_resident_replay_attention import DenseTwoAxisResidentReplayAttention
        actual=[layer.logical_head_attention for layer in engine.chain.layers]
        if not actual or not all(isinstance(owner,DenseTwoAxisResidentReplayAttention)
                and owner.numerical_contract==numerical.contract for owner in actual):
            raise ValueError('compact replay numerical selection differs from actual constructed attention owners')
        expected=compact_replay_memory['attention_workspaces'][initial_sequence] if compact_replay_memory is not None else ()
        observed=[owner.provenance() for owner in actual]
        if len(expected)!=len(observed) or any(row['owned_workspace']!=ledger
                for row,ledger in zip(observed,expected,strict=True)):
            raise ValueError('constructed compact replay attention differs from admitted actual workspace')
        softcap_audit['dense_resident_replay_attention_memory']=dict(
            configured_memory_policy=numerical.attention_memory_policy,
            numerical_engine_contract=numerical.contract,
            actual_attention_owners=[dict(layer_index=i,**row) for i,row in enumerate(observed)],
            selected_owned_memory=compact_replay_memory,
            metadata_snapshot='construction; runtime counters require actual dispatch evidence',
            no_full_attention_mask_probability_or_compiler_score_checkpoint=True,
            direct_prescaled_resident_contract_NOT_substituted=True,
            existing_base_memory_budget_unchanged=True,complete_physical_peak='UNKNOWN',
            numerical_or_lifecycle_accepted=False)
        instantiated_backward_owner='owned_resident_replay_two_axis'
    if (numerical.attention_memory_policy is not None
            and numerical.contract == 'architecture_safe_compiled_tt_parallel_affine_replay'):
        from .dense_two_axis_compiled_fp32_attention import DenseTwoAxisCompiledFP32Attention
        actual=[layer.logical_head_attention for layer in engine.chain.layers]
        if not actual or not all(isinstance(owner,DenseTwoAxisCompiledFP32Attention) for owner in actual):
            raise ValueError('compact parallel selection differs from actual constructed attention owners')
        expected=compiled_parallel_memory['attention_workspaces'][initial_sequence]
        observed=[owner.provenance() for owner in actual]
        if len(expected)!=len(observed) or any(row['owned_workspace']!=ledger
                for row,ledger in zip(observed,expected,strict=True)):
            raise ValueError('constructed compact parallel attention differs from admitted actual workspace')
        completed_layer_cache = compiled_parallel_memory.get('completed_layer_destination_cache')
        if completed_layer_cache is not None:
            from .dense_ordinary_layer import DenseOrdinaryLayer
            from .dense_compiled_parallel_replay import DenseCompiledParallelReplay
            replay = engine.compiled_replay_owner
            if (type(replay) is not DenseCompiledParallelReplay or replay.engine is not engine
                    or not completed_layer_cache['every_saved_checkpoint_alias_retained']
                    or any(type(layer) is not DenseOrdinaryLayer or layer.compiled_replay_owner is not replay
                           or layer.pending is not None or layer.dropout_controller is not None
                           for layer in engine.chain.layers)):
                raise ValueError('completed layer cache policy needs its idle original affine replay owners')
            for layer in engine.chain.layers:
                layer.checkpoint_bound_destination_lifetime = True
        softcap_audit['dense_parallel_attention_memory']=dict(
            configured_memory_policy=numerical.attention_memory_policy,
            numerical_engine_contract=numerical.contract,
            actual_attention_owners=[dict(layer_index=i,**row) for i,row in enumerate(observed)],
            selected_owned_memory=compiled_parallel_memory,
            metadata_snapshot='construction; runtime counters require actual dispatch evidence',
            no_full_attention_mask_probability_or_compiler_score_checkpoint=True,
            destination_caches_released_after_completed_enclosing_layer_boundary=True,
            saved_checkpoints_and_projection_roots_preserved_NOT_forced_shared_writes=True,
            existing_base_memory_budget_unchanged=True,complete_physical_peak='UNKNOWN',
            numerical_or_lifecycle_accepted=False)
        instantiated_backward_owner='owned_parallel_prescaled_two_axis'
    partial_audit=[dict(layer_index=index,
        layout=vars(owner.partial_qkv_observation.layout),
        consumer_kind=owner.partial_qkv_observation.consumer_kind,
        score_geometry=owner.partial_qkv_observation.score_geometry,
        backward_observation=owner.partial_backward_observation.provenance(),
        attention_owner=f'{type(owner.eager_attention).__module__}.{type(owner.eager_attention).__qualname__}',
        qualification='native_attention_component_and_public_qualification_pending')
        for index,owner in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if getattr(owner,'partial_qkv_observation',None) is not None]
    input_probe_metadata=[dict(physical_sequence_length=sequence,
        assignments=getattr(input_plan,'probe_metadata'),
        scope='configured_metadata_on_isolated_input_probe_only_not_original_model_or_attention_backend')
        for sequence,input_plan in sorted(host_edges.plans.items())
        if getattr(input_plan,'probe_metadata',())]
    input_numerical = (dict(numerical_contract=numerical.contract)
        if numerical.contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay' else {})
    from .dense_compiled_prenorm_profile import uses_compiled_prenorm_profile, PRENORM_INPUT_CONTRACT
    if uses_compiled_prenorm_profile(dropout_controller):
        input_numerical = dict(numerical_contract=PRENORM_INPUT_CONTRACT)
    from .dense_input_edges import select_native_input_affine_contract
    input_affine_contract = (select_native_input_affine_contract(host_edges.plans,
        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),device=device)
        if global_edges is None else None)
    if input_affine_contract is not None:
        input_numerical['native_affine_contract'] = input_affine_contract
        softcap_audit['compiled_input_affine_norm'] = dict(contract=input_affine_contract,
            owner='tt_finetune.runtime.dense_compiled_affine_norm.DenseCompiledAffineNorm',
            scope='observed_frozen_input_native_norm_slots_only',
            input_scalar_and_addition_contract_unchanged=True,
            numerical_accepted=False,lifecycle_accepted=False)
    if four_norm_profile is not None and four_norm_profile.physical_memory is not None:
        upload=four_norm_profile.physical_memory.get('output_upload_contract')
        if upload is not None:
            input_numerical['output_upload_contract']=upload
            softcap_audit['dense_frozen_output_upload_contract']=dict(contract=upload,
                unused_transposed_head_uploaded=False,public_linear_loss_math_unchanged=True)
    if centered_position_factory is not None:
        upload=centered_replay_selection.physical_memory['output_upload_contract']
        input_numerical['output_upload_contract']=upload
        softcap_audit['dense_frozen_output_upload_contract']=dict(contract=upload,
            unused_transposed_head_uploaded=False,public_linear_loss_math_unchanged=True)
        softcap_audit['dense_centered_shared_position_construction']=centered_position_factory.provenance()
    edges = global_edges if global_edges is not None else host_edges.to(device,
        dropout_controller=dropout_controller,**input_numerical)
    if compiled_frozen_frontend:
        from .dense_compiled_frozen_profile import bind_compiled_frozen_output
        if (not engine.chain.layers or not all(owner.compiled_frozen_frontend for owner in engine.chain.layers)
                or raw_affine_profile is not None):
            raise ValueError('compiled frozen frontend must retain all actual selected layer owners')
        edges.output_edges=bind_compiled_frozen_output(edges.output_edges,sequence_buckets=buckets,
            **(dict(batch_size=plan.batch_size) if plan.batch_size!=1 else {}))
        softcap_audit['dense_compiled_frozen_head']=edges.output_edges.coupled_head_provenance()
        from .dense_adjacent_input_affine import bind_adjacent_input_affine
        edges,adjacent_audit=bind_adjacent_input_affine(edges,engine,adjacent_input_selection)
        if adjacent_audit is not None:
            softcap_audit['dense_adjacent_input_affine']=adjacent_audit
            from .dense_adjacent_input_affine import static_adjacent_input_identity
            softcap_audit['dense_adjacent_input_affine_identity']=static_adjacent_input_identity(adjacent_audit)
        softcap_audit['dense_compiled_frozen_frontend']['actual_attention_owners']=[
            owner.eager_attention.owner.provenance() for owner in engine.chain.layers]
        if compact_frozen_frontend:
            expected=compiled_frozen_memory['attention_workspaces'][initial_sequence]
            actual=softcap_audit['dense_compiled_frozen_frontend']['actual_attention_owners']
            if len(actual)!=len(expected) or any(owner.get('owned_workspace')!=workspace
                    for owner,workspace in zip(actual,expected,strict=True)):
                raise ValueError('constructed frozen attention differs from admitted compact memory owner')
    if uses_compiled_prenorm_profile(dropout_controller):
        edges.output_edges = dropout_controller.bind_output(edges.output_edges)
    from .dense_cached_affine_norm import bind_cached_affine_output,configured_cached_affine_provenance
    cached_affine_audit=None
    if cached_key_precision is not None:
        edges.output_edges=bind_cached_affine_output(edges.output_edges,precision=cached_key_precision)
        from .dense_cached_affine_replay import bind_cached_replay_output
        edges.output_edges=bind_cached_replay_output(edges.output_edges,engine,precision=cached_key_precision)
        cached_affine_audit=configured_cached_affine_provenance(engine,edges.output_edges,
            precision=cached_key_precision,base_estimated_device_bytes=getattr(plan,'estimated_device_bytes',None))
    if shared_affine_selection is not None:
        from .dense_shared_affine_replay import bind_shared_affine_output
        edges.output_edges=bind_shared_affine_output(edges.output_edges,engine.shared_affine_profile)
    if affine_gated_selection is not None:
        from .dense_affine_gated_replay import bind_affine_gated_output
        edges.output_edges=bind_affine_gated_output(edges.output_edges,engine.compiled_replay_owner)
    if scaled_rms_selection is not None:
        from .dense_scalar_causal_edges import DenseScalarDeviceEdges
        if not isinstance(edges.output_edges,DenseScalarDeviceEdges):
            raise ValueError('scaled RMS replay requires its actual scalar causal output edge')
        edges.output_edges.bind_scaled_rms_profile(engine.scaled_rms_profile)
    typed_input_dropout = (packed.abi_version == 'typed_matrix_parameters_v1'
                           and any(projection.lora_dropout_source_module is not None
                                   for projection in canonical.projections))
    if (plan.batch_size==1 and sequential_rms and not scaled_rms and not module_qk
            and numerical.contract is None and not module_trainables and not typed_input_dropout):
        # Explicit norm-only OriginalTT source contract. Attention and all other
        # selected owners remain unchanged; failed old literal primal is not promoted.
        # Module endpoints already own the actual observed final norm/head
        # expression; they do not have the plain frozen output_edges wrapper.
        from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        from .dense_unscaled_rms_block import DenseUnscaledRMSBlockContract
        if (not isinstance(edges.output_edges,DenseNativeNormDeviceEdges)
                or any(type(contract)is not DenseUnscaledRMSBlockContract for contract in residual_contracts)):
            raise ValueError('Original unscaled B1 final norm lost its actual source block/head relation')
        edges.output_edges.bind_original_unscaled_rms_norm(canonical.final_norm,sequence_buckets=buckets)
    if unscaled_rms_batch_selection is not None:
        from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        if not isinstance(edges.output_edges,DenseNativeNormDeviceEdges):
            raise ValueError('Unscaled batch final norm must retain its actual plain causal-head owner')
        edges.output_edges.bind_unscaled_rms_batch_profile(unscaled_rms_batch_selection)
    if centered_norm_contract is not None:
        from .dense_scalar_causal_edges import DenseScalarDeviceEdges
        from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        final_edges=getattr(edges.output_edges,'base',None)
        if not isinstance(edges.output_edges,DenseScalarDeviceEdges) or not isinstance(final_edges,DenseNativeNormDeviceEdges):
            raise ValueError('literal centered contract requires the actual scalar head and typed final norm')
        final_edges.bind_centered_norm_contract(centered_norm_contract,sequence_buckets=buckets,
            **(dict(batch_size=plan.batch_size) if plan.batch_size!=1 else {}))
        if centered_profile is not None:
            edges.output_edges=centered_profile.bind_output(edges.output_edges)
    if four_norm_profile is not None:
        from .dense_softcap_causal_edges import DenseSoftcapDeviceEdges
        if not isinstance(edges.output_edges,DenseSoftcapDeviceEdges):
            raise ValueError('compiled four-norm profile requires its actual final softcap causal edge')
        if (four_norm_profile.physical_memory is not None
                and four_norm_profile.physical_memory.get('output_upload_contract') is not None
                and edges.output_edges.base.lm_head_weight_t is not None):
            raise ValueError('selected public-linear upload retained an unconsumed transposed head')
        edges.output_edges.bind_four_norm_profile(four_norm_profile)
        from .dense_softcap_output_storage import bind_softcap_output_storage
        typed_softcap_output=bind_softcap_output_storage(edges.output_edges,engine,four_norm_profile,
            batch_size=plan.batch_size,sequence_buckets=buckets)
        if typed_softcap_output is not None:
            softcap_audit['dense_typed_softcap_output_storage']=typed_softcap_output.provenance()
            softcap_audit['dense_typed_softcap_output_storage_identity']=typed_softcap_output.checkpoint_identity()
        from .dense_two_axis_softcap_attention import DenseTwoAxisSoftcapRows,CANDIDATE_POLICY
        actual_softcap=[layer.logical_head_attention.attention for layer in engine.chain.layers]
        if any(isinstance(owner,DenseTwoAxisSoftcapRows) for owner in actual_softcap):
            if not actual_softcap or not all(isinstance(owner,DenseTwoAxisSoftcapRows) for owner in actual_softcap):
                raise ValueError('two-axis softcap policy cannot silently retain a legacy attention layer')
            expected=compact_softcap_memory['attention_workspaces'][initial_sequence] if compact_softcap_memory is not None else ()
            actual=[owner.provenance() for owner in actual_softcap]
            if len(actual)!=len(expected) or any(row['owned_workspace']!=ledger
                    for row,ledger in zip(actual,expected,strict=True)):
                raise ValueError('constructed softcap attention differs from admitted physical workspace')
            softcap_audit['dense_softcap_attention_memory']=dict(
                configured_memory_policy=CANDIDATE_POLICY,
                actual_attention_owners=[dict(layer_index=index,**row) for index,row in enumerate(actual)],
                metadata_snapshot='construction; runtime counts require actual dispatch evidence',
                attention_tile=[32,32],no_full_mask_or_probability_checkpoint=True,
                numerical_profile='actual_original_tt_literal_bf16_softcap_adjoint',
                existing_conservative_resource_reservation_NOT_relaxed=True,
                selected_owned_memory=compact_softcap_memory,
                complete_physical_peak='UNKNOWN',model_or_lifecycle_accepted=False)
            instantiated_backward_owner='owned_softcap_head_rows_two_axis'
    if raw_affine_profile is not None:
        from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        if not isinstance(edges.output_edges,DenseNativeNormDeviceEdges):
            raise ValueError('raw affine norm profile requires its actual final norm edge')
        edges.output_edges.bind_raw_affine_norm_profile(raw_affine_profile)
    if module_qk and device.type == 'xla':
        from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        final_edges = edges.output_edges
        # The functional tied-head wrapper delegates to the unchanged norm edge.
        final_edges = getattr(final_edges, 'base', final_edges)
        if not isinstance(final_edges, DenseNativeNormDeviceEdges):
            raise ValueError('compiled module profile requires its actual typed final norm edge')
        if module_joint is not None:
            final_edges.bind_compiled_replay(module_joint)
        else:
            final_edges.bind_recorded_module_profile(tuple(
                bucket.observation.position for sequence in buckets
                for _, _, bucket in external_masks[sequence].values()))
    if numerical.contract in ('architecture_safe_compiled_tt_affine_pre_norm_replay',
            'architecture_safe_compiled_tt_parallel_affine_replay'):
        from .dense_compiled_affine_causal_edges import bind_compiled_affine_output
        from tt_finetune.integration.stable_layer_norm import StableLayerNorm
        if type(model.get_submodule(canonical.final_norm.path)) not in (torch.nn.LayerNorm, StableLayerNorm):
            raise ValueError('compiled affine final edge requires actual standard/stable affine semantics')
        edges.output_edges = bind_compiled_affine_output(edges.output_edges, engine.compiled_replay_owner)
    if numerical.contract is not None:
        from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        if not isinstance(edges.output_edges, DenseNativeNormDeviceEdges):
            raise ValueError('compiled branch replay requires its typed literal final causal edge')
        edges.output_edges.bind_compiled_replay(engine.compiled_replay_owner)
    from .public_bf16_nll_storage import POLICY, configure_public_bf16_nll_storage
    parallel_loss = (compiled_parallel_memory or {}).get('selected_parallel_public_loss')
    loss_policy = None
    if centered_replay_selection is not None:
        loss_policy = centered_replay_selection.public_loss_policy or ''
    if parallel_loss is not None:
        if loss_policy is not None:
            raise RuntimeError('parallel loss reservation conflicts with a different replay owner')
        loss_policy = parallel_loss['policy']
    loss_edges = getattr(edges,'output_edges',edges)
    if public_bf16_loss_pressure is not None:
        from .causal_lm import CausalLMDeviceEdges
        from .public_bf16_nll_memory import selected_public_bf16_nll_workspace
        from .public_logits_loss_memory import PublicLogitsLossWorkspace

        pressure = public_bf16_loss_pressure
        if (loss_policy is not None or type(loss_edges) is not CausalLMDeviceEdges
                or engine.compiled_replay_owner is not None or loss_edges.lm_head_weight.dtype != torch.bfloat16
                or plan.batch_size != pressure["batch_size"] or buckets != (pressure["sequence_length"],)
                or loss_edges.vocabulary_size != pressure["vocabulary_size"]):
            raise NotImplementedError('measured stock BF16 loss pressure has no compatible split-loss owner')
        sequence, = buckets
        stock = PublicLogitsLossWorkspace(plan.batch_size, sequence, loss_edges.vocabulary_size)
        private = selected_public_bf16_nll_workspace(batch_size=plan.batch_size, sequence_length=sequence,
            vocabulary_size=loss_edges.vocabulary_size, hidden_width=loss_edges.hidden_features, policy=POLICY)
        if stock.private_loss_plane_reserve_bytes - private.private_bytes < pressure["deficit_all_banks_bytes"]:
            raise NotImplementedError('split BF16 loss cannot cover the observed workspace deficit')
        loss_policy = POLICY
        softcap_audit['dense_stock_bf16_loss_workspace_reconsideration'] = dict(
            observed_stock_pressure=pressure, selected_private_workspace=private.provenance())
    public_nll_binding=configure_public_bf16_nll_storage(loss_edges,engine,
        batch_size=plan.batch_size,sequence_buckets=buckets,policy=loss_policy)
    if parallel_loss is not None:
        from .public_bf16_nll_batched_memory import BatchedReplayLossWorkspace
        sequence, = buckets
        if (public_nll_binding is None or public_nll_binding.policy != loss_policy
                or public_nll_binding.replay_identity.get('kind') != 'parallel_affine_head_replay'
                or BatchedReplayLossWorkspace(public_nll_binding.geometries[sequence],
                    canonical.architecture.hidden_size).provenance() != parallel_loss):
            raise RuntimeError('parallel loss reservation differs from the installed original loss owner')
        public_nll_binding.validate_idle()
    from .public_bf16_nll_memory import require_bound_public_bf16_nll_memory
    require_bound_public_bf16_nll_memory(softcap_audit.get('dense_raw_gqa_owned_memory'),public_nll_binding)
    from .public_bf16_nll_centered_memory import require_bound_centered_replay_loss_memory
    require_bound_centered_replay_loss_memory(softcap_audit.get('dense_centered_owned_memory'),public_nll_binding)
    if public_nll_binding is not None:
        softcap_audit['dense_public_bf16_nll_storage']=public_nll_binding.provenance()
        softcap_audit['dense_public_bf16_nll_storage_identity']=public_nll_binding.checkpoint_identity()
    native_norm_audit=[dict(layer_index=index,slot=slot,**owner.provenance())
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        for slot,owner in getattr(layer,'native_norms',{}).items()]
    branch_norm_audit=[dict(layer_index=index, output_tree=layer.contract.output_tree,
        attention_residual_tree=layer.contract.attention_residual_tree,
        attention_output_norm=layer.contract.attention_output_norm, mlp_output_norm=layer.contract.mlp_output_norm,
        flat_qk=layer.flat_qk_norm_observation.provenance(), swiglu=layer.swiglu_observation.provenance(),
        numerical_accepted=False, lifecycle_accepted=False)
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if hasattr(layer,'flat_qk_norm_observation')]
    four_norm_audit=[dict(layer_index=index, block=layer.contract.provenance(),
        activation=layer.gated_activation_observation.provenance(),
        **(dict(attention=layer.logical_head_attention.provenance())
           if getattr(layer,'attention_mask_contract',None) is not None else {}),
        owner='actual_four_boundary_rms_observed_gated_layer_v1',
        numerical_accepted=False, lifecycle_accepted=False)
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if getattr(layer,'gated_activation_observation',None) is not None]
    if canonical.final_norm is not None and canonical.final_norm.native_caller is not None:
        from .dense_rms_norm_caller import DenseRMSNormCaller
        from .dense_centered_norm_caller import DenseCenteredNormCaller
        native_norm_audit.append(dict(slot='final',caller_sha256=canonical.final_norm.native_caller.sha256,
            caller=canonical.final_norm.native_caller.provenance(),
            contract=('explicit_raw_compiled_BF16_affine_FP32_var_mean_adjoint_v1'
                if raw_affine_profile is not None else
                (centered_norm_contract or 'actual_centered_fp32_graph_manual_input_adjoint_v1')
                if isinstance(canonical.final_norm.native_caller,DenseCenteredNormCaller) else
                'actual_rms_graph_manual_input_adjoint_v1'
                if isinstance(canonical.final_norm.native_caller, DenseRMSNormCaller) else
                'actual_fp32_nonaffine_norm_owned_identity_decomposed_adjoint_v1'
                if canonical.final_norm.weight is None else
                'actual_bf16_frozen_affine_norm_owned_identity_decomposed_adjoint_v1'),
            physical_sequence_buckets=list(buckets),native_owner_implemented=True,
            numerical_accepted=False,lifecycle_accepted=False))
        if raw_affine_profile is not None:
            native_norm_audit[-1].update(raw_affine_profile.final_norm_provenance())
    fp32_position_audit=[dict(layer_index=index,**layer.fp32_split_position_contract.provenance())
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if getattr(layer,'fp32_split_position_contract',None) is not None]
    scaled_audit=[dict(layer_index=index,block=layer.contract.provenance(),
        position=layer.promoted_split_position_contract.provenance(),
        rotary_producer_sha256=layer.rotary_producer_sha256,
        actual_per_layer_bucket_tables=True,numerical_accepted=False,lifecycle_accepted=False)
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if getattr(layer,'promoted_split_position_contract',None) is not None]
    centered_audit=[dict(layer_index=index,output_tree=layer.contract.output_tree,
        attention_norm=layer.contract.attention_norm,mlp_norm=layer.contract.mlp_norm,
        bucket=layer.centered_causal_bucket.provenance(),
        owner='actual_centered_parallel_promoted_interleaved_or_nope_v1',
        numerical_accepted=False,lifecycle_accepted=False)
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if getattr(layer,'centered_causal_bucket',None) is not None]
    module_audit=[dict(layer_index=index,**layer.module_provenance())
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if getattr(layer,'module_causal_bucket',None) is not None]
    activation_audit=[dict(layer_index=index, **layer.mlp_activation_contract.provenance())
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if getattr(layer,'mlp_activation_contract',None) is not None]
    dropout_audit={}
    if dropout_controller is not None:
        from .dense_dropout import RNG_CONTRACT
        sites=list(host_edges.plans[initial_sequence].dropout_sites)
        for owner in engine.chain.layers:
            sites.extend(owner.contract.dropout_sites)
            if owner.attention_execution_contract.probability_dropout is not None:
                sites.append(owner.attention_execution_contract.probability_dropout)
            for contract in owner.output_dropout_contracts:
                sites.extend(contract.sites)
        if len({site.identity for site in sites})!=len(sites):
            raise ValueError('native dropout consumers require unique semantic site identities')
        if functional is not None:
            declared=functional_controller.frame().plan.sites
            if [(site.identity,site.dtype,site.probability) for site in sites]!=[
                    (site.identity,site.torch_dtype,site.probability) for site in declared]:
                raise ValueError('functional forward runtime owner order differs from its actual probe')
        dropout_audit['dense_native_dropout']=dict(rng_contract=RNG_CONTRACT,seed=dropout_seed,
            sites=[site.provenance() for site in sites],allowed_sequence_buckets=list(buckets),
            physical_sequence_buckets=sorted(set(data_report['bucketing']['planned_physical_sequence_buckets'])),
            microstep_contract='optimizer-step-b1-no-accumulation-v1',
            host_work='bounded stochastic inputs only; no evolving tensor arithmetic',
            qualification=('partial_native_attention_component_qualification_pending' if partial_audit else
                           'native_common_mask_component_qualified_public_pending'))
        if functional is not None:
            dropout_audit['dense_native_dropout']=functional_controller.provenance()
        if postnorm_batch:
            from .native_splitmix_inputs import BATCHED_CLOCK
            dropout_audit['dense_native_dropout'].update(microstep_contract=BATCHED_CLOCK,
                physical_batch_size=plan.batch_size)
        if compiled_dropout_schedule is not None:
            if tuple(sites) != dropout_controller.sites:
                raise ValueError('compiled dropout runtime owner order differs from its actual probe')
            dropout_audit['dense_native_dropout']=dict(**dropout_controller.provenance(),seed=dropout_seed,
                allowed_sequence_buckets=list(buckets),
                physical_sequence_buckets=sorted(set(data_report['bucketing']['planned_physical_sequence_buckets'])),
                microstep_contract='explicit-audit-marker-schedule-optimizer-step-b1-no-accumulation-v1',
                qualification='native_stochastic_component_exact_public_model_accuracy_pending')
            from .dense_compiled_dropout import uses_compiled_postnorm_profile
            if uses_compiled_postnorm_profile(dropout_controller) or uses_compiled_prenorm_profile(dropout_controller):
                dropout_audit['dense_native_dropout']['compiled_attention_profile'] = [
                    dict(layer_index=i, **layer.logical_head_attention.provenance())
                    for i,layer in enumerate(engine.chain.layers)]
                from .dense_compiled_fp32_base_projection import DenseCompiledFP32BaseProjection
                owners=[dict(layer_index=i,**owner.provenance()) for i,layer in enumerate(engine.chain.layers)
                    for owner in layer.projections.values() if isinstance(owner,DenseCompiledFP32BaseProjection)]
                if len(owners)!=len(dropout_controller.linear_bases):
                    raise ValueError('compiled FP32-base provenance lost actual instantiated projection owners')
                dropout_audit['dense_native_dropout']['compiled_linear_base_profile']=owners
                dropout_audit['dense_native_dropout']['compiled_linear_base_memory']=compiled_linear_memory
    if any(p.lora_dropout_source_module is not None for p in canonical.projections):
        from .dense_lora_input_dropout import LoRAInputDropoutRuntime
        if dropout_controller is not None:
            raise ValueError('Mixed stochastic owners need one jointly observed source ordinal roster')
        engine.lora_input_dropout_runtime=LoRAInputDropoutRuntime(engine,model,seed=dropout_seed,sequence_buckets=buckets)
        dropout_audit['dense_lora_input_dropout']={
            **engine.lora_input_dropout_runtime.controller.provenance(),
            'coefficient_lifetime':'retained-through-actual-projection-adjoint',
            'counter_boundary':'one-retired-actual-microbatch-not-one-optimizer-update',
            'qualification':'EXPERIMENTAL_WIRING_ONLY_COMPONENT_AND_MODEL_QUALIFICATION_PENDING'}
    qualification = ResidentQualification(semantic_fingerprint=canonical.architecture.semantic_fingerprint,
        rank=plan.rank, batch_size=plan.batch_size, sequence_length=plan.sequence_length,
        target_signature=tuple(sorted((target.role, target.instances) for target in plan.lora_targets)),
        contract='dense_native_public_qualification_pending',
        source_bundle='tt_finetune.runtime.dense_training_engine', descriptor_bundle=str(descriptor),
        physical_sequence_length=initial_sequence)
    from .dense_two_axis_canonical_eager_attention import CanonicalTwoAxisEagerAttention
    canonical_two_axis_owners=[(index,layer.eager_attention)
        for index,layer in enumerate(getattr(getattr(engine,'chain',None),'layers',()))
        if isinstance(getattr(getattr(layer,'eager_attention',None),'owner',None),CanonicalTwoAxisEagerAttention)]
    return ResidentCausalLMExecutor(plan=plan, qualification=qualification, packed=packed,
        edges=edges, engine=engine, model=model,
        packing_audit=dict(**dropout_audit,**softcap_audit,all_exact=True, exact_tensors=len(equal), total_tensors=len(equal),
            **(dict(dense_frozen_weight_storage_policy=dict(frozen_storage_policy.document,
                original_frozen_source_parameters_retained=True,
                actual_frontend_and_reduced_program_format_qualification=False,
                no_BF16_equivalence_or_peak_memory_claim=True))
                if frozen_storage_policy is not None and frozen_storage_policy.reduced else {}),
            **(dict(logical_physical_sequence=sequence_geometry.to_dict()) if sequence_geometry.padding else {}),
            **(dict(dense_canonical_two_axis_attention=[dict(layer_index=index,**attention.provenance())
                for index,attention in canonical_two_axis_owners])
                if canonical_two_axis_owners else {}),
            **(dict(dense_batch_geometry=dict(batch_size=plan.batch_size,
                physical_sequence=initial_sequence,projection_rows=plan.batch_size*initial_sequence,
                attention_layout='B,H,S,D; examples never joined along causal sequence',
                gradient_reduction='one B*S projection reduction; not B1 microstep accumulation',
                optimizer_parameter_authorities=1,numerical_or_lifecycle_accepted=False)) if plan.batch_size != 1 else {}),
            **(dict(dense_cached_key_scalar_identity=cached_key_identity) if cached_key_identity is not None else {}),
            **(dict(dense_cached_affine_norm_runtime=cached_affine_audit) if cached_affine_audit is not None else {}),
            **(dict(dense_gradient_norm_contract=gradient_norm_audit) if gradient_norm_audit is not None else {}),
            **(dict(dense_numerical_contract=numerical.provenance()) if numerical.contract is not None else {}),
            **(dict(dense_raw_affine_norm_profile=raw_affine_profile.provenance()) if raw_affine_profile is not None else {}),
            **(dict(dense_four_norm_compiled_profile=four_norm_profile.provenance()) if four_norm_profile is not None else {}),
            **(dict(dense_unscaled_rms_batch=unscaled_rms_batch_selection.provenance())
                if unscaled_rms_batch_selection is not None else{}),
            **(dict(dense_scaled_rms_compiled_profile=engine.scaled_rms_profile.provenance())
                if scaled_rms_selection is not None else {}),
            **(dict(dense_scaled_rms_numerical_identity=scaled_rms_selection.checkpoint_identity())
                if scaled_rms_selection is not None else {}),
            **(dict(dense_affine_gated_profile=affine_gated_selection.provenance(),
                dense_affine_gated_numerical_identity=affine_gated_selection.checkpoint_identity(rotary.profile_identity))
                if affine_gated_selection is not None else {}),
            **(dict(dense_shared_affine_profile=shared_affine_selection.provenance(),
                dense_shared_affine_numerical_identity=shared_affine_selection.checkpoint_identity())
                if shared_affine_selection is not None else {}),
            **(dict(dense_centered_norm_numerical_identity=centered_norm_checkpoint_identity(canonical,
                contract=centered_norm_contract,sequence_buckets=buckets)) if centered_norm_contract is not None else {}),
            **(dict(dense_centered_compiled_profile=centered_profile.provenance(),
                dense_centered_compiled_identity=centered_replay_selection.checkpoint_identity())
                if centered_profile is not None else {}),
            **(dict(dense_input_add_contract=dict(
                numerical_contract=edges.numerical_contract,
                operand_dtype='bfloat16',addition='direct_compiled_TT_BF16',
                FP32_widen_before_add=False,numerical_accepted=False)) if input_numerical else {}),
            **(dict(dense_native_norm_callers=native_norm_audit) if native_norm_audit else {}),
            **(dict(dense_branch_norm_contracts=branch_norm_audit) if branch_norm_audit else {}),
            **(dict(dense_pre_post_norm_contracts=four_norm_audit) if four_norm_audit else {}),
            **(dict(dense_fp32_split_position=fp32_position_audit) if fp32_position_audit else {}),
            **(dict(dense_scaled_pre_norm=scaled_audit) if scaled_audit else {}),
            **(dict(dense_centered_parallel=centered_audit) if centered_audit else {}),
            **(dict(dense_module_qk_rms=module_audit) if module_audit else {}),
            **(dict(dense_module_joint_contract=module_joint.provenance()) if module_joint is not None else {}),
            **(dict(dense_mapped_activation=activation_audit) if activation_audit else {}),
            **(dict(dense_partial_qkv=partial_audit) if partial_audit else {}),
            **(dict(dense_input_probe_metadata=input_probe_metadata) if input_probe_metadata else {}),
            **(dict(dense_trainable_module_edges=module_host.provenance())if module_host is not None else {}),
            **(dict(dense_global_causal_edges=dict(
                owner='actual_paired_global_projection_edges_v1',final_norm='actually_absent',
                parameter_authority='single_bound_packed_optimizer',
                gradient_merge='complete_decoder_and_global_ab_before_clip',
                per_physical_bucket={sequence:host_edges.plans[sequence].provenance() for sequence in buckets},
                qualification='experimental_public_pending')) if global_edges is not None and module_host is None else {}),
            **(dict(dense_fused_gate_up=[owner.fused_mlp_contract.provenance()
                for owner in engine.chain.layers]) if canonical.architecture.mlp_kind=='swiglu'
                and canonical.architecture.gate_up_layout=='fused' else {}),
            **(dict(dense_frozen_baddbmm=[owner.frozen_baddbmm_contract.provenance() for owner in engine.chain.layers])
               if frozen_inputs else {}),
            **(dict(dense_compiled_activation_expressions=compiled_activation_audit)
               if compiled_activation_audit else {}),
            **(dict(dense_frozen_lm_head=host_edges.output_edges.contract.provenance())
               if canonical.lm_head_bias is not None and module_host is None else {}),
            contract='logical_peft_to_dense_pages_byte_exact', dense_adapter_abi=packed.abi_version,
            **(dict(dense_typed_optimizer_lanes=packed.terminal_layout().document())if plural_state else
                dict(dense_state_regions=[vars(region) for region in packed.regions],
                    dense_gradient_layout_sha256=packed.gradient_plan.sha256)),
            dense_projection_scales=[(projection.path, projection.lora_scale) for projection in canonical.projections],
            dense_attention_geometry=dict(
                logical_head_dimension=canonical.architecture.head_dimension,
                physical_head_dimension=(canonical.architecture.head_dimension+31)//32*32,
                query_heads=canonical.architecture.attention_heads,kv_heads=canonical.architecture.kv_heads,
                backward_owner=(instantiated_backward_owner or ('owned_flattened_mqa_bounded' if partial_audit else
                    'owned_frozen_baddbmm_bounded' if frozen_inputs else
                    'owned_softcap_head_rows_bounded' if 'dense_softcap_output' in softcap_audit else
                    'owned_bounded_eager' if any(contract.algorithm=='eager' for contract in attention_contracts)
                    else 'existing_implicit_scale_native' if all(
                    contract.uses_existing_implicit_owner(canonical.architecture.head_dimension)
                    for contract in attention_contracts) else 'owned_explicit_logical_scale_streamed')),
                scale=attention_contracts[0].score_scale,
                per_layer_execution=[contract.provenance() for contract in
                    per_bucket_contracts.get(initial_sequence,attention_contracts)],
                **(dict(per_physical_bucket_execution={sequence:[contract.provenance() for contract in contracts]
                    for sequence,contracts in per_bucket_contracts.items()}) if per_bucket_contracts else {}),
                qualification='experimental',
                **streamed_statistics_audit),
            global_norm_parameter_order=list(packed.norm_parameter_order),
            global_norm_scalar_order=list(packed.global_norm_scalar_order())),
        source_bundle_sha256=runtime_source_hash, descriptor_bundle_sha256=_bundle_sha256(descriptor),
        runtime_source_hash=runtime_source_hash)
