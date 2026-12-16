"""Explicit observed variable-role public candidate; NOT native acceptance.

Actual architecture/consumer semantics select the candidate, not checkpoint
names. Existing streamed Qwen admission takes precedence at the loader seam.
Runtime failures must remain failures, never a retry through generic autograd.
"""
from ..runtime.physical_memory_policy import (allocator_driven_training)
from dataclasses import replace

from tt_finetune.architecture import describe_model, grouped_lora_target_geometry
from tt_finetune.runtime.dense_executor import dense_rotary_provider, preflight_dense_layers, validate_dense_plan
from tt_finetune.runtime.dense_input_edges import observe_dense_input_edges
from tt_finetune.runtime.dense_state import collect_dense_state
from tt_finetune.runtime.execution_planner import LoRATargetGeometry, PrimitiveSelection, plan_execution
from tt_finetune.runtime.execution_runtime import PublicResidentAdmission, public_resident_admission
from .architecture_runtime import ArchitectureInstallReport


DENSE_STREAMED_IMPLEMENTATION = 'dense_streamed_native_experimental'


@allocator_driven_training
def plan_public_native_candidate(model,config,*,declines=None):
    """Preserve RMS streamed precedence; prefer the actual-role LayerNorm owner.

    The former packed owner has qualified projection-geometry guards that are
    deliberately not relaxed. A represented LayerNorm candidate instead uses
    the new actual-role executor. No model identity or coverage list is read.
    """
    from tt_finetune.api_config import public_base_dtype, public_memory_mode
    public_base_dtype(config.dtype)
    public_memory_mode(getattr(config, 'memory_mode', 'auto'))
    if getattr(config, 'weight_dtype_overrides', None) is not None:
        raise ValueError('This version preserves BF16 frozen weights; weight_dtype_overrides is not available')
    from tt_finetune.runtime.dense_trainable_bridge import requires_dense_module_state
    physical = getattr(config, "_tt_native_dense_layerwise", None)
    if physical and physical.get("explicit_mask"):
        from ..runtime.dense_frame_layerwise import plan_frame_layers
        return plan_frame_layers(model, config, physical)
    if requires_dense_module_state(model):
        return plan_dense_public_candidate(model,config,declines=declines)
    from tt_finetune.runtime.dense_compiled_dropout_selection import requested_compiled_dropout_schedule
    from tt_finetune.runtime.dense_phased_sequential_observation import requested_phased_sequential_schedule
    if (requested_compiled_dropout_schedule() is not None or requested_phased_sequential_schedule() is not None
            or getattr(config,'_tt_native_lora_input_dropout_candidate',False)is True):
        result=plan_dense_public_candidate(model,config,declines=declines)
        if result is None:
            raise ValueError('explicit compiled dropout replay is not admitted by actual dense semantics')
        return result
    from .streamed_public import plan_streamed_public_candidate
    streamed=plan_streamed_public_candidate(model,config,declines=declines)
    if streamed is not None and streamed[0].plan.architecture.norm_kind != 'layer_norm':
        return streamed
    dense=plan_dense_public_candidate(model,config,declines=declines)
    return dense if dense is not None else streamed


def plan_dense_public_candidate(model, config,*,frozen_storage_policy=None,declines=None):
    def decline(reason):
        if declines is not None:
            declines.append(("dense", reason))
        return None

    if hasattr(model,'_tt_dense_native_dropout_owned'):
        delattr(model,'_tt_dense_native_dropout_owned')
    if hasattr(model,'_tt_dense_promoted_stochastic_owned'):
        delattr(model,'_tt_dense_promoted_stochastic_owned')
    if hasattr(model,'_tt_dense_mixed_parallel_owned'):
        delattr(model,'_tt_dense_mixed_parallel_owned')
    if hasattr(model,'_tt_dense_phased_sequential_owned'):
        delattr(model,'_tt_dense_phased_sequential_owned')
    if hasattr(model,'_tt_dense_functional_forward'):
        delattr(model,'_tt_dense_functional_forward')
    if hasattr(model,'_tt_dense_promoted_functional'):
        delattr(model,'_tt_dense_promoted_functional')
    from tt_finetune.runtime.physical_geometry import SequenceGeometry
    sequence_geometry = SequenceGeometry.from_training_config(config)
    adapter_kind=getattr(config,'adapter_type','lora')
    if (getattr(config, 'lora_backend', 'auto') != 'native_experimental'
            or adapter_kind not in('lora','ia3','token_rows')
            or (adapter_kind=='lora'and(isinstance(config.lora_r, bool) or int(config.lora_r) <= 0))
            or isinstance(config.batch_size, bool) or int(config.batch_size) <= 0):
        return decline("training backend, adapter kind, rank or batch is outside dense admission")
    from tt_finetune.runtime.dense_trainable_bridge import requires_dense_module_state,collect_dense_module_state
    if frozen_storage_policy is not None:
        raise ValueError('This version preserves the BF16 frozen-weight storage contract')
    lora_input_dropout_candidate=getattr(config,'_tt_native_lora_input_dropout_candidate',False)is True
    if lora_input_dropout_candidate:
        from tt_finetune.runtime.dense_lora_input_dropout import install_source_lora_dropout
        install_source_lora_dropout(model,batch_size=int(config.batch_size),
            sequence_length=sequence_geometry.physical_sequence_length)
    module_trainables=requires_dense_module_state(model)or frozen_storage_policy is not None
    if module_trainables and getattr(config,'_tt_native_trainable_module_candidate',False)is not True:
        return decline("public trainable-module numerical/physical qualification is required")
    initial_module_state=(collect_dense_module_state(model,allow_projection_expressions=
        (getattr(config,'_tt_native_projection_expression_candidate',False)is True or frozen_storage_policy is not None),
        allow_lora_input_dropout=lora_input_dropout_candidate)if module_trainables else None)
    descriptor,mapping=(initial_module_state.architecture,initial_module_state.mapping)if module_trainables else describe_model(model,dtype='bfloat16')
    distinct_branch = descriptor.norm_kind == 'rms_norm' and descriptor.block_norm_placement == 'branch_post_norm'
    distinct_four = descriptor.norm_kind == 'rms_norm' and descriptor.block_norm_placement == 'pre_post_norm'
    distinct_scaled = descriptor.norm_kind == 'rms_norm' and descriptor.block_norm_placement == 'sequential_pre_norm'
    if (descriptor.moe is not None or not (descriptor.norm_kind == 'layer_norm' or distinct_branch or distinct_four or distinct_scaled)
            or descriptor.mlp_kind not in (('ordinary','swiglu','gated') if distinct_four else ('ordinary','swiglu'))
            or not descriptor.causal or not descriptor.decoder_only):
        return decline(f"loaded stack is outside dense admission: {descriptor.block_norm_placement}, "
                       f"{descriptor.norm_kind}, {descriptor.mlp_kind}, causal={descriptor.causal}, "
                       f"decoder_only={descriptor.decoder_only}, moe={descriptor.moe is not None}")
    # Observe active adapters and actual small consumers, before any TT
    # allocation. Inactive config defaults are not substituted for execution.
    from tt_finetune.runtime.dense_compiled_dropout_selection import (
        requested_compiled_dropout_schedule,observe_compiled_dropout_controller)
    compiled_dropout_schedule=requested_compiled_dropout_schedule()
    from tt_finetune.runtime.dense_phased_sequential_observation import requested_phased_sequential_schedule
    phased_schedule=requested_phased_sequential_schedule()
    if compiled_dropout_schedule is not None and descriptor.block_norm_placement not in ('post_norm', 'sequential_pre_norm'):
        raise ValueError('explicit compiled dropout replay requires an actual represented norm-placement execution path')
    promoted_candidate=False
    try:
        collect=collect_dense_module_state if module_trainables else collect_dense_state
        canonical = collect(model,allow_projection_expressions=
            (getattr(config,'_tt_native_projection_expression_candidate',False)is True or frozen_storage_policy is not None),
            allow_lora_input_dropout=lora_input_dropout_candidate)
        # HOST/meta preflight observes the original logical source callable.
        # It cannot execute BFP. The existing executor binds the real storage
        # module policy only when constructing its actual XLA Source owners.
        discovery_model=canonical.geometry_discovery_model if module_trainables else model
        # The original compiler supplied typed stochastic clocks before this
        # selector ran. Both frontends now carry that context in the engine;
        # its existing actual-consumer observers decide applicability.
        if compiled_dropout_schedule is None and phased_schedule is None:
            from native_engine.source_rng import select_for_model
            select_for_model(discovery_model, config, canonical, module_trainables=module_trainables)
            compiled_dropout_schedule=requested_compiled_dropout_schedule()
            phased_schedule=requested_phased_sequential_schedule()
        from native_engine.source_rng import selected_true_batch
        from tt_finetune.runtime.dense_batch_geometry import (compiled_dense_batch_candidate,
            compiled_frozen_batch_candidate, compiled_stochastic_prenorm_batch_candidate,
            compiled_mixed_parallel_batch_candidate, projected_postnorm_batch_candidate)
        compiled_prenorm_batch = compiled_dropout_schedule is not None and selected_true_batch()
        projected_postnorm_batch=projected_postnorm_batch_candidate(canonical,int(config.batch_size))
        if projected_postnorm_batch:
            import os
            if (os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY')!='original_tt'
                    or compiled_dropout_schedule is not None or phased_schedule is not None
                    or module_trainables or (config.gradient_accumulation_steps!=1 and getattr(config,"_tt_native_accumulation_candidate",False) is not True)):
                return decline("projected post-norm true batch requires the original TT owner, "
                               "a verified window and no compiled dropout, phased or module-trainable owner")
        if (compiled_stochastic_prenorm_batch_candidate(canonical, int(config.batch_size))
                and not compiled_prenorm_batch):
            return decline("stochastic pre-norm true batch lacks its observed compiled dropout schedule")
        if compiled_mixed_parallel_batch_candidate(canonical, int(config.batch_size)):
            from tt_finetune.runtime.dense_mixed_parallel_profile import is_mixed_parallel_candidate
            import os

            if (os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY', 'auto') != 'original_tt'
                    or module_trainables or not is_mixed_parallel_candidate(model, canonical)):
                return decline("mixed parallel true batch lacks its original TT observed mixed profile")
        from tt_finetune.runtime.dense_module_qk_rms_layer import is_module_qk_rms_state,bind_module_qk_rms_state
        module_qk=is_module_qk_rms_state(canonical)
        module_observations=None
        functional_output=None
        if module_qk:
            from tt_finetune.runtime.dense_module_qk_observation import observe_module_qk_causal_buckets
            module_observations=observe_module_qk_causal_buckets(discovery_model,canonical,tokens=32,
                batch_size=int(config.batch_size))
            canonical=bind_module_qk_rms_state(discovery_model,canonical,observations=module_observations,
                batch_size=int(config.batch_size))
            if canonical.mapping.functional_tied_head_source_sha256 is not None:
                from tt_finetune.runtime.dense_functional_tied_output import observe_functional_tied_output
                functional_output=observe_functional_tied_output(model,canonical,tokens=32,
                    batch_size=int(config.batch_size))
        from tt_finetune.runtime.dense_centered_parallel_layer import is_centered_parallel_state
        if is_centered_parallel_state(canonical):
            from tt_finetune.runtime.dense_scalar_causal_edges import observe_dense_scalar_output
            observe_dense_scalar_output(model,canonical)
        if distinct_scaled and not module_qk:
            from tt_finetune.runtime.dense_sequential_rms_state import bind_sequential_rms_state,DenseScaledBlockContract
            canonical,residual_contracts=bind_sequential_rms_state(discovery_model,canonical)
            if (int(config.batch_size)!=1 and
                    not all(isinstance(contract,DenseScaledBlockContract)for contract in residual_contracts)):
                from tt_finetune.runtime.dense_unscaled_rms_batch import configured_unscaled_rms_batch_policy,CANDIDATE_POLICY
                from tt_finetune.runtime.dense_unscaled_rms_block import DenseUnscaledRMSBlockContract
                from tt_finetune.runtime.dense_batch_geometry import compiled_unscaled_rms_batch_candidate
                if(configured_unscaled_rms_batch_policy()!=CANDIDATE_POLICY
                        or not all(type(contract)is DenseUnscaledRMSBlockContract for contract in residual_contracts)
                        or not compiled_unscaled_rms_batch_candidate(canonical,int(config.batch_size))):
                    raise NotImplementedError('Unscaled RMS batches require their distinct actual source-caller/bounded owner; scaled batch evidence does not apply')
            from tt_finetune.runtime.dense_scalar_causal_edges import observe_dense_head_output
            if not module_trainables:observe_dense_head_output(model,canonical)
        # Sequential RMS callers are attached by the actual observation above.
        # The same typed batch predicate must consume that complete canonical
        # state; the loader's initial descriptor/weight collection has no caller.
        from tt_finetune.runtime.dense_executor import observes_frozen_baddbmm_stack
        from tt_finetune.runtime.dense_batch_geometry import (
            compiled_parallel_affine_batch_candidate,compiled_shared_affine_batch_candidate)
        if int(config.batch_size)!=1 and compiled_shared_affine_batch_candidate(canonical,int(config.batch_size)):
            import os
            from tt_finetune.runtime.training_dropout import instantiated_has_training_dropout
            if (os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto')!='original_tt'
                    or instantiated_has_training_dropout(model)):
                return decline("the shared-affine true-batch profile requires original TT without training dropout")
        if int(config.batch_size)!=1 and compiled_parallel_affine_batch_candidate(canonical,int(config.batch_size)):
            import os
            from tt_finetune.runtime.dense_two_axis_compiled_fp32_attention import POLICY_ENV,CANDIDATE_POLICY
            from tt_finetune.runtime.training_dropout import instantiated_has_training_dropout
            if (os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto')!='original_tt'
                    or os.environ.get(POLICY_ENV,'legacy')!=CANDIDATE_POLICY
                    or instantiated_has_training_dropout(model)):
                return decline("the selected compact attention profile requires original TT, its compact policy "
                               "and no instantiated training dropout")
        from tt_finetune.runtime.dense_batch_geometry import (
            compiled_ordinal_mqa_batch_candidate,compiled_ordinal_mha_batch_candidate)
        ordinal_mqa=compiled_ordinal_mqa_batch_candidate(canonical,int(config.batch_size))
        ordinal_mha=compiled_ordinal_mha_batch_candidate(canonical,int(config.batch_size))
        if int(config.batch_size)!=1 and (ordinal_mqa or ordinal_mha):
            import os
            from tt_finetune.runtime.dense_ordinal_mqa_attention import selected_policy,COMPACT
            from tt_finetune.runtime.dense_promoted_partial_profile import is_promoted_partial_stochastic_candidate
            from tt_finetune.runtime.dense_promoted_profile import is_promoted_stochastic_candidate
            if (os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto')!='original_tt'
                    or selected_policy()!=COMPACT or not (
                        is_promoted_partial_stochastic_candidate(model,canonical) if ordinal_mqa else
                        is_promoted_stochastic_candidate(model,canonical))):
                return decline("ordinal attention dropout lacks its original TT compact stochastic owner")
        frozen_structural=(int(config.batch_size)!=1 and compiled_frozen_batch_candidate(canonical,int(config.batch_size)))
        frozen_batch=frozen_structural and observes_frozen_baddbmm_stack(model,canonical)
        functional_forward=None
        promoted_functional=None
        if not projected_postnorm_batch and not compiled_dense_batch_candidate(canonical, int(config.batch_size),
                allow_phased_candidate=phased_schedule is not None,
                **(dict(allow_frozen_candidate=frozen_batch) if frozen_structural else {})):
            from tt_finetune.runtime.dense_compiled_dropout_selection import (
                functional_forward_geometry, observe_functional_forward_dropout_controller,
                promoted_functional_ordinal_topology)
            from tt_finetune.runtime.training_dropout import instantiated_has_training_dropout

            observe_functional=(getattr(config,'_tt_direct_observe_functional_forward',False)
                and not module_trainables and adapter_kind=='lora' and compiled_dropout_schedule is None
                and phased_schedule is None and instantiated_has_training_dropout(model))
            if observe_functional and functional_forward_geometry(canonical,int(config.batch_size)):
                from native_engine.source_rng import clock_contracts

                # Only the initial PJRT seed is shared with the single-phase
                # contract. The actual whole-forward observer binds its own
                # marker stride and verifies every lowered consumer.
                root=clock_contracts()['single_phase']['schedule']['root_seed']
                functional_forward=observe_functional_forward_dropout_controller(model,canonical,
                    seed=config.seed,root_seed=root,batch_size=int(config.batch_size),
                    sequence_length=sequence_geometry.physical_sequence_length)
            elif observe_functional and promoted_functional_ordinal_topology(descriptor,int(config.batch_size)):
                from tt_finetune.runtime.dense_promoted_functional_profile import (
                    observe_promoted_functional_ordinal_profile)
                from tt_finetune.runtime.public_training_memory_policy import public_training_memory_semantic_probe

                with public_training_memory_semantic_probe():
                    promoted_functional=observe_promoted_functional_ordinal_profile(model,canonical,
                        sequence_buckets=(32,),batch_size=int(config.batch_size))
            else:
                return decline(f"no compiled dense true-batch owner for B{config.batch_size}: "
                               f"{descriptor.block_norm_placement}, {descriptor.norm_kind}, "
                               f"Q{descriptor.attention_heads}/KV{descriptor.kv_heads}, "
                               f"{descriptor.qkv_projection_layout}, {descriptor.mlp_kind}")
        global_observation=None
        if canonical.global_projections:
            from tt_finetune.runtime.dense_global_edge_observation import observe_dense_global_edges
            from tt_finetune.runtime.dense_global_causal_edges import validate_global_observation
            global_observation=observe_dense_global_edges(model,canonical,sequence_length=32,
                dropout_namespace='decoder.input',
                **(dict(batch_size=int(config.batch_size)) if projected_postnorm_batch else {}))
            validate_global_observation(canonical,global_observation,
                **(dict(batch_size=int(config.batch_size)) if projected_postnorm_batch else {}))
            if projected_postnorm_batch and global_observation.dropout_sites:
                return decline("projected post-norm input dropout has no bound global projection owner")
        elif not descriptor.final_norm:
            return decline("no observed final normalization or alternative owned global edges")
        # Frozen projection expressions are still executed, but they have no
        # LoRA factors. Only count actual A/B owners in the matrix baseline.
        from tt_finetune.runtime.dense_state import frozen_projection_only
        selected = tuple(projection.path for projection in canonical.projections
            if (not module_trainables or projection.logical_rank is not None)
            and (adapter_kind != 'lora' or not frozen_projection_only(projection)))
        if adapter_kind in('ia3','token_rows'):
            if adapter_kind=='token_rows':
                from tt_finetune.runtime.native_token_rows import dense_module_typed_geometry,validate_token_row_roster
                validate_token_row_roster(model,canonical)
                typed,targets=dense_module_typed_geometry(canonical)
            else:
                from tt_finetune.runtime.dense_state import dense_typed_geometry
                typed,targets=dense_typed_geometry(canonical)
            plan=plan_execution(descriptor,rank=None,batch_size=int(config.batch_size),
                sequence_length=int(config.max_length),adapter_kind=('modules'if adapter_kind=='token_rows'else'ia3'),
                typed_trainables=typed,projection_targets=targets,
                sequence_padding_multiple=sequence_geometry.pad_to_multiple_of)
        else:
            targets = grouped_lora_target_geometry(mapping, selected_paths=selected)
            plan = plan_execution(descriptor, rank=int(config.lora_r), batch_size=int(config.batch_size),
                sequence_length=int(config.max_length), lora_targets=tuple(LoRATargetGeometry(*target) for target in targets),
                sequence_padding_multiple=sequence_geometry.pad_to_multiple_of)
        from tt_finetune.runtime.dense_state import bind_dense_trainable_plan
        plan=bind_dense_trainable_plan(canonical,plan)
        plan.require_admitted()
        validate_dense_plan(canonical, plan,global_observation=global_observation,
            **(dict(functional_forward=functional_forward[0]) if functional_forward is not None else {}),
            **(dict(promoted_ordinal=promoted_functional,promoted_sequence=32) if promoted_functional is not None else {}),
            **(dict(module_observations=module_observations,functional_output=functional_output) if module_qk else {}))
        if promoted_functional is not None:
            from tt_finetune.runtime.dense_promoted_functional_profile import CONTRACT
            from .dense_promoted_public import plan_promoted_public_candidate

            result=plan_promoted_public_candidate(model,config,canonical,plan,selected,
                observed_profile=promoted_functional,contract=CONTRACT,
                attention_implementation='dense_fp32_functional_probability_native_experimental',
                attention_reason='observed fused QKV, FP32 functional probability and ordinal output dropout')
            model._tt_dense_promoted_functional=True
            return result
        if phased_schedule is not None:
            promoted_candidate=True
            from tt_finetune.runtime.dense_phased_sequential_observation import observe_phased_sequential_profile, CONTRACT
            from .dense_promoted_public import plan_promoted_public_candidate
            result=plan_promoted_public_candidate(model,config,canonical,plan,selected,
                profile_factory=observe_phased_sequential_profile,contract=CONTRACT,
                attention_implementation='dense_typed_phased_sequential_native_experimental',
                attention_reason='actual query prescale/additive maximum with typed first BF16/later FP32 scores and device-owned phased probability dropout; public qualification pending')
            model._tt_dense_phased_sequential_owned=True
            return result
        from tt_finetune.runtime.dense_promoted_profile import is_promoted_stochastic_candidate
        from tt_finetune.runtime.dense_promoted_partial_profile import is_promoted_partial_stochastic_candidate
        from tt_finetune.runtime.dense_mixed_parallel_profile import is_mixed_parallel_candidate
        # Preserve the independently declared default BF16/splitmix contract.
        # The existing public numerical-family request explicitly selects the
        # original-TT lifted-FP32 contract; actual primitives still gate it.
        import os
        partial_promoted = is_promoted_partial_stochastic_candidate(model, canonical)
        mixed_parallel = is_mixed_parallel_candidate(model, canonical)
        if (os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto') == 'original_tt'
                and (is_promoted_stochastic_candidate(model,canonical) or partial_promoted or mixed_parallel)):
            promoted_candidate=True
            from .dense_promoted_public import plan_promoted_public_candidate
            if mixed_parallel:
                from tt_finetune.runtime.dense_mixed_parallel_profile import observe_mixed_parallel_profile, CONTRACT
                # Original TT selects eager for instantiated training dropout.
                # Select that explicit numerical contract, not a model family.
                if getattr(config,'attn_implementation',None) not in (None,'eager'):
                    raise ValueError('mixed original-TT numerical contract requires eager attention')
                model.set_attn_implementation('eager')
                result=plan_promoted_public_candidate(model,config,canonical,plan,selected,
                    profile_factory=observe_mixed_parallel_profile,contract=CONTRACT,
                    attention_implementation='dense_mixed_parallel_typed_native_experimental')
                model._tt_dense_mixed_parallel_owned=True
                return result
            if partial_promoted:
                from tt_finetune.runtime.dense_promoted_partial_profile import (
                    observe_promoted_partial_stochastic_profile, CONTRACT)
                return plan_promoted_public_candidate(model, config, canonical, plan, selected,
                    profile_factory=observe_promoted_partial_stochastic_profile, contract=CONTRACT,
                    attention_implementation='dense_fp32_stochastic_flat_mqa_native_experimental')
            return plan_promoted_public_candidate(model,config,canonical,plan,selected)
        from tt_finetune.runtime.training_dropout import instantiated_has_training_dropout
        dropout_controller=None
        if functional_forward is not None:
            dropout_controller, masks=functional_forward
            attention_contracts=tuple(masks[i][0] for i in range(len(canonical.layers)))
        elif instantiated_has_training_dropout(model):
            from tt_finetune.runtime.dense_dropout import DenseDropoutController
            dropout_controller=DenseDropoutController(seed=getattr(config,'seed',0))
        if functional_forward is None:
            attention_contracts=preflight_dense_layers(discovery_model, canonical, rotary_provider=dense_rotary_provider(discovery_model, canonical),
                dropout_controller=dropout_controller,
                **(dict(external_mask_observations=module_observations) if module_qk else {}),
                **(dict(batch_size=int(config.batch_size)) if frozen_batch or module_qk or projected_postnorm_batch else {}))
        if distinct_four:
            from tt_finetune.runtime.dense_softcap_attention import DenseSoftcapAttentionContract
            from tt_finetune.runtime.dense_softcap_causal_edges import observe_dense_softcap_output
            # Four norm boundaries alone are not a public output authority.
            # This distinct owner requires every actual softcap consumer and
            # the real outer BF16 logit prefix/input adjoint, not config flags.
            if not attention_contracts or not all(isinstance(contract, DenseSoftcapAttentionContract)
                                                  for contract in attention_contracts):
                return decline("four-norm stack lacks typed softcap attention consumers on all layers")
            observe_dense_softcap_output(model, canonical)
        if global_observation is None and not module_trainables:
            observe_dense_input_edges(model, canonical, sequence_length=32,
                                      dropout_namespace=None if dropout_controller is None else 'decoder.input')
        if canonical.lm_head_bias is not None and not module_trainables:
            from tt_finetune.runtime.dense_biased_causal_edges import observe_dense_biased_output
            observe_dense_biased_output(model,canonical,
                dropout_namespace=None if dropout_controller is None else 'decoder.input')
        if module_trainables:
            from tt_finetune.runtime.dense_module_causal_edges import dense_module_causal_host_edges
            dense_module_causal_host_edges(canonical,model,sequence_buckets=(32,),initial_sequence=32,
                batch_size=int(config.batch_size))
        if compiled_dropout_schedule is not None:
            input_observation=(global_observation if global_observation is not None else
                observe_dense_input_edges(model,canonical,sequence_length=32,dropout_namespace='decoder.input'))
            sequence = int(config.max_length)
            if compiled_prenorm_batch or sequence_geometry.pad_to_multiple_of != 1:
                sequence = sequence_geometry.physical_sequence_length
            compiled_controller=observe_compiled_dropout_controller(model,canonical,seed=getattr(config,'seed',0),
                schedule=compiled_dropout_schedule,sequence_buckets=(sequence,),
                batch_size=int(config.batch_size),input_sites=input_observation.dropout_sites,
                observed_true_batch=compiled_prenorm_batch)
            from tt_finetune.runtime.dense_compiled_linear_base import admit_compiled_linear_memory
            from tt_finetune.runtime.dense_compiled_prenorm_profile import uses_compiled_prenorm_profile
            admit_compiled_linear_memory(compiled_controller.linear_bases,
                base_estimated_device_bytes=plan.estimated_device_bytes,
                **(dict(additional_profile_resident_bytes=compiled_controller.additional_resident_bytes())
                   if uses_compiled_prenorm_profile(compiled_controller) else {}))
    except (ValueError, KeyError, NotImplementedError) as error:
        if promoted_candidate or compiled_dropout_schedule is not None or phased_schedule is not None or lora_input_dropout_candidate or frozen_storage_policy is not None:
            raise  # Selected typed-profile failures are never a retry through another executor.
        return decline(f"loaded numerical observation rejected: {type(error).__name__}: {error}")
    selection = PrimitiveSelection('transformer_stack', DENSE_STREAMED_IMPLEMENTATION,
        'public_qualification_pending', None,
        'explicit variable-role native candidate; actual observed dense semantics, public qualification pending')
    uses_partial=any(projection.role in ('kv','qk') for projection in canonical.projections)
    eager_selection=PrimitiveSelection('attention',
        'dense_softcap_head_rows_native_experimental' if distinct_four else
            'dense_flattened_mqa_native_experimental' if uses_partial else 'dense_bounded_eager_native_experimental',
        'component_qualification_pending' if uses_partial or distinct_four else 'component_qualified_public_pending',None,
        'actual observed eager score/probability boundaries and complete causal/local tables; explicit bounded native owner')
    uses_eager=any(contract.algorithm=='eager' for contract in attention_contracts)
    plan = replace(plan, selected_stack_backend='resident_exact', safe_fallback=False,
        selections=tuple(selection if item.primitive == 'transformer_stack' else
            eager_selection if item.primitive=='attention' and uses_eager else item for item in plan.selections),
        admission_reason=selection.reason)
    requested_layers = getattr(config, 'lora_layers_to_transform', None)
    observed_layer_targets = False
    if adapter_kind == 'ia3' and requested_layers is not None:
        observed_layers = {layer.index for layer in canonical.layers
                           if any(projection.ia3_scale is not None for projection in layer.projections)}
        observed_layer_targets = observed_layers == set(requested_layers)
    admission = public_resident_admission(config, plan,observed_module_trainables=module_trainables,
        observed_layer_targets=observed_layer_targets,
        observed_frozen_storage=frozen_storage_policy,
        observed_lora_input_dropout=(
        lora_input_dropout_candidate and any(p.lora_dropout_source_module is not None for p in canonical.projections)))
    if not admission.admitted:
        return decline(admission.reason)
    if lora_input_dropout_candidate and any(p.lora_dropout_source_module is not None for p in canonical.projections):
        model._tt_native_lora_input_dropout_candidate=True
        model._tt_dense_native_dropout_owned=True
    if any(p.dora_magnitude is not None or p.ia3_scale is not None for p in canonical.projections):
        model._tt_dense_projection_expressions=True
    if module_trainables:model._tt_dense_module_trainables_owned=True
    if functional_forward is not None:
        model._tt_dense_functional_forward=functional_forward
    report = ArchitectureInstallReport(descriptor, mapping, plan, selected, (), None, None, 'resident_exact', None)
    if dropout_controller is not None:
        # Only after complete input/block/attention/output consumer observation
        # AND ordinary public admission. Generic FP32-mask installation must
        # not replace these actual BF16 owners at the loader seam.
        model._tt_dense_native_dropout_owned=True
    return report, PublicResidentAdmission(True, 'resident_exact', selection.reason)
