"""Public executor construction for an observed FP32 stochastic native profile.

Actual tokenized buckets own resource admission, RNG shapes and program geometry.
Existing BF16 numerical families do not use this factory. No checkpoint names,
reference artifact paths, CPU training or retry/fallback executor.
"""
from types import SimpleNamespace
import torch

from .dense_packed_state import pack_dense_adapters
from .dense_promoted_engine import PromotedTrainingEngine
from .dense_promoted_profile import observe_promoted_stochastic_profile
from .dense_resource_budget import observe_resource_budgeted_profile
from .descriptor_cache import resolve_descriptor_bundle
from .execution_planner import ResidentQualification
from .execution_runtime import ResidentCausalLMExecutor, _bundle_sha256


def _state_packing_audit(packed):
    """Publish the SAME canonical state ABI consumed by Native/checkpointing.

    A plural authority has no homogeneous arena/layout. The real terminal
    document binds every actual source dtype, region, layout and source ID.
    """
    if packed.abi_version=='plural_typed_matrix_parameters_v1':
        return dict(dense_typed_optimizer_lanes=packed.terminal_layout().document())
    return dict(dense_state_regions=[vars(region)for region in packed.regions],
        dense_gradient_layout_sha256=packed.gradient_plan.sha256)


def _gradient_norm_packing_audit(engine, source_clip_order):
    """Actual constructed owner and observed Source order, not execution proof."""
    from .dense_executor import configured_dense_gradient_norm_provenance
    result={}
    owner=configured_dense_gradient_norm_provenance(engine)
    if owner is not None:result['dense_gradient_norm_contract']=owner
    if source_clip_order is not None:result['dense_source_clip_scalar_order']=source_clip_order
    return result


def build_promoted_executor(model, canonical, *, plan, decoder_path, device, buckets,
                            initial_sequence, cache_root, runtime_source_hash, dropout_seed,
                            profile_factory=None, chain_type=None, engine_type=None):
    from .dense_executor import validate_dense_plan, dense_input_semantics_provenance
    functional=getattr(model,'_tt_dense_promoted_functional',False) is True
    if not functional:
        validate_dense_plan(canonical, plan)
    sequence_geometry = plan.sequence_geometry
    if (torch.device(device).type != 'xla' or decoder_path != canonical.mapping.decoder_path
            or type(dropout_seed) is not int):
        raise ValueError('promoted executor needs its actual XLA stack and public stochastic seed')
    if profile_factory is None:
        from .dense_promoted_partial_profile import (
            is_promoted_partial_stochastic_candidate, observe_promoted_partial_stochastic_profile)
        if is_promoted_partial_stochastic_candidate(model, canonical):
            from .dense_promoted_partial_chain import PromotedPartialLayerChain
            profile_factory = observe_promoted_partial_stochastic_profile
            chain_type = PromotedPartialLayerChain
            from .dense_ordinal_mqa_attention import selected_policy, COMPACT
            if selected_policy() == COMPACT:
                from .dense_ordinal_partial_engine import OrdinalPartialLayerChain, OrdinalPartialTrainingEngine
                chain_type, engine_type = OrdinalPartialLayerChain, OrdinalPartialTrainingEngine
        else:
            profile_factory = observe_promoted_stochastic_profile
    module_trainables=getattr(canonical,'trainable_roster',None)is not None
    profile_model=canonical.geometry_discovery_model if module_trainables else model
    profile = observe_resource_budgeted_profile(profile_factory, profile_model, canonical, sequence_buckets=buckets,
        **(dict(batch_size=plan.batch_size) if plan.batch_size != 1 else {}))
    if functional:
        validate_dense_plan(canonical,plan,promoted_ordinal=profile,promoted_sequence=initial_sequence)
    from .dense_ordinal_mqa_attention import COMPACT
    if getattr(profile, 'attention_memory_policy', None) == COMPACT:
        from .dense_promoted_profile import OrdinalAffineStochasticProfile
        if type(profile) is OrdinalAffineStochasticProfile:
            from .dense_ordinal_affine_engine import OrdinalAffineLayerChain,OrdinalAffineTrainingEngine
            selected_chain,selected_engine=OrdinalAffineLayerChain,OrdinalAffineTrainingEngine
        else:
            from .dense_ordinal_partial_engine import OrdinalPartialLayerChain, OrdinalPartialTrainingEngine
            selected_chain,selected_engine=OrdinalPartialLayerChain,OrdinalPartialTrainingEngine
        if chain_type not in (None, selected_chain) or engine_type not in (None, selected_engine):
            raise ValueError('compact ordinal resource accounting cannot select a legacy/different engine')
        chain_type, engine_type = selected_chain,selected_engine
    if plan.batch_size != 1:
        from .dense_mixed_parallel_chain import MixedParallelLayerChain
        from .dense_mixed_parallel_engine import MixedParallelTrainingEngine
        from .dense_mixed_parallel_profile import MixedParallelProfile
        from .dense_phased_sequential_engine import PhasedSequentialTrainingEngine
        from .dense_phased_sequential_plan import PhasedSequentialExecutionPlan
        from .dense_two_axis_phased_attention import COMPACT as PHASED_COMPACT

        policy = getattr(profile, 'attention_memory_policy', None)
        phased = (type(profile) is PhasedSequentialExecutionPlan and policy == PHASED_COMPACT
                  and engine_type is PhasedSequentialTrainingEngine)
        mixed = (type(profile) is MixedParallelProfile and engine_type is MixedParallelTrainingEngine
                 and chain_type is MixedParallelLayerChain)
        if (not (policy == COMPACT or phased or mixed)
                or getattr(profile, 'batch_size', None) != plan.batch_size):
            raise ValueError('promoted batching requires its exact observed attention and batch owner')
    module_host=None
    source_clip_order=None
    if module_trainables:
        from .dense_trainable_bridge import pack_dense_module_state
        from .dense_module_causal_edges import dense_module_causal_host_edges
        from .dense_source_clip_order import observe_source_clip_order
        clip_kwargs={}
        if len({value.dtype for value in canonical.logical_state().values()})>1:
            source_clip_order=observe_source_clip_order(canonical.logical_state())
            clip_kwargs=dict(source_norm_parameter_order=source_clip_order['source_norm_parameter_order'],
                source_identity=runtime_source_hash)
        packed=pack_dense_module_state(canonical,sequence_length=initial_sequence,batch_size=plan.batch_size,**clip_kwargs)
        module_host=dense_module_causal_host_edges(canonical,model,sequence_buckets=buckets,
            initial_sequence=initial_sequence,batch_size=plan.batch_size,
            source_dropout_sites_by_sequence={sequence:tuple(row for row in profile.sites_by_sequence[sequence]
                if row['role']=='input')for sequence in buckets})
    else:
        packed = pack_dense_adapters(canonical, sequence_length=initial_sequence,
            **(dict(batch_size=plan.batch_size) if plan.batch_size != 1 else {}),
            **(dict(promoted_profile=profile) if getattr(profile,'promoted_probability_plans',None) is not None else {}))
    from .streamed_memory import verify_dense_gradient_window
    verify_dense_gradient_window(model, packed)
    update_workspace=None
    if getattr(profile,'attention_memory_policy',None)==COMPACT:
        from .packed_update_memory import dense_packed_update_workspace
        update_workspace=dense_packed_update_workspace(packed)
        if profile.memory['packed_update_workspace']!=update_workspace.provenance():
            raise ValueError('ordinal admission update geometry differs from actual packed authority')
    parameters = dict(model.named_parameters())
    logical = packed.logical_state()
    if set(logical) != set(canonical.parameter_order) or not all(torch.equal(
            value.contiguous().view(torch.uint8), parameters[name].detach().contiguous().view(torch.uint8))
            for name, value in logical.items()):
        raise RuntimeError('promoted packing changed actual logical adapter words')
    plural=packed.abi_version=='plural_typed_matrix_parameters_v1'
    geometry=None if plural else SimpleNamespace(admitted=True, optimizer_state_rows=packed.trainable_pages.shape[0],
        optimizer_gradient_prefix_pages=packed.gradient_plan.scratch_pages,
        optimizer_gradient_pages=packed.gradient_plan.gradient_pages)
    if plural:
        from .dense_mixed_packed_state import mixed_update_policy_bundle
        descriptor=mixed_update_policy_bundle(cache_root,packed)
    elif packed.trainable_pages.dtype==torch.float32 or module_trainables:
        from .dense_typed_state import typed_update_policy_bundle
        descriptor=typed_update_policy_bundle(cache_root,packed)
    else:descriptor = resolve_descriptor_bundle(cache_root, geometry, generate=True)
    engine_class = PromotedTrainingEngine if engine_type is None else engine_type
    if engine_type is not None and (not isinstance(engine_class,type) or not issubclass(engine_class,PromotedTrainingEngine)):
        raise ValueError('promoted executor needs an explicit native training engine owner')
    engine = engine_class(packed, profile, descriptor_bundle=descriptor, device=device,
        initial_sequence=initial_sequence, max_seq_length=sequence_geometry.physical_sequence_length, dropout_seed=dropout_seed,
        **(dict(chain_type=chain_type) if chain_type is not None else {}),
        **(dict(module_host=module_host)if module_host is not None else{}))
    if sequence_geometry.padding:
        engine.logical_sequence_ceiling = sequence_geometry.logical_sequence_length
        engine.sequence_padding_multiple = sequence_geometry.pad_to_multiple_of
    qualification = ResidentQualification(semantic_fingerprint=canonical.architecture.semantic_fingerprint,
        rank=plan.rank, batch_size=plan.batch_size, sequence_length=plan.sequence_length,
        target_signature=tuple(sorted((target.role, target.instances) for target in plan.lora_targets)),
        contract='dense_native_public_qualification_pending',
        source_bundle=('tt_finetune.runtime.dense_promoted_engine' if engine_type is None else engine_class.__module__), descriptor_bundle=str(descriptor),
        physical_sequence_length=initial_sequence)
    d = canonical.architecture
    audit = dict(all_exact=True, exact_tensors=len(logical), total_tensors=len(logical),
        **(dict(logical_physical_sequence=sequence_geometry.to_dict()) if sequence_geometry.padding else {}),
        contract='logical_peft_to_dense_pages_byte_exact', dense_adapter_abi=packed.abi_version,
        **_state_packing_audit(packed),
        dense_projection_scales=[(p.path, p.lora_scale) for p in canonical.projections],
        global_norm_parameter_order=list(packed.norm_parameter_order),
        global_norm_scalar_order=list(packed.global_norm_scalar_order()),
        dense_numerical_contract=profile.provenance(),
        dense_native_dropout=engine.dropout_controller.provenance(),
        dense_input_semantics=dense_input_semantics_provenance(SimpleNamespace(plans=profile.input_plans)),
        dense_attention_geometry=dict(logical_head_dimension=d.head_dimension,
            physical_head_dimension=d.head_dimension, query_heads=d.attention_heads, kv_heads=d.kv_heads,
            backward_owner=profile.provenance().get('attention_backward_owner', 'owned_fp32_lifted_stochastic_eager'),
            per_layer_execution=[row['attention'] for row in profile.layer_observations],
            qualification='experimental_public_accuracy_pending'),
        **_gradient_norm_packing_audit(engine,source_clip_order))
    memory=(engine.typed_attention_memory_provenance()
        if hasattr(engine,'typed_attention_memory_provenance') else None)
    if module_host is not None:audit['dense_trainable_module_edges']=module_host.provenance()
    if update_workspace is not None:
        audit['dense_packed_update_workspace']=update_workspace.bind_owner(engine.update_engine)
    if memory is not None:
        audit['dense_attention_geometry']['two_axis_typed_attention']=memory
        dimensions={row['physical_dimension'] for bucket in memory['buckets'].values() for row in bucket['layers']}
        audit['dense_attention_geometry']['physical_head_dimension']=next(iter(dimensions)) if len(dimensions)==1 else None
    return ResidentCausalLMExecutor(plan=plan, qualification=qualification, packed=packed, edges=engine.edges,
        engine=engine, model=model, packing_audit=audit, source_bundle_sha256=runtime_source_hash,
        descriptor_bundle_sha256=_bundle_sha256(descriptor), runtime_source_hash=runtime_source_hash)
