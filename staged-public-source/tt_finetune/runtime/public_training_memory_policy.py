"""Capture qualified storage selection throughout one public native worker.

Storage changes no numerical owner, operation, RNG stream, physical destination
geometry or memory allowance. Recompute only when the actual typed ordinal
owner's unchanged estimate requires it. Estimates are never hardware-fit proof.
Original-framework and unscoped component diagnostics retain their defaults.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import json
import os

ADAMW = 'TT_FINETUNE_ADAMW_TEMPLATE_STORAGE'
MODULE = 'TT_FINETUNE_MODULE_CACHE_STORAGE'
ACTIVATION = 'TT_FINETUNE_PROMOTED_ACTIVATION_STORAGE'
ORDINAL = 'TT_FINETUNE_ORDINAL_CHECKPOINT_STORAGE'
PUBLIC_DEFAULTS = {
    ADAMW: 'compact_metadata_v2', MODULE: 'completed_layer_cache_v1',
    ACTIVATION: 'legacy', ORDINAL: 'expanded_v1',
}
_VALID = {
    ADAMW: ('', 'legacy', 'compact_metadata_v2'),
    MODULE: ('persistent_v1', 'completed_layer_cache_v1'),
    ACTIVATION: ('', 'legacy', 'recompute_from_source_v1'),
    ORDINAL: ('expanded_v1', 'forward_inputs_v1'),
}
_ACTIVE = ContextVar('tt_finetune_public_training_storage', default=None)
_CANDIDATE = ContextVar('tt_finetune_public_training_storage_candidate', default=None)
_CENTERED_LOSS_CANDIDATE = ContextVar('tt_finetune_centered_loss_storage_candidate',default=None)
_SEMANTIC_PROBE = ContextVar('tt_finetune_public_training_storage_semantic_probe', default=False)


def _unchanged_environment(state):
    if (state['loss_environment']!=os.environ.get('TT_FINETUNE_PUBLIC_BF16_NLL_STORAGE')
            or {name: os.environ.get(name) for name in PUBLIC_DEFAULTS} != state['environment']):
        raise RuntimeError('training storage overrides changed during public native admission/execution')


def selected_training_storage(name, default):
    """Unscoped calls preserve the literal old environment/default semantics."""
    state = _ACTIVE.get()
    if state is None:
        return os.environ.get(name, default)
    _unchanged_environment(state)
    candidate = _CANDIDATE.get()
    return (state['policies'] if candidate is None else candidate)[name]


def public_training_memory_report():
    state = _ACTIVE.get()
    if state is None:
        return None
    _unchanged_environment(state)
    report=dict(
        contract='public_native_training_storage_selection_v1',
        scope='whole_worker_admission_execution_and_lazy_physical_buckets',
        configured_storage_policies=state['policies'], explicit_overrides=state['environment'],
        ordinal_admission=state['ordinal'], shared_affine_admission=state['shared_affine'],
        centered_admission=state['centered'], selected_centered_loss_policy=state['centered_loss_policy'],
        configuration_is_NOT_actual_owner_or_capacity_or_numerical_acceptance=True,
        physical_destinations_precision_RNG_and_numerical_owners_unchanged=True,
        outside_public_native_environment_defaults_unchanged=True)
    if state.get('checkpointing_requested',False):
        report['public_gradient_checkpointing_intent']=dict(requested=True,
            ordinal_checkpoint_policy='forward_inputs_v1',
            actual_source_owner_and_resource_admission_still_required=True,
            RNG_arithmetic_and_completed_lifetime_contracts_unchanged=True)
    if 'streamed_source_loss_policy' in state:
        report['streamed_source_loss_policy'] = state['streamed_source_loss_policy']
    return deepcopy(report)


def bind_streamed_source_loss(policy):
    """Bind the typed Source choice inside the existing training memory scope."""
    from .public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY, HANDOFF_POLICY

    state = _ACTIVE.get()
    if state is None or policy not in (HANDOFF_POLICY, BATCHED_WORD_HANDOFF_POLICY):
        raise ValueError('Streamed Source loss requires its scoped, qualified BF16 owner')
    _unchanged_environment(state)
    if state['loss_environment'] not in (None, '', policy):
        raise ValueError('Scoped Source loss conflicts with an explicit storage override')
    if state.setdefault('streamed_source_loss_policy', policy) != policy:
        raise RuntimeError('Streamed Source loss policy changed during preparation')


def selected_streamed_loss_policy(default):
    state = _ACTIVE.get()
    if state is None:
        return default
    _unchanged_environment(state)
    return state.get('streamed_source_loss_policy', default)


def bind_variable_layerwise_adamw_storage(parameter_rows):
    """Apply the existing private allocation bound across changing layouts."""
    state = _ACTIVE.get()
    if state is None:
        raise RuntimeError('Variable Layerwise storage needs its public memory scope')
    _unchanged_environment(state)
    if state['environment'][ADAMW] is not None or state['policies'][ADAMW] != PUBLIC_DEFAULTS[ADAMW]:
        return
    from .adamw_range_storage import BOUNDED, bounded_private_budget, private_bytes

    # The same packed optimizer allocates private buffers after different
    # physical activation layouts. Keep its persistent ABI and arithmetic.
    if private_bytes(parameter_rows) > bounded_private_budget(BOUNDED):
        state['policies'][ADAMW] = BOUNDED


@contextmanager
def public_training_memory_scope(*,checkpointing_requested=None):
    """The public-native attention scope is the only automatic caller."""
    if checkpointing_requested is not None and type(checkpointing_requested)is not bool:
        raise ValueError('Native memory checkpointing request must be boolean')
    existing = _ACTIVE.get()
    if existing is not None:
        _unchanged_environment(existing)
        if (checkpointing_requested is not None and
                checkpointing_requested!=existing.get('checkpointing_requested',False)):
            raise RuntimeError('Native checkpointing intent changed inside an active training memory scope')
        yield public_training_memory_report()
        return
    environment = {name: os.environ.get(name) for name in PUBLIC_DEFAULTS}
    policies = {}
    for name, default in PUBLIC_DEFAULTS.items():
        value = default if environment[name] is None else environment[name]
        if name in (ADAMW, ACTIVATION):
            value = value.strip()
        valid = value in _VALID[name]
        if name == ADAMW and not valid:
            from .adamw_range_storage import bounded_private_budget
            try:
                valid = bounded_private_budget(value) is not None
            except ValueError:
                valid = False
        if not valid:
            raise ValueError('unknown public native training storage policy: ' + name)
        policies[name] = value
    requested=checkpointing_requested is True
    if requested:
        # This is an existing ordinal STORAGE capability, not permission to
        # select an arithmetic owner. The actual observed profile still checks
        # typed ports/leases and the complete physical resource ledger before
        # constructing any program. No environment/global setting is changed.
        if environment[ORDINAL]not in(None,'forward_inputs_v1'):
            raise ValueError('Public gradient_checkpointing conflicts with the explicit ordinal checkpoint storage override')
        policies[ORDINAL]='forward_inputs_v1'
    loss_environment=os.environ.get('TT_FINETUNE_PUBLIC_BF16_NLL_STORAGE')
    token = _ACTIVE.set(dict(environment=environment, policies=policies, ordinal=None, shared_affine=None,
        centered=None,loss_environment=loss_environment,centered_loss_policy=loss_environment or '',
        **(dict(checkpointing_requested=True)if requested else{})))
    try:
        yield public_training_memory_report()
    finally:
        _ACTIVE.reset(token)


def ordinal_storage_geometry(canonical, buckets, batch_size):
    """Actual observed shapes/ranks and tokenized physical buckets, no names."""
    if _ACTIVE.get() is None:
        return None  # Unscoped diagnostics keep the exact existing estimator call.
    return dict(physical_sequence_buckets=list(buckets), batch_size=batch_size,
        semantic_fingerprint=canonical.architecture.semantic_fingerprint,
        layer_projections=[[
            dict(role=p.role, shape=list(p.weight_out_in.shape), logical_rank=p.logical_rank,
                physical_rank=(p.logical_rank+31)//32*32)
            for p in layer.projections] for layer in canonical.layers])


@contextmanager
def public_training_memory_semantic_probe():
    """A tiny semantic observation is not the later tokenized training geometry."""
    token = _SEMANTIC_PROBE.set(True)
    try:
        yield
    finally:
        _SEMANTIC_PROBE.reset(token)


def choose_ordinal_training_storage(*, owner_contract, geometry, budget_bytes,
        evaluate, allow_source_replay=False):
    """Evaluate metadata on an ALREADY observed typed owner, never retry compile.

    `evaluate` calls the unchanged estimator. It must not load/observe a model,
    construct an input bucket, compile, upload tensors or execute a program.
    Explicit overrides constrain choices. A fitting initial schedule is kept.
    """
    state = _ACTIVE.get()
    if state is None or _SEMANTIC_PROBE.get():
        return evaluate()
    _unchanged_environment(state)
    buckets = geometry['physical_sequence_buckets']
    if (type(budget_bytes) is not int or budget_bytes <= 0
            or type(geometry['batch_size']) is not int or geometry['batch_size'] <= 0
            or not buckets or any(type(s) is not int or s <= 0 or s % 32 for s in buckets)
            or len(set(buckets)) != len(buckets)):
        raise ValueError('public storage selection requires actual physical buckets and unchanged budget')
    key = hashlib.sha256(json.dumps(dict(owner=owner_contract, geometry=geometry,
        budget_bytes=budget_bytes), sort_keys=True).encode()).hexdigest()
    prior = state['ordinal']
    if prior is not None:
        if prior['selection_key'] != key:
            raise RuntimeError('public ordinal storage cannot change its admitted owner/geometry/budget')
        result = evaluate()
        if result['estimated_device_bytes'] != prior['selected_estimate_bytes']:
            raise RuntimeError('public ordinal storage estimate changed after admission')
        return result
    candidates = [dict(state['policies'])]
    # Source-only unary replay is cheaper than replaying the entire layer and
    # is represented ONLY by the actual partial-profile activation DAG.
    if allow_source_replay and state['environment'][ACTIVATION] is None:
        candidates.append(dict(candidates[-1], **{ACTIVATION: 'recompute_from_source_v1'}))
    if state['environment'][ORDINAL] is None:
        candidates.append(dict(candidates[-1], **{ORDINAL: 'forward_inputs_v1'}))
    if state['environment'][ADAMW] is None:
        from .adamw_range_storage import BOUNDED
        candidates.append(dict(candidates[-1], **{ADAMW: BOUNDED}))
    observations = []
    for policies in candidates:
        token = _CANDIDATE.set(policies)
        try:
            memory = evaluate()
        finally:
            _CANDIDATE.reset(token)
        estimated = memory['estimated_device_bytes']
        if type(estimated) is not int or estimated <= 0:
            raise ValueError('public training storage requires a positive actual owner estimate')
        observations.append(dict(policies=dict(policies), estimated_device_bytes=estimated))
        if estimated <= budget_bytes:
            break
    # Even an excluded geometry records the real strongest selected estimate;
    # the existing caller retains its unchanged capacity rejection/guard.
    state['policies'] = dict(policies)
    state['ordinal'] = dict(selection_key=key, owner_contract=owner_contract,
        actual_geometry=deepcopy(geometry), unchanged_budget_bytes=budget_bytes,
        evaluated_metadata_candidates=observations, selected_policies=dict(policies),
        selected_estimate_bytes=estimated, estimate_within_unchanged_budget=estimated <= budget_bytes,
        short_fitting_checkpoint_schedule_preserved=len(observations) == 1,
        actual_attention_projection_loss_clip_AdamW_and_RNG_owners_unchanged=True,
        no_compiler_retry_or_model_reobservation_or_tensor_allocation=True,
        actual_physical_capacity_NOT_proven=True)
    return memory


def choose_shared_affine_training_storage(*, owner_contract, geometry, budget_bytes, evaluate):
    """Actual typed metadata only; preserve every fitting legacy schedule."""
    state = _ACTIVE.get()
    if state is None or _SEMANTIC_PROBE.get():
        return evaluate('expanded_v1')
    _unchanged_environment(state)
    buckets = geometry['physical_sequence_buckets']
    if (type(budget_bytes) is not int or budget_bytes <= 0
            or type(geometry['batch_size']) is not int or geometry['batch_size'] <= 0
            or len(buckets) != 1 or type(buckets[0]) is not int or buckets[0] <= 0 or buckets[0] % 32):
        raise ValueError('shared checkpoint storage requires its actual physical bucket and unchanged budget')
    key = hashlib.sha256(json.dumps(dict(owner=owner_contract, geometry=geometry,
        budget_bytes=budget_bytes), sort_keys=True).encode()).hexdigest()
    prior = state['shared_affine']
    if prior is not None:
        if prior['selection_key'] != key:
            raise RuntimeError('public shared checkpoint owner/geometry/budget changed after admission')
        memory = evaluate(prior['selected_checkpoint_storage'])
        if memory['estimated_device_bytes'] != prior['selected_estimate_bytes']:
            raise RuntimeError('public shared checkpoint estimate changed after admission')
        return memory
    candidates = [(schedule,dict(state['policies'])) for schedule in ('expanded_v1','forward_inputs_v1')]
    if state['environment'][ADAMW] is None:
        from .adamw_range_storage import BOUNDED
        candidates.append(('forward_inputs_v1',dict(state['policies'],**{ADAMW:BOUNDED})))
    observations = []
    for schedule,policies in candidates:
        token = _CANDIDATE.set(policies)
        try:
            memory = evaluate(schedule)
        finally:
            _CANDIDATE.reset(token)
        estimated = memory['estimated_device_bytes']
        if type(estimated) is not int or estimated <= 0:
            raise ValueError('shared checkpoint storage requires a positive actual owner estimate')
        observations.append(dict(checkpoint_storage=schedule, estimated_device_bytes=estimated,
            training_storage_policies=dict(policies)))
        if estimated <= budget_bytes:
            break
    state['policies'] = dict(policies)
    state['shared_affine'] = dict(selection_key=key, owner_contract=owner_contract,
        actual_geometry=deepcopy(geometry), unchanged_budget_bytes=budget_bytes,
        evaluated_metadata_candidates=observations, selected_checkpoint_storage=schedule,
        selected_training_storage_policies=dict(policies),
        selected_estimate_bytes=estimated, estimate_within_unchanged_budget=estimated <= budget_bytes,
        short_fitting_checkpoint_schedule_preserved=len(observations) == 1,
        original_forward_output_and_all_numerical_owners_unchanged=True,
        one_local_checkpoint_only_if_forward_inputs_selected=True,
        no_model_reobservation_compile_retry_tensor_upload_or_budget_increase=True,
        actual_physical_capacity_NOT_proven=True)
    return memory


def selected_centered_loss_storage(default):
    state=_ACTIVE.get()
    if state is None:return default
    _unchanged_environment(state)
    candidate=_CENTERED_LOSS_CANDIDATE.get()
    return state['centered_loss_policy'] if candidate is None else candidate['policy']


def choose_centered_training_storage(*,selection,geometry,evaluate):
    """Select existing storage from actual packed geometry, without tensor work.

    The target chooses storage, never public admission. Even the strongest
    schedule's estimate may exceed it; actual allocation still decides fit.
    Explicit policies and numerical/output owner semantics are preserved.
    """
    state=_ACTIVE.get()
    if state is None or _SEMANTIC_PROBE.get():return selection,evaluate(selection)
    from dataclasses import replace
    from .physical_memory_policy import allocator_driven_public_training,planning_capacity_bytes
    if not allocator_driven_public_training():return selection,evaluate(selection)
    _unchanged_environment(state)
    from .public_bf16_nll_storage import BOUNDED_HANDOFF_POLICY,BATCHED_WORD_HANDOFF_POLICY
    from .public_bf16_nll_centered_memory import RESOURCE_CONTRACT
    from .adamw_range_storage import BOUNDED
    buckets=geometry['physical_sequence_buckets']
    if (not buckets or any(type(s) is not int or s<=0 or s%32 for s in buckets)
            or len(set(buckets))!=len(buckets) or geometry['batch_size']!=selection.batch_size
            or tuple(buckets)!=selection.sequence_buckets):
        raise ValueError('centered storage requires its actual packed physical buckets')
    target=planning_capacity_bytes(selection.budget_bytes)
    key=hashlib.sha256(json.dumps(dict(owner=selection.checkpoint_identity(),geometry=geometry,
        planning_target=target),sort_keys=True).encode()).hexdigest()
    prior=state['centered']
    if prior is not None:
        if prior['selection_key']!=key:raise RuntimeError('centered storage changed its actual owner/geometry')
        chosen=replace(selection,public_loss_policy=prior['selected_loss_policy'],
            resource_budget_contract=RESOURCE_CONTRACT if prior['selected_loss_policy'] is not None else None)
        memory=evaluate(chosen)
        if memory['estimated_device_bytes']!=prior['selected_estimate_bytes']:
            raise RuntimeError('centered storage estimate changed after selection')
        return chosen,memory
    candidates=[(selection,dict(state['policies']))]
    if state['environment'][ADAMW] is None:
        candidates.append((selection,dict(state['policies'],**{ADAMW:BOUNDED})))
    # This owner requires an observed BF16 materialization after the head.
    # No other output semantics receive its storage credit or implementation.
    import torch
    phases=selection.output_contract.post_head_phases
    if (state['loss_environment'] is None and selection.public_loss_policy is None
            and selection.attention_memory_policy is not None and phases
            and all(p[-1]==torch.bfloat16 for p in phases) and any(p[0]!='cast' for p in phases)):
        candidates.append((replace(selection,public_loss_policy=BOUNDED_HANDOFF_POLICY,
            resource_budget_contract=RESOURCE_CONTRACT),dict(candidates[-1][1])))
    observations=[]
    for chosen,policies in candidates:
        token=_CANDIDATE.set(policies)
        loss_token=_CENTERED_LOSS_CANDIDATE.set(dict(policy=chosen.public_loss_policy or ''))
        try:memory=evaluate(chosen)
        finally:
            _CENTERED_LOSS_CANDIDATE.reset(loss_token);_CANDIDATE.reset(token)
        estimated=memory['estimated_device_bytes']
        if type(estimated) is not int or estimated<=0:raise ValueError('centered storage needs positive physical estimate')
        observations.append(dict(policies=dict(policies),public_loss_policy=chosen.public_loss_policy,
            estimated_device_bytes=estimated))
        if estimated<=target:break
    if (state['loss_environment'] is None and chosen.public_loss_policy==BOUNDED_HANDOFF_POLICY
            and selection.batch_size>1):
        # A selected bounded batched loss still owns two cached reshape maps.
        # Evaluate its represented raw-rank3 transport using the SAME actual
        # buckets/update policy. Select it only if its complete estimate is
        # smaller, not merely because one scratch term looks cheaper. Fitting
        # ordinary and B1 paths, and every explicit override, stay unchanged.
        raw_choice=replace(chosen,public_loss_policy=BATCHED_WORD_HANDOFF_POLICY)
        token=_CANDIDATE.set(policies)
        loss_token=_CENTERED_LOSS_CANDIDATE.set(dict(policy=BATCHED_WORD_HANDOFF_POLICY))
        try:raw_memory=evaluate(raw_choice)
        finally:
            _CENTERED_LOSS_CANDIDATE.reset(loss_token);_CANDIDATE.reset(token)
        raw_estimated=raw_memory['estimated_device_bytes']
        if type(raw_estimated) is not int or raw_estimated<=0:
            raise ValueError('centered raw batched storage needs positive complete physical estimate')
        observations.append(dict(policies=dict(policies),public_loss_policy=BATCHED_WORD_HANDOFF_POLICY,
            estimated_device_bytes=raw_estimated))
        if raw_estimated<estimated:
            chosen,memory,estimated=raw_choice,raw_memory,raw_estimated
    state['policies']=dict(policies);state['centered_loss_policy']=chosen.public_loss_policy or ''
    state['centered']=dict(selection_key=key,actual_geometry=deepcopy(geometry),planning_target_bytes=target,
        evaluated_metadata_candidates=observations,selected_loss_policy=chosen.public_loss_policy,
        selected_training_storage_policies=dict(policies),selected_estimate_bytes=estimated,
        estimate_within_planning_target=estimated<=target,estimated_memory_is_hard_admission_gate=False,
        no_tensor_upload_compile_retry_model_reobservation_or_numerical_owner_change=True,
        actual_physical_capacity_NOT_proven=True)
    return chosen,memory
