"""Typed source compiler policy; never a user backend or numerical fallback."""


def source_loss_pressure_inputs(identity, request):
    """Bind an observed loss-phase HOST limit to the same compiler inputs."""
    import json
    from pathlib import Path

    from native_engine.source_reuse import _config, _same_batches
    from .native_input_tape import digest

    inputs = {}

    def read(item):
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError("Source loss pressure evidence changed: " + str(path))
        inputs[str(path)] = item["sha256"]
        return path

    evidence = json.loads(read(identity).read_text())
    log = read(evidence["phase_log"])
    closed = read(evidence["guarded_source_supervision"])
    terminal = json.loads(closed.read_text())
    if (log.parent != closed.parent
            or terminal.get("returncode") != -15
            or terminal.get("safety_event") != "RuntimeError: HOST RESOURCE LIMIT: actual headroom below 10 GiB"
            or evidence.get("forward_completed") is not True
            or evidence.get("loss_and_top_gradient_completed") is not False
            or evidence.get("completed_source_updates") != 0
            or not evidence.get("actual_loss_gradient_xla_sync_stack_samples")
            or not 0 < evidence["guard_host_available_bytes"] < 10 * 1024**3):
        raise ValueError("Expected a closed Source loss-phase HOST resource report")
    prior_path = log.parent / "request.json"
    prior = json.loads(prior_path.read_text())
    fields = ("data_plan", "steps", "planned_optimizer_steps", "initial_optimizer_step",
              "resume_identity", "input_requirements", "source_numerical_policy")
    if (prior["source_numerical_policy"].get("actual_geometries") != [evidence["physical_shape"]]
            or evidence["physical_shape"][0] != 1
            or any(prior.get(key) != request.get(key) for key in fields)
            or _config(prior["config"]) != _config(request["config"])
            or not _same_batches(prior["batches"], request["batches"])):
        raise ValueError("Source loss pressure belongs to a different prepared request")
    inputs[str(prior_path)] = digest(prior_path)
    for key in ("config", "batches"):
        path = prior[key]
        read(dict(path=path, sha256=prior["inputs"][path]))
    return inputs


SOURCE_REPLAY_CONTRACT_FIELD = "retained_source_replay_abi"
SOURCE_ALLOCATOR_AVAILABLE = "pre_model_parallel_source_storage_capacity_bytes"


def uses_parallel_source_storage_planning(descriptor, physical_shapes):
    """Identify requests whose Source owner may use the parallel storage planner."""
    shape_set = set(physical_shapes)
    return (descriptor is not None
            and descriptor.get("block_norm_placement") == "parallel_pre_norm"
            and descriptor.get("norm_kind") == "layer_norm"
            and descriptor.get("mlp_kind") == "ordinary"
            and descriptor.get("mlp_activation") == "gelu"
            and descriptor.get("qkv_projection_layout") == "fused_linear"
            and len(shape_set) == 1)


def leased_source_allocator_observation(request, *, lease, descriptor, physical_shapes):
    """Verify the stock allocator snapshot against this Source worker's lease."""
    import os
    from pathlib import Path

    from native_engine.probe import read_allocator_observation
    from native_engine.structural import pin, read

    identity = request.get("source_allocator_preflight")
    capacity = request.get(SOURCE_ALLOCATOR_AVAILABLE)
    if identity is None and capacity is None:
        return None
    if (identity is None or type(capacity) is not int or capacity <= 0
            or not uses_parallel_source_storage_planning(descriptor, physical_shapes)
            or request["inputs"].get(identity["path"]) != identity["sha256"]):
        raise ValueError("Native Source allocator measurement is absent from the sealed request")
    observation = read_allocator_observation(identity)
    receipt = read(identity["path"])
    probe_request = receipt["request"]
    if pin(probe_request["path"]) != probe_request:
        raise ValueError("Native Source allocator request changed")
    probe = read(probe_request["path"])
    profile = probe["profile"]
    if pin(profile["path"]) != profile:
        raise ValueError("Native Source allocator profile changed")
    lane = probe["lane"]
    libraries = {Path(name).name: image for name, image in receipt["runtime_libraries"].items()}
    device = Path(lane["device"]).resolve(strict=True)
    if (receipt["inherited_lease"] != lease
            or lane["device"] != request["device"] or lane["bdf"] != os.environ.get("TT_VISIBLE_DEVICES")
            or any(os.environ.get(name) != lane["metal_root"]
                   for name in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT"))
            or observation["device_identity"] != [lane["bdf"], device.name, lane.get("stable_id")]
            or probe["lease_paths"] != request["lease_paths"]
            or probe["descriptors"] != request["lease_descriptors"]
            or receipt["actual_device_fds"] != [str(device)]
            or any(libraries[name]["sha256"] != request["runtime_libraries"][name]["sha256"]
                   for name in ("pjrt_plugin_tt.so", "libTTMLIRRuntime.so", "libTTMLIRCompiler.so"))
            or capacity != observation["available_bytes"]):
        raise ValueError("Native Source allocator measurement differs from the sealed lease, SDK or capacity")
    return observation


def source_replay_abi(geometries, descriptor):
    """Seal the complete single-row streamed replay ABI before Source reuse."""
    if (not descriptor or descriptor.get("norm_kind") != "rms_norm"
            or descriptor.get("qkv_projection_layout") != "separate"
            or not any(batch == 1 and sequence > 128 for batch, sequence in geometries)):
        return None
    return "EXACT_COMPLETE_STREAMED_RESIDENT_REPLAY_ABI_V1"


def source_numerical_policy(geometries):
    shapes=tuple(tuple(shape)for shape in geometries)
    if not shapes or any(len(shape)!=2 or any(type(v)is not int or v<=0 for v in shape)for shape in shapes):
        raise ValueError('source numerical selection needs actual batch/sequence frames')
    shapes=tuple(sorted(set(shapes)))
    dense_batch=(dict(contract='ORIGINAL_SOURCE_TYPED_UNSCALED_RMS_BATCH_SELECTION_V1',
        requested_policy='typed_original_candidate_v1',actual_semantic_selector_still_required=True,
        no_external_policy_flag_required=True)if any(batch>1 for batch,sequence in shapes)else None)
    return dict(contract='source_compiler_actual_geometry_numerical_selection_v1',
        actual_geometries=[list(shape)for shape in shapes],
        streamed_family='original_tt',
        reason='compiler selects the actual original-TT streamed numerical owner by semantics, geometry, rank and scale',
        static_R8_B1_S128_unity_no_QK_norm_keeps_existing_numerical_contract=True,
        legacy_grouped_backward_admission_unchanged=True,
        nonstreamed_architectures_keep_their_existing_selector=True,
        **(dict(dense_unscaled_rms_batch=dense_batch)if dense_batch is not None else{}))


def expected_streamed_contract(plan,*,requested_backend='auto'):
    from .streamed_compiled_replay import (original_attention_family_for_plan,CONTRACT,HEAD_RMS_CONTRACT,
        SAFE_STREAMED_CONTRACT,HEAD_RMS_SAFE_STREAMED_CONTRACT)
    if plan.architecture.norm_kind!='rms_norm':
        raise ValueError('explicit streamed Source needs its represented RMS normalization contract')
    safe=original_attention_family_for_plan(plan,requested_backend=requested_backend)=='safe_streamed'
    head=plan.architecture.attention_qk_norm is not None
    return (HEAD_RMS_SAFE_STREAMED_CONTRACT if head else SAFE_STREAMED_CONTRACT) if safe else (HEAD_RMS_CONTRACT if head else CONTRACT)


def bounded_loss_reference_backend(plan, requested, *, prefer_original_safe):
    """Use the original safe adjoint for the bounded loss reference plan."""
    if (prefer_original_safe is True and requested == 'auto'
            and plan.sequence_length > 128 and plan.architecture.qkv_projection_layout == 'separate'
            and plan.selection('attention').implementation == 'native_streamed_causal'):
        return 'safe'
    return requested


def original_bounded_loss_candidate(geometries, vocabulary, hidden, *, complete_plan=False,
                                    source_host_pressure=False):
    """Prefer the original bounded BF16 owner if the default loss alone is oversized."""
    geometries = set(map(tuple, geometries))
    if len(geometries) != 1 or any(type(n) is not int or n <= 0 or n % 32
                                   for n in (vocabulary, hidden)):
        return None
    (batch, sequence), = geometries
    if sequence % 32:
        return None
    from .memory_planner import P150A_ALLOCATABLE_DRAM_BYTES
    from .public_bf16_nll_storage import PublicBF16NLLGeometry
    from .public_logits_loss_memory import PublicLogitsLossWorkspace

    default = PublicLogitsLossWorkspace(batch, sequence, vocabulary)
    default_loss_bytes = default.persistent_bytes + default.private_loss_plane_reserve_bytes
    if (default_loss_bytes <= P150A_ALLOCATABLE_DRAM_BYTES
            and not complete_plan):
        return None
    geometry = PublicBF16NLLGeometry(batch, sequence, vocabulary)
    if batch == 1:
        from .public_bf16_nll_replay_memory import PublicReplayLossWorkspace
        from .public_bf16_nll_storage import HANDOFF_POLICY

        bounded = PublicReplayLossWorkspace(geometry, hidden)
        policy = HANDOFF_POLICY
    else:
        from .public_bf16_nll_batched_memory import BatchedReplayLossWorkspace
        from .public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY

        bounded = BatchedReplayLossWorkspace(geometry, hidden)
        policy = BATCHED_WORD_HANDOFF_POLICY
    if bounded.private_bytes >= default_loss_bytes:
        return None
    return dict(policy=policy, batch=batch, sequence=sequence,
                vocabulary=vocabulary, hidden=hidden, default_loss_bytes=default_loss_bytes,
                bounded_loss_bytes=bounded.private_bytes)


def padded_single_batch_loss_geometry(geometries, config, request, *, pad_to_multiple_of=1):
    """Find the original fixed loss geometry from the current prepared request."""
    from .physical_geometry import SequenceGeometry

    if (getattr(config, 'batch_size', None) != 1
            or type(getattr(config, 'max_length', None)) is not int
            or config.max_length <= 0
            or str(config.dtype).removeprefix('torch.') not in ('bf16', 'bfloat16')
            or tuple(request.get('input_requirements', ())) != ('physical_geometry_variants_v1',)
            or request.get('initial_optimizer_step') != 0
            or any(request.get(key) for key in ('resume_identity', 'terminal_evaluation',
                'source_evaluation_events', 'first_gradient_observation', 'selected_adapter_identity'))):
        return None
    geometry = SequenceGeometry(config.max_length, pad_to_multiple_of)
    sequence = geometry.physical_sequence_length
    if sequence <= config.max_length or set(map(tuple, geometries)) != {(1, sequence)}:
        return None
    return dict(logical_sequence=config.max_length, physical_sequence=sequence)


def original_source_loss_candidate(geometries, vocabulary, hidden, config, *,
                                    source_host_pressure=False, padded_loss_geometry=None,
                                    gradient_accumulation_steps=1, scheduled_optimizer=False,
                                    numerical_reference_only=False):
    """Select the existing loss owner for the device plan or observed Source pressure."""
    geometries = tuple(map(tuple, geometries))
    if (numerical_reference_only and not source_host_pressure and padded_loss_geometry is None
            and len(set(geometries)) > 1):
        return original_variable_batched_reference_loss(geometries, vocabulary, hidden, config)
    selected = original_bounded_loss_candidate(geometries, vocabulary, hidden)
    if selected is not None:
        return selected
    selected = original_bounded_loss_candidate(
        geometries, vocabulary, hidden, complete_plan=True,
        source_host_pressure=source_host_pressure,
    )
    prefer_smaller = source_host_pressure or padded_loss_geometry is not None
    if selected is None or (selected['batch'] == 1 and not prefer_smaller):
        return None
    return original_streamed_loss_plan(selected, config, prefer_smaller=prefer_smaller,
                                       padded_loss_geometry=padded_loss_geometry,
                                       gradient_accumulation_steps=gradient_accumulation_steps,
                                       scheduled_optimizer=scheduled_optimizer)


def original_variable_batched_reference_loss(geometries, vocabulary, hidden, config):
    """Use the original bounded loss across compatible real sequence buckets."""
    geometries = sorted(set(map(tuple, geometries)))
    if len(geometries) < 2:
        return None
    batch = config.batch_size
    if batch <= 1 or any(b != batch or s <= 0 or s % 32 for b, s in geometries):
        return None
    # The original streamed selector's plan carries the configured ceiling.
    # Keep its compare-and-bind contract on that exact physical bucket.
    if geometries[-1][1] != config.max_length:
        return None
    largest = original_source_loss_candidate([geometries[-1]], vocabulary, hidden, config)
    if largest is None:
        return None
    for geometry in geometries:
        variant = original_bounded_loss_candidate([geometry], vocabulary, hidden, complete_plan=True)
        if (variant is None or variant['policy'] != largest['policy']
                or original_streamed_loss_plan(
                    variant, config, prefer_smaller=True, require_matching_contract=True) is None):
            return None
    return largest


def original_streamed_loss_plan(selected, config, *, prefer_smaller=False,
                                require_matching_contract=False, padded_loss_geometry=None,
                                gradient_accumulation_steps=1, scheduled_optimizer=False,
                                requested_reference_backend="auto"):
    """Check both complete phase ledgers for the selected original loss owner."""
    import os
    from ..capabilities import query_support
    from .public_bf16_nll_storage import POLICY_ENV
    from .public_training_memory_policy import bind_streamed_source_loss, public_training_memory_scope
    from .streamed_memory_admission import STREAMED_MEMORY_CONTRACT

    if (config.adapter_type != 'lora' or config.lora_modules_to_save
            or os.environ.get(POLICY_ENV) not in (None, '')):
        return None
    if padded_loss_geometry is not None:
        from .physical_geometry import SequenceGeometry

        batch = padded_loss_geometry.get('batch', 1)
        logical = padded_loss_geometry['logical_sequence']
        physical = padded_loss_geometry['physical_sequence']
        if (type(batch) is not int or batch != config.batch_size or logical != config.max_length
                or SequenceGeometry.from_training_config(config).physical_sequence_length != physical
                or selected['batch'] != batch or selected['sequence'] != physical):
            raise ValueError('Source loss request differs from its planned fixed physical geometry')

    def estimate(reference_backend):
        support = query_support(
            model=config.model_name, trust_remote_code=config.trust_remote_code,
            rank=config.lora_r, lora_alpha=config.lora_alpha, target_modules=config.lora_target_modules,
            use_rslora=config.lora_use_rslora, use_dora=config.lora_use_dora,
            lora_dropout=config.lora_dropout, lora_bias=config.lora_bias,
            lora_plus_lr_ratio=config.lora_plus_lr_ratio, layers_to_transform=config.lora_layers_to_transform,
            batch_size=selected['batch'], sequence_length=selected['sequence'],
            precision=str(config.dtype), memory_mode=config.memory_mode,
            execution_memory_contract='streamed_v2', streamed_numerical_family='original_tt',
            streamed_reference_attention_backend=reference_backend,
            streamed_gradient_accumulation_steps=gradient_accumulation_steps,
            streamed_scheduled_optimizer=scheduled_optimizer,
        )
        return support.memory_breakdown or {}

    default = estimate(requested_reference_backend)
    limit = default.get('guarded_dram_bytes')
    if (default.get('memory_contract') != STREAMED_MEMORY_CONTRACT
            or not default.get('static_numerical_selection') or limit is None
            or (default['estimated_peak_bytes'] <= limit and not prefer_smaller)):
        return None
    with public_training_memory_scope(checkpointing_requested=config.gradient_checkpointing):
        bind_streamed_source_loss(selected['policy'])
        bounded = estimate('safe')
    loss_memory_key = ('selected_public_replay_loss_memory' if selected['batch'] == 1
                       else 'selected_public_batched_loss_memory')
    if (bounded.get('memory_contract') != STREAMED_MEMORY_CONTRACT
            or not bounded.get('static_numerical_selection')
            or bounded.get('guarded_dram_bytes') != limit
            or bounded.get(loss_memory_key, {}).get('policy') != selected['policy']
            or bounded['estimated_peak_bytes'] > limit):
        return None
    if (prefer_smaller or require_matching_contract) and (
            bounded['estimated_peak_bytes'] >= default['estimated_peak_bytes']
            or bounded['static_numerical_selection'].get('contract')
            != default['static_numerical_selection'].get('contract')):
        return None
    return dict(selected, complete_plan_estimate=dict(
        default_peak_bytes=default['estimated_peak_bytes'], bounded_peak_bytes=bounded['estimated_peak_bytes'],
        guarded_dram_bytes=limit, memory_contract=STREAMED_MEMORY_CONTRACT))


def select_original_bounded_loss(candidate, plan, numerical_contract, *, source_host_pressure=False,
                                  padded_loss_geometry=None):
    if candidate is None:
        return None
    from .streamed_compiled_replay import HEAD_RMS_SAFE_STREAMED_CONTRACT, SAFE_STREAMED_CONTRACT

    if numerical_contract not in (SAFE_STREAMED_CONTRACT, HEAD_RMS_SAFE_STREAMED_CONTRACT):
        return None
    architecture = plan.architecture
    estimate = candidate.get('complete_plan_estimate')
    sequence = plan.sequence_length
    if source_host_pressure or padded_loss_geometry is not None:
        # The streamed execution plan keeps the logical ceiling. The loss
        # workspace is built on the actual padded capture frames.
        sequence = plan.sequence_geometry.physical_sequence_length
        if padded_loss_geometry is not None and padded_loss_geometry != dict(
                logical_sequence=plan.sequence_length, physical_sequence=sequence):
            raise ValueError('Original bounded loss has a different logical or physical sequence')
    observed = original_bounded_loss_candidate(
        [(plan.batch_size, sequence)], architecture.vocabulary_size, architecture.hidden_size,
        complete_plan=estimate is not None, source_host_pressure=source_host_pressure,
    )
    if observed is None or (dict(observed, complete_plan_estimate=estimate) if estimate is not None else observed) != candidate:
        raise ValueError('Bounded Source loss plan differs from the sealed input geometry or loss reservation')
    return candidate['policy']


def verify_streamed_source_execution(result,expected):
    execution=result['execution']
    if (execution.get('actual_executor')!='resident_exact' or execution.get('fallback') is not None
            or execution.get('streamed_compiled_replay',{}).get('contract')!=expected):
        raise RuntimeError('Source compiler lost its explicitly selected actual streamed numerical owner')


def source_dense_unscaled_batch_scope(policy, actual_geometries):
    """Invocation-scoped internal selector configuration, never admission.

    Uses real archived physical input shapes. The existing canonical residual,
    norm/caller, SDPA/GQA, precision and capacity checks still decide the owner.
    Historical requests without this explicit field remain byte-policy inert.
    """
    from contextlib import contextmanager
    import os
    @contextmanager
    def scope():
        desired=policy.get('dense_unscaled_rms_batch')
        if desired is None:
            yield None
            return
        expected=source_numerical_policy(actual_geometries)
        if (policy.get('streamed_family')!='original_tt'
                or policy.get('actual_geometries')!=expected['actual_geometries']
                or expected.get('dense_unscaled_rms_batch') is None
                or desired!=expected['dense_unscaled_rms_batch']):
            raise ValueError('Source Dense batch policy differs from original typed selection or actual archived inputs')
        # Existing numerical selector has all original source contract guards.
        # This only removes the need for users to know a private env control.
        key='TT_FINETUNE_UNSCALED_RMS_BATCH_POLICY'
        previous=os.environ.get(key)
        receipt=dict(contract=desired['contract'],requested_policy=desired['requested_policy'],
            actual_geometries=expected['actual_geometries'],
            configured_only_not_actual_selected_owner_or_numerical_acceptance=True,
            canonical_semantic_selector_and_all_memory_ownership_guards_unchanged=True)
        try:
            os.environ[key]=desired['requested_policy']
            yield receipt
        finally:
            if previous is None:os.environ.pop(key,None)
            else:os.environ[key]=previous
    return scope()
