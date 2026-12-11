"""Source assembly through the canonical original compiler and planner.

Existing public-feature data adapters are engine capabilities, shared by all
frontends. No numerical image, algorithm or frontend-specific rule is added.
"""

from .original_optimizer_loader import original_module
from pathlib import Path
import json
from .structural import pin
from tt_finetune.runtime.native_input_tape import digest


class AdditionalSourceObservations(ValueError):
    def __init__(self, proof, remaining):
        self.proof = proof
        self.required_steps = proof['prefix'] + 2 * proof['period']
        self.next_steps = min(self.required_steps, remaining)
        super().__init__(f"Source observed {proof['observed_steps']} updates; the runtime needs "
                         f"{self.required_steps} to witness two complete cycles")


def lower_capture(capture, *, model, args, tools, runtime, directory, metadata, geometry_envelope=None, logical_sequence_ceiling=None, runtime_contract=None, counter_qualifier=None, preparation_execution=None, numerical_cache=None, allocator_preflight=None):
    if capture.get("numerical_reference_only", False):
        raise ValueError("A numerical reference does not contain HOST compiler payloads")
    import torch
    from .structural import read
    from .compiler import compile_observed_program
    from .source_inputs import source_plan, bind_real_ports
    from .ownership import owned_program
    from tt_finetune.runtime.native_counter_resource import prepare_counter

    directory = Path(directory)
    directory.mkdir()
    source = Path(capture["source_result"]["path"]).parent
    frames = torch.load(source / "batches.pt", map_location="cpu", weights_only=True)
    shapes = {tuple(batch["input_ids"].shape) for batch in frames}
    batch,sequence=map(int,frames[0]['input_ids'].shape)
    from tt_finetune.runtime.native_adapter_geometry import adapter_rank,source_adapter_geometry
    rank=adapter_rank(model)
    geometry=dict(R=rank,**(geometry_envelope or dict(B=batch,S=sequence)))
    plan = source_plan(source, source=pin(source / "request.json"),
                       model=dict(repo=model.name_or_path, revision=capture["revision"]),
                       geometry=geometry,steps=capture["discarded_preparation_updates"])
    adapter_geometry=source_adapter_geometry(source/'STATE_LAYOUT.json',rank)
    if adapter_geometry is not None:plan['adapter_geometry']=adapter_geometry
    evolving_input='source_evolving_module_input'in plan
    if evolving_input:
        from tt_finetune.runtime.native_module_inputs import validate_document
        validate_document(plan['source_evolving_module_input']['document'])
        weight=None
    else:
        lookup = read(source / "LOOKUP.json")
        matrix = lookup["matrix"]
        if digest(matrix["path"]) != matrix["sha256"] or not lookup["captured_before_first_update"]:
            raise ValueError("Source frozen lookup initializer changed")
        vocab, width = lookup["shape"]
        weight = torch.from_file(matrix["path"], shared=False, size=vocab * width,
                                 dtype=torch.bfloat16).reshape(vocab, width)
        if Path(matrix["path"]).stat().st_size != vocab * width * 2:
            raise ValueError("Source frozen lookup extent differs")
    position_path=source/'POSITION_INPUTS.json'
    position_inputs=read(position_path) if position_path.is_file() else None
    real = bind_real_ports(plan, frames, weight, read(source / "FIXED_INPUTS.json"),
                          position_inputs=position_inputs,optimizer_inputs=capture.get('optimizer_inputs'),
                          ordinal_inputs=capture.get('ordinal_inputs'),metadata=metadata)
    counter_arguments=dict(
        captured_images=(None if 'optimizer_data_inputs'in plan else {image["sha256"] for image in plan["binaries"]}),
        captured_metadata=(None if 'optimizer_data_inputs'in plan else metadata))
    try:
        component_path=prepare_counter(directory/'counter',**counter_arguments)
    except Exception as error:
        from tt_finetune.runtime.native_counter_resource import MissingQualifiedCounter
        if not isinstance(error,MissingQualifiedCounter)or error.matches!=0 or counter_qualifier is None:raise
        qualified=counter_qualifier(plan,metadata)
        component_path=prepare_counter(directory/'counter',qualified_resource=qualified,**counter_arguments)
    plan, normalization, result, program = compile_observed_program(plan, real, metadata, component_path,
        directory=directory, source_provenance=source/"CAPTURE.json",
        source_provenance_key="source_compilation_capture", source_layout_path=source/"STATE_LAYOUT.json")
    proof = program.get('source_geometry_schedule_proof')
    if proof is not None:
        remaining = capture['planned_optimizer_steps'] - capture.get('initial_optimizer_step', 0)
        observed = proof['observed_steps']
        required = proof['prefix'] + 2 * proof['period']
        if remaining > observed and observed < required:
            raise AdditionalSourceObservations(proof, remaining)
    scoped = program['schema'] == 'experimental_compact_iteration_program_v4'
    from .normalization import (
        normalize_private_inputs, original_transport_image, qualified_private_input_policy,
        select as normalization_ports,
    )
    from itertools import chain
    from .tiled_concat import literal_matches, qualified_matches as tiled_concat_matches
    import inspect
    original_source = original_module('qualify_reporting_followup')
    from .optimization import original_aligned_ordinal_packing, original_packed_reader_scope
    source_root = Path(inspect.getfile(original_source)).resolve().parent
    packed_reader_scope = original_packed_reader_scope(program)
    selected_private_inputs, reset_scope = qualified_private_input_policy(
        program, steps=capture['planned_optimizer_steps'],
        initial_optimizer_step=capture.get('initial_optimizer_step', 0),
        source_observations=capture['discarded_preparation_updates'])
    recorded_full = (reset_scope or {}).get('original_paged_recorded_Full')
    from .compile_context import PAGED_PROJECTION_SCALE_FIELD

    source_request = read(source / "request.json")
    if (source_request.get("source_numerical_policy", {}).get(PAGED_PROJECTION_SCALE_FIELD)
            and (recorded_full is None or args.save_strategy != 'none')):
        raise ValueError('Recorded paged Source did not reproduce the original private-input contracts')
    static_layout_authority = (reset_scope or {}).get('original_static_layout_initialization')
    if static_layout_authority is not None:
        from .preparation_lifetimes import restore_original_static_initialization
        program = restore_original_static_initialization(
            program, authority=static_layout_authority,
            directory=directory/'original-static-layout-initialization')
    else:
        from .preparation_lifetimes import restore_original_static_tile_transport
        program = restore_original_static_tile_transport(
            program, directory=directory/'original-static-tile-transport', source_root=source_root)
    if packed_reader_scope is not None and not packed_reader_scope.get('preserve_existing_optimized_schedule', False):
        selected_private_inputs.clear()
        program['original_packed_reader_scope'] = packed_reader_scope
    tiled_ports = ((module, has_device) for module, has_device, _
                   in tiled_concat_matches(program, source_root))
    for module, has_device in chain(tiled_ports, literal_matches(program, source_root)):
        document = read(module['metadata']['path'])
        if not has_device and not original_transport_image(document) and normalization_ports(document)[0]:
            # The original tiled-column transport needs this component's logical device.
            selected_private_inputs.add(module['image']['binary_id'])
    if not scoped and selected_private_inputs and packed_reader_scope is None:
        selected_private_inputs.difference_update(original_aligned_ordinal_packing(program))
    if scoped or selected_private_inputs:
        program = normalize_private_inputs(program, directory=directory/'private-inputs',
            source_result=capture['source_result'],
            only_modules=None if scoped else selected_private_inputs,
            trusted_metal_root=(preparation_execution or {}).get('lane', {}).get('metal_root'))
    from tt_finetune.runtime.native_literal_constants import hoist_source_literal_constants
    from tt_finetune.runtime.native_launch import launch_profile
    from .preparation_lifetimes import original_static_tile_pressure_scope
    from .original_runtime_authority import matches_recorded_paged_runtime
    from .original_attention_variants import original_reader_BF16_owners

    if recorded_full is not None and not matches_recorded_paged_runtime(program, runtime_contract, recorded_full):
        raise ValueError('Original recorded Full needs the verified original paged runtime')
    before_literal = program
    program = hoist_source_literal_constants(program, directory=directory/"source-literal-ports",
        tools=tools, profile=(launch_profile(args) if {"literal_constants", "source_creators"} & tools.get("helpers",{}).keys() else None),
        device_bf16=original_static_tile_pressure_scope(program) is not None,
        original_recorded_full=recorded_full,
        original_initialization_images=(reset_scope or {}).get('original_prelaunch_FP32_initializer_images', ()),
        original_BF16_images=original_reader_BF16_owners(program, source_root=source_root))
    if scoped:
        from .device_templates import remap_scopes
        remap_scopes(before_literal, program)
    from .update_workspace import restore_original_update_workspace
    program = restore_original_update_workspace(
        program, directory=directory/'original-update-workspace', source_root=source_root)
    (directory / "BEFORE_OWNERSHIP.json").write_text(json.dumps(program, indent=2) + "\n")
    lookup_path=None
    if not evolving_input:
        lookup_path = directory / "LOOKUP.json"
        source_gather_checked = (__debug__ and lookup.get("source_pretrained_HOST_table") is True
            and lookup.get("decoder_activation_or_device_readback") is False and bool(real["frames"])
            and all(any(port["role"] == "token_lookup_rows" and port["data_type_enum"] == 2
                        for port in frame["ports"]) for frame in real["frames"]))
        from .original_frozen_lookup import write_binding

        write_binding(lookup_path, geometry=geometry, steps=len(frames), shape=(vocab, width),
                      matrix=matrix, source_gather_checked=source_gather_checked)
    program = owned_program(program, plan, lookup_path, directory)
    if reset_scope is not None:
        if reset_scope.get('transport') == 'original_padded_streamed_identity':
            if not program.get('experimental_compact_streamed_identity_resets'):
                raise ValueError('Original padded identity needs the streamed reset owner')
            program['experimental_compact_padded_identity_resets'] = True
            program['original_normalized_padded_identity_reset_scope'] = reset_scope
        elif reset_scope.get('transport') == 'original_private_L1_only':
            program['original_private_L1_resource_scope'] = reset_scope
        elif (reset_scope.get('transport') != 'original_private_inputs_only'
              and program.pop('experimental_compact_streamed_identity_resets', False)):
            program['original_literal_streamed_reset_preparation'] = reset_scope
    if 'original_compiled_threefry_inputs'in plan:
        clock = plan['original_compiled_threefry_inputs']
        if original_static_tile_pressure_scope(program) is not None:
            # The original static Tile32/pressure owner has the fixed user
            # clock. Its independent Source capture can use the same prefix
            # of the phased clock. Reapply the original prefix proof to the
            # actual Source receipt before binding the execution inputs.
            from tt_finetune.runtime.native_threefry_inputs import (
                REGIME_PHASED_CONTRACT, completed_capture_clock,
            )

            if clock['identity']['contract'] == REGIME_PHASED_CONTRACT:
                item = clock['source_result']
                if item != capture['source_result'] or pin(item['path']) != item:
                    raise ValueError('Original fixed ThreeFry prefix lost its Source receipt')
                metrics = read(item['path'])
                selected = (metrics.get('native_source_stochastic_context') or {}).get('selected') or {}
                if selected.get('selected_by_actual_original_consumer_probe') is True:
                    identity = completed_capture_clock(metrics,
                        initial=clock['initial_optimizer_step'], steps=clock['source_frames'])
                    clock = dict(clock, identity=identity)
        program['original_compiled_threefry_inputs'] = clock
    if 'original_splitmix_inputs'in plan:
        program['original_splitmix_inputs']=plan['original_splitmix_inputs']
    from .counter_placement import prepare as prepare_counter_placement
    program = prepare_counter_placement(program, directory=directory)
    if scoped:
        from .device_templates import prepare_templates
        program = prepare_templates(program, directory=directory)
    if capture.get('source_qualified_sdk_repairs')is not None:
        program['source_qualified_sdk_repairs']=capture['source_qualified_sdk_repairs']
    if capture.get('compiler_statistics_ownership')is not None:
        item=capture['compiler_statistics_ownership']
        if digest(item['path'])!=item['sha256']:
            raise ValueError('Source compiler statistics receipt changed before lowering')
        program['source_compiler_statistics_ownership']=item
    from .interface_owner_retirement import EARLY_RETIREMENT, prepare_before_linking
    isolated_runtime = getattr(args, 'runtime_mode', 'isolated') != 'persistent'
    if (preparation_execution is not None and isolated_runtime and recorded_full is None
            and args.save_strategy == 'none' and args.eval_strategy == 'none'
            and not any(key in (reset_scope or {}) for key in
                        ('original_layered_owner_retirement', 'original_recorded_owner_retirement'))):
        program, allocator_preflight = prepare_before_linking(
            program, execution=preparation_execution, runtime=runtime,
            runtime_contract=runtime_contract, directory=directory/'original-prelink-retirement',
            allocator_preflight=allocator_preflight)
    early = program.get(EARLY_RETIREMENT)
    prelink_points = program['owner_completion_retirement']['points'] if early else None
    # Original linkers remap the original completion points. Resource
    # placement and CB/L1 accounting use the resulting executable graph.
    from .optimization import optimize_original_program
    optimization_args = dict(directory=directory/'original-optimizations', runtime=runtime,
        preparation_execution=preparation_execution, metadata_helper=tools['helpers']['metadata'],
        isolated_runtime=isolated_runtime)
    optimization_input = program
    if numerical_cache is None:
        program = optimize_original_program(program, **optimization_args)
    else:
        from .numerical_preparation import prepare

        program = prepare(program, **optimization_args, **numerical_cache)
    if early is not None:
        from collections import Counter

        def cut_contract(points):
            return Counter((p['block'], p['reason'], p.get('estimated_retireable_interface_bytes'))
                           for p in points)

        final_points = program['owner_completion_retirement']['points']
        if (program.get(EARLY_RETIREMENT) != early
                or cut_contract(final_points) != cut_contract(prelink_points)
                or len({(p['block'], p['before_event']) for p in final_points}) != len(final_points)):
            raise ValueError('Original linkers did not preserve the pre-link resource cuts')
    from tt_finetune.runtime.native_kernel_variants import select_qualified_kernel_variants
    select_qualified_kernel_variants(program,directory=directory)
    # Original layout passes may change an RNG consumer from row-major to
    # Tile32. Bind the unchanged qualified producer to those final descriptors.
    from tt_finetune.runtime.native_ordinal_producer import bind_device_producer
    from .original_ordinal_prelaunch import qualified_original_device_scope
    bind_device_producer(program, plan, directory, qualified_original_scope=qualified_original_device_scope)
    # Optimizations can add or move consumers of existing device owners.
    # Compute retirement against the final numerical graph.
    from .preparation_lifetimes import prepare as prepare_lifetimes
    if early is None:
        program = prepare_lifetimes(program, directory=directory)
    else:
        original_owners = program['owner_completion_retirement']
        stock_view = dict(program, owner_completion_retirement=dict(original_owners, points=[]))
        program = prepare_lifetimes(stock_view, directory=directory)
        program['owner_completion_retirement'] = original_owners
    layered = (reset_scope or {}).get('original_layered_owner_retirement')
    if layered is not None:
        from .layered_owner_retirement import prepare as prepare_layered_owner_retirement
        program = prepare_layered_owner_retirement(program, authority=layered, directory=directory)
    original_retirement = (reset_scope or {}).get('original_recorded_owner_retirement')
    if original_retirement is not None:
        if pin(original_retirement['path']) != original_retirement:
            raise ValueError('Original recorded ownership evidence changed')
        from .preparation_lifetimes import restore_recorded_ownership
        program = restore_recorded_ownership(program, directory=directory/'recorded-ownership')
    if recorded_full is not None:
        from .preparation_lifetimes import restore_original_paged_recorded_ownership

        program = restore_original_paged_recorded_ownership(program, directory=directory)
    original_backing = (reset_scope or {}).get('original_initializer_backing')
    if original_backing is not None and 'experimental_compile_load_lifetimes' in program:
        original_backing_authority = original_backing.get('original_authority')
        if original_backing_authority is not None and pin(original_backing_authority['path']) != original_backing_authority:
            raise ValueError('Original bounded initializer evidence changed')
        from .bounded_initialization import prepare as bound_initializer_backings
        program = bound_initializer_backings(program, target_bytes=original_backing['target_pending_backing_bytes'],
                                              directory=directory/'bounded-initialization')
    elif original_backing is None and recorded_full is None:
        from .bounded_initialization import prepare_static_backings
        frozen_budget = None
        if (preparation_execution is not None and isolated_runtime
                and args.save_strategy == 'none' and args.eval_strategy == 'none'):
            frozen = read(capture['source_result']['path']).get('native_source_original_frozen_loss') or {}
            if frozen.get('actual_frozen_owner_selected') is True:
                if pin(capture['source_result']['path']) != capture['source_result']:
                    raise ValueError('Original frozen-owner evidence changed')
                frozen_budget = preparation_execution['profile']
        program = prepare_static_backings(program, directory=directory/'bounded-initialization',
                                          isolated_frozen_budget=frozen_budget)
    if preparation_execution is not None and allocator_preflight is None:
        from .probe import observe_for_fit

        allocator_preflight = observe_for_fit(**preparation_execution, runtime=runtime,
            directory=directory/'original-allocator-preflight')
    from .memory_policy import pre_model_command_capacity, select_staged_command_pressure

    scope = None
    if numerical_cache is not None:
        scope = dict(isolated=isolated_runtime,
            steps=capture["planned_optimizer_steps"], initial_step=capture.get("initial_optimizer_step", 0),
            save_strategy=args.save_strategy, eval_strategy=args.eval_strategy,
            compile_options=numerical_cache["compile_options"])
    staged_pressure = select_staged_command_pressure(program, scope=scope, runtime=runtime,
        runtime_contract=runtime_contract, observation=allocator_preflight, directory=directory)
    command_capacity = pre_model_command_capacity(program, allocator_preflight)
    full_scope = (
        staged_pressure is None and recorded_full is None
        and (command_capacity is None or command_capacity["full_command_possible"])
    )
    original_epoch_reuse = ((reset_scope or {}).get('original_disjoint_epoch_reset_targets')
                            if full_scope else None)
    schedule = program['variant_schedule']
    # The existing 4+20 Fit protocol stages its whole input horizon. The
    # original reset planner can reuse an earlier owner after its last use
    # when the schedule has exactly one recurrent body and no callback.
    finite_reset_reuse = (
        full_scope and capture['planned_optimizer_steps'] == 24 and capture.get('initial_optimizer_step', 0) == 0
        and args.save_strategy == 'none' and args.eval_strategy == 'none'
        and not program.get('experimental_compact_padded_identity_resets')
        and program.get('experimental_compact_streamed_identity_resets') is True
        and not schedule['startup'] and len(schedule['cycle']) == 1
        and schedule['cycle'][0]['dynamic_scalar']
        and not any(key in program for key in ('geometry_variants', 'input_window_variants',
                   'source_execution_variants', 'terminal_evaluation', 'evaluation_schedule'))
        and 'original_physical_epoch_disjoint_reset_target_reuse_v2'
        in (runtime_contract or {}).get('runtime_capabilities', ())
    )
    dense_reset_scope = None
    if (full_scope and capture.get('initial_optimizer_step', 0) == 0
            and 1 <= capture['planned_optimizer_steps'] <= 24
            and args.save_strategy == 'none' and args.eval_strategy == 'none'
            and original_epoch_reuse is None and not finite_reset_reuse
            and program['schema'] == 'experimental_compact_training_program_variants_v3'
            and not schedule['startup'] and len(schedule['cycle']) == 1
            and schedule['cycle'][0]['dynamic_scalar']
            and not any(key in program for key in ('geometry_variants', 'input_window_variants',
                       'source_execution_variants', 'terminal_evaluation', 'evaluation_schedule'))
            and 'original_physical_dense_epoch_disjoint_reset_target_reuse_v3'
            in (runtime_contract or {}).get('runtime_capabilities', ())):
        from .preparation_lifetimes import (
            measured_source_storage_owns_destinations, original_dense_epoch_scope,
            prepare_original_dense_epoch_targets,
        )
        dense_reset_scope = original_dense_epoch_scope(program)
        # The empty-card probe cannot certify a second set of dense
        # reset owners alongside a Source-selected scratch lifetime policy.
        # Keep the original typed authority and admit ordinary preparation
        # for the measured completed-layer and frozen-owner contracts.
        source_report = read(capture["source_result"]["path"])
        frozen_owner = source_report.get("native_source_original_frozen_loss") or {}
        resident = (source_report.get("execution") or {}).get("resident") or {}
        audit = resident.get("packing_audit") or {}
        parallel_memory = audit.get("dense_compiled_parallel_memory") or {}
        layer_cache = parallel_memory.get("completed_layer_destination_cache") or {}
        completed_layer_owns_scratch = (
            parallel_memory.get("engine_memory_contract")
            == "public_two_axis_parallel_complete_packed_layer_head_loss_lifetimes_v1"
            and layer_cache.get("policy") == "completed_layer_cache_v1"
            and layer_cache.get("every_saved_checkpoint_alias_retained") is True)
        scaled_memory = audit.get("dense_scaled_rms_owned_memory") or {}
        scaled_identity = audit.get("dense_scaled_rms_numerical_identity") or {}
        joint_replay = "completed_joint_inputs_one_local_backward_checkpoint_v1"
        geometry = program["geometry"]
        estimated = scaled_memory.get("estimated_device_bytes")
        budget = scaled_memory.get("budget_bytes")
        full_replay = scaled_memory.get("original_full_checkpoint_estimated_device_bytes")
        scaled_layers_own_scratch = (
            scaled_memory.get("contract") == "scaled_RMS_promoted_GQA_physical_packing_checkpoint_bound_lifetimes_v1"
            and scaled_identity.get("contract") == "original_compiled_tt_scaled_sequential_rms_gqa_v1"
            and scaled_memory.get("actual_completed_layer_cache_retirement") is True
            and scaled_memory.get("maximum_live_expanded_checkpoint_layers") == 1
            and scaled_memory.get("inputs_are_original_joint_NOT_reported_SDK") is True
            and scaled_memory.get("device_budget_unchanged") is True
            and scaled_memory.get("replay_checkpoint_schedule") == scaled_identity.get("replay_checkpoint_schedule") == joint_replay
            and scaled_memory.get("physical_batch_size") == scaled_identity.get("physical_batch_size") == geometry["B"]
            and scaled_memory.get("physical_sequence_buckets") == scaled_identity.get("physical_sequence_buckets") == [geometry["S"]]
            and all(type(value) is int for value in (estimated, budget, full_replay))
            and 0 < estimated <= budget < full_replay)
        source_owns_scratch = (
            completed_layer_owns_scratch or scaled_layers_own_scratch
            or measured_source_storage_owns_destinations(source_report, allocator_preflight))
        if source_owns_scratch and pin(capture["source_result"]["path"]) != capture["source_result"]:
            raise ValueError("Source scratch ownership receipt changed")
        infer_dense_reset_scope = (allocator_preflight is not None
            and frozen_owner.get("actual_frozen_owner_selected") is not True
            and not source_owns_scratch)
        if dense_reset_scope is None and infer_dense_reset_scope:
            from .optimization import original_deferred_direct_window_scope

            # The original late direct-window composition used immutable
            # reset images. The unchanged runtime checks their physical fit.
            selection = program['original_optimization_composition']
            if pin(selection['path']) != selection:
                raise ValueError('Original optimization composition changed before reset selection')
            passes = [row['pass_name'] for row in read(selection['path'])['selections']]
            original_order = ['original_FP32_layout_flow', 'original_outer_layout_generation_reuse',
                              'original_direct_packed_windows', 'original_BF16_attention_output_tiles']
            infer_dense_reset_scope = not (
                passes[-len(original_order):] == original_order
                and original_deferred_direct_window_scope(optimization_input))
        if dense_reset_scope is not None or infer_dense_reset_scope:
            program = prepare_original_dense_epoch_targets(
                program, scope=dense_reset_scope, directory=directory/'original-epoch-reset-targets')
    pressure_authority = ((reset_scope or {}).get('original_dependency_pressure_authority')
                          if dense_reset_scope is not None else None)
    from .preparation_lifetimes import original_static_tile_pressure_scope
    tiled_pressure_scope = original_static_tile_pressure_scope(program)
    pressure_arguments = {}
    if pressure_authority is None and tiled_pressure_scope is not None:
        pressure_authority, interval = tiled_pressure_scope
        pressure_arguments['interval_bytes'] = interval
    if pressure_authority is not None:
        from .ownership import original_pressure_retirement_retry
        if pin(pressure_authority['path']) != pressure_authority:
            raise ValueError('Original dependency-pressure evidence changed')
        pressure = original_pressure_retirement_retry(program, **pressure_arguments)
        if pressure is None:
            raise ValueError('Original dependency-pressure cuts did not match this fresh graph')
        program, proof = pressure
        proof_path = directory / 'ORIGINAL_DEPENDENCY_PRESSURE.json'
        proof_path.write_text(json.dumps(dict(historical_authority=pressure_authority, **proof),
                                         indent=2) + "\n")
        program['original_dependency_pressure_proof'] = pin(proof_path)
    if original_epoch_reuse is not None or finite_reset_reuse:
        from .preparation_lifetimes import restore_disjoint_epoch_reset_targets
        from .original_runtime_authority import matches_retained_preparation_runtime
        from .source_prefix_initialization import SOURCE_PREFIX_AUTHORITY, original_retained_decoder_scope

        retained_tile_scope = (original_retained_decoder_scope(program) is not None
            and matches_retained_preparation_runtime(
                program, runtime_contract, read(SOURCE_PREFIX_AUTHORITY)["qualified_runtime_source_manifest_sha256"]))
        row_major = (original_epoch_reuse is None and finite_reset_reuse and not retained_tile_scope
                     and 'original_physical_row_major_epoch_reset_targets_v1'
                     in (runtime_contract or {}).get('runtime_capabilities', ()))
        program = restore_disjoint_epoch_reset_targets(
            program, authority=original_epoch_reuse, directory=directory/'original-epoch-reset-targets',
            row_major=row_major)
        if finite_reset_reuse:
            from .ownership import prepare_finite_reset_retirement
            program = prepare_finite_reset_retirement(program)
    program['input_geometry']=dict(logical_sequence_ceiling=(args.max_seq_length if logical_sequence_ceiling is None else logical_sequence_ceiling),
        physical_sequence_ceiling=geometry['S'],actual_source_frames=[list(frame['input_ids'].shape)for frame in frames],
        padding_is_not_supervised_context=True)
    if position_inputs is not None:
        program['experimental_position_inputs']=pin(position_path)
    original_static_l1 = (reset_scope or {}).get('original_static_private_L1_workspace', False)
    small_l1_proof = (packed_reader_scope or {}).get('small_L1_guard_proof')
    if small_l1_proof is None:
        small_l1_proof = (reset_scope or {}).get('small_L1_guard_proof')
    if small_l1_proof is None:
        from .private_l1_preparation import original_zero_request_small_guard_proofs
        small_l1_proof = original_zero_request_small_guard_proofs(capture['checkpoint'], geometry)
    if small_l1_proof is None and not original_static_l1:
        from .private_l1_preparation import prepare_original_guarded_frontier
        from .source_prefix_initialization import prepare_original_source_prefix
        from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

        program = prepare_original_source_prefix(program, runtime_contract=runtime_contract, directory=directory,
                                                 recorded_staged_pressure=staged_pressure)
        guarded = prepare_original_guarded_frontier(program, directory=directory)
        if guarded is not None:
            program = guarded
        else:
            program['experimental_adaptive_L1_workspace']=prepare_l1_policy(program,directory)
            if ((reset_scope or {}).get('original_zero_request_L1_foreign_holder_guard')
                    or 'original_finite_reset_owner_retirement' in program):
                program['experimental_adaptive_L1_workspace']['observe_zero_request_ownership'] = True
    else:
        from .private_l1_preparation import prepare, bind_original_small_guards
        program['experimental_private_L1_workspace'] = prepare(program, directory=directory/'private-l1')
        if small_l1_proof is not None:
            evidence = Path(__file__).parent/'resources/private_l1'
            proofs = {key: dict(value, path=str(evidence/value['path']))
                      for key, value in small_l1_proof.items()}
            program = bind_original_small_guards(program, proofs,
                                                  directory=directory/'small-l1-guards')
    if early is not None:
        from .interface_owner_retirement import bind_early_stock_preparation

        program = bind_early_stock_preparation(program, directory=directory)
    elif preparation_execution is not None and recorded_full is None:
        from .interface_owner_retirement import prepare_for_fit

        program = prepare_for_fit(program, execution=preparation_execution,
                                  runtime=runtime, directory=directory,
                                  allocator_preflight=allocator_preflight)
    from .original_large_upload_lifetimes import prepare as prepare_large_upload_lifetimes

    if recorded_full is None:
        program = prepare_large_upload_lifetimes(program, directory=directory)
    program = finish_physical_plan(program, runtime=runtime, runtime_contract=runtime_contract,
        geometry=dict(R=geometry["R"], B=geometry["B"], actual_S=max(shape[1] for shape in shapes),
                      physical_S=geometry["S"]),
        source_root=source_root, directory=directory, metadata_helper=tools["helpers"]["metadata"],
        preparation_profile=preparation_execution["profile"] if preparation_execution is not None else None,
        source_result=capture["source_result"],
        allocator_preflight=allocator_preflight, staged_pressure=staged_pressure)
    path = directory / "PROGRAM.json"
    path.write_text(json.dumps(program, indent=2) + "\n")
    proof = dict(source_compilation=capture, program=pin(path),
        prefix=result["prefix"], period=result["period"],
        all_observed_input_joins=result["all_observed_input_joins"],
        wrong_phi_negative=result["wrong_phi_negative"],
        numerical_images_modified=program['numerical_images_modified'],
        original_numerical_payloads_modified=program.get('original_numerical_payloads_modified',False),
        independent_Original_TT_qualification=False)
    (directory / "LOWERING.json").write_text(json.dumps(proof, indent=2) + "\n")
    return path, plan


def finish_physical_plan(program, *, runtime, runtime_contract, geometry, source_root, directory,
                         metadata_helper, preparation_profile, allocator_preflight, staged_pressure,
                         source_result=None, invocation_steps=None):
    """Compose the original schedule and final physical policies after lowering."""
    from .structural import read
    phase_plan = program["experimental_owned_forward"]["phase_plan"]
    if pin(phase_plan["path"]) != phase_plan:
        raise ValueError("Training phase partition changed before physical planning")
    phases = read(phase_plan["path"])
    from .memory_policy import select

    program = select(program, phases=phases["phase_partitions"], geometry=geometry,
        runtime=runtime, runtime_contract=runtime_contract, observation=allocator_preflight,
        directory=directory, recorded_pressure=staged_pressure, compact_oversized_resets=True,
        invocation_steps=invocation_steps)
    if "direct_placement_scope" in program and allocator_preflight is not None:
        from .interface_owner_retirement import prepare_for_fit

        program = prepare_for_fit(program, execution=None, runtime=runtime, directory=directory,
                                  allocator_preflight=allocator_preflight)
        if program["device_schedule"]["mode"] == "full_step_resident":
            from .private_l1_preparation import prepare_original_guarded_frontier

            guarded = prepare_original_guarded_frontier(program, directory=directory)
            if guarded is not None:
                program = guarded
    if source_result is not None:
        from .preparation_lifetimes import FROZEN_RECORDED_OWNERS, prepare_frozen_recorded_ownership
        from .bf16_shared_slice_layout import PROOF as SHARED_SLICE, link as link_shared_slices

        program = prepare_frozen_recorded_ownership(program, source_result=source_result,
                                                    directory=directory)
        frozen_recorded_owners = FROZEN_RECORDED_OWNERS in program
        if frozen_recorded_owners:
            from .bf16_loss_layout import PROOF, link

            program, receipt = link(program, directory / 'original-bf16-loss-layout',
                                    source_root=source_root, metadata_helper=metadata_helper,
                                    metadata_profile=preparation_profile)
            if receipt is not None:
                program[PROOF] = pin(receipt)

        # The slice linker proves its own full-step layout and lifetime contract.
        program, receipt = link_shared_slices(program, directory / 'original-shared-slice-layout',
            source_root=source_root, metadata_helper=metadata_helper, metadata_profile=preparation_profile)
        if receipt is not None:
            program[SHARED_SLICE] = pin(receipt)

        if frozen_recorded_owners:
            from .source_prefix_initialization import prepare_original_frozen_source_prefix

            program = prepare_original_frozen_source_prefix(program, runtime_contract=runtime_contract,
                                                           directory=directory)
    if program["device_schedule"]["mode"] == "bounded_resident_regions":
        from .original_batched_publication import prepare as prepare_publication
        from .original_backward_mask_cache import prepare_bounded
        from .private_l1_preparation import restore_paged_workspace

        program = prepare_publication(program, directory=directory / "original-batched-publication",
                                      metadata_helper=metadata_helper, metadata_profile=preparation_profile)
        program = prepare_bounded(program, directory=directory / "original-bounded-mask",
                                  metadata_helper=metadata_helper, metadata_profile=preparation_profile)
        program = restore_paged_workspace(program, directory=directory / "original-paged-private-l1")
    from .final_domain_preparation import prepare_prelaunch as prepare_final_domain

    program = prepare_final_domain(program, directory=directory)
    from .deferred_phi_reservation import prepare_original_state_transfer
    program = prepare_original_state_transfer(program, runtime_contract=runtime_contract)
    from .source_prefix_initialization import original_retained_decoder_scope
    if original_retained_decoder_scope(program) is not None:
        from .bounded_initialization import restore_original_startup_literals
        from .original_literal_pool import prepare as prepare_original_literal_pool

        program = restore_original_startup_literals(program, directory/'original-startup-literals')
        program = prepare_original_literal_pool(program, directory=directory/'original-literal-pool')
    if 'geometry_variants'in program:
        program['device_schedule']['geometry_variants']=program['geometry_variants']
        program['device_schedule']['geometry_is_capacity_envelope_not_padded_numerical_work']=True
    from .original_frozen_lookup import prepare as prepare_frozen_lookup

    program = prepare_frozen_lookup(
        program, directory=directory / "original-frozen-lookup", source_root=source_root,
        profile=preparation_profile or {}, runtime_contract=runtime_contract,
    )
    from .original_bounded_state_transfer import prepare as prepare_bounded_state_transfer

    return prepare_bounded_state_transfer(program, runtime_contract=runtime_contract)
