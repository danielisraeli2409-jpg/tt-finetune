"""Reuse original dense retirement at a verified prelaunch arena boundary."""

from copy import deepcopy
from pathlib import Path

from .interface_owner_retirement import STOCK_LIFETIMES, _verify_resource_retirement
from .memory_policy import arena_capacity_receipt, original_workspace_handoff
from .original_resource_retirement import select_resource_retirement
from .ownership import _owned_arena_boundary
from .preparation_lifetimes import simulate, suffix_keeps, verify_disjoint_epoch_reset_targets
from .structural import pin, read


CONTRACT = "ORIGINAL_DENSE_RECORDING_COMPLETION_REBIND_V1"
OFFSETS = "experimental_compiled_workspace_offsets"
METADATA_OFFSETS = "experimental_stock_metadata_workspace_offsets"


def _checked(identity):
    if pin(identity["path"]) != identity:
        raise ValueError("Recording completion evidence changed")
    return read(identity["path"])


def uses_recording_retirement(identity):
    return _checked(identity).get("contract") == CONTRACT


def _compiled_pressure_points(program, previous, selection, retained):
    """Use the typed scheduler's saved decisions and reconstruct their exact live sets."""
    points = dict(previous)
    queries = {}
    variants = program["variant_schedule"]
    completions = {
        "first": (program["completion_indices"]["first"], program["completion_keep_cells"]["first"])
    }
    completions.update((row["block"], (row["completion_index"], row["completion_keep_cells"]))
                       for row in variants["startup"] + variants["cycle"])
    for row in selection.get("additional_cuts", ()):
        block, index = row["block"], row["event"]
        before = index + 1
        if (block not in completions or not 0 <= index < completions[block][0]
                or program["blocks"][block][index]["kind"] not in {"submit", "toLayout"}
                or row["estimated_retireable_interface_bytes"] < selection["retireable_debt_limit_bytes"]):
            raise ValueError("Compiled recording pressure decision differs from its training body")
        if (block, before) not in previous:
            queries.setdefault(block, {})[before] = row["estimated_retireable_interface_bytes"]
    for block, cuts in queries.items():
        live = suffix_keeps(program["blocks"][block], completions[block][1], retained, (), cuts)
        for at, size in cuts.items():
            points[block, at] = dict(block=block, before_event=at, keep_cells=live[at],
                reason="RETIRED_LOGICAL_DEVICE_INTERFACE_BYTE_DEBT_EXCEEDS_CAPACITY_FRACTION",
                estimated_retireable_interface_bytes=size)
    return points, points.keys() - previous.keys()


def _select(program, failure):
    if (not __debug__ or "direct_placement_scope" not in program
            or program["device_schedule"]["mode"] != "full_step_resident"
            or program.get("experimental_epoch_disjoint_reset_targets", {}).get("contract")
            != "WRAPPER_RETAINED_FULL_RESET_SOURCE_DEAD_EPOCH_REUSE_V3"
            or "experimental_compiled_workspace_offsets" in program
            or "original_prelaunch_resource_retirement" not in program
            or "observed_workspace_retry" in program
            or program.get("trace_replay") is not False):
        return None
    boundary = _owned_arena_boundary(program, failure)
    if boundary is None:
        return None
    capacity = arena_capacity_receipt(failure)
    if (capacity["kind"] not in {"total_capacity", "fragmentation"} or capacity.get("memory_domain", "DRAM") != "DRAM"
            or "snapshot" not in capacity):
        return None
    block, failed_event = boundary
    step = int(failure["phase"].split("_")[1])
    stock = program.get(STOCK_LIFETIMES, {})
    if stock.get("contract") != "COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1":
        return None
    original_resources = _checked(program["original_prelaunch_resource_retirement"])["selection"]
    original_selection = original_resources.get("typed_resource_selection")
    if original_selection is None:
        return None
    measured = _checked(original_resources["allocator_preflight"])["actual_allocator_observation"]
    available = original_selection["actual_allocator_available_bytes"]
    if available != measured["available_bytes"] or measured["bank_count"] != capacity["allocator"]["banks"]:
        raise ValueError("Recording completion changed the original allocator observation")
    verify_disjoint_epoch_reset_targets(program)
    retained = (set(stock["initialization_observer_roots"])
                | set(program["bootstrap_cache_input_cells_retained_through_device_close"]))
    owner_policy = deepcopy(program["owner_completion_retirement"])
    previous = {(row["block"], row["before_event"]): row for row in owner_policy["points"]}
    fragmented = capacity["kind"] == "fragmentation"
    if fragmented:
        points, added = _compiled_pressure_points(program, previous, original_selection, retained)
    else:
        points, added, _ = select_resource_retirement(program, previous, available)
    last = max((at for name, at in previous if name == block and at <= failed_event), default=-1)
    snapshot = _checked(capacity["snapshot"])
    block_id = snapshot["allocation_receipt_blocks"].get(block)
    if block_id is None:
        return None
    columns = snapshot["allocation_receipt_columns"]
    row_kind, row_step, row_generation = map(columns.index, ("kind", "step", "generation"))
    kinds = snapshot["allocation_receipt_kind"]
    contiguous_generations = set()
    required = capacity["allocator"]["requested_aligned_per_bank"]
    if fragmented:
        # A sum of dead tensors in separate holes does not resolve fragmentation.
        # Require a single observed allocation that could accommodate this request
        # at its old aligned offset. The real allocator remains authoritative.
        from .check_actual_workspace_offsets10057 import check_actual

        roots = snapshot["physical_segments_base_and_per_bank_bytes"]
        check_actual(snapshot, {"segments_per_bank": [size for _, size in roots], "requests": []})
        size_col, address_col, segment_col = map(columns.index, ("bytes_per_bank", "address_per_bank", "segment"))
        alignment = capacity["allocator"]["alignment"]
        contiguous_generations = {
            row[row_generation] for row in snapshot["allocation_receipts"]
            if row[row_kind] == kinds["allocate"] and row[size_col] >= required
            and (row[address_col] - roots[row[segment_col]][0]) % alignment == 0
        }
    invocation_generations = {row[row_generation] for row in snapshot["allocation_receipts"]
                              if row[row_step] == step and row[row_kind] == kinds["allocate"]}
    invocation_generations.difference_update(
        row[row_generation] for row in snapshot["allocation_receipts"]
        if row[row_step] != step and row[row_kind] == kinds["bind_cell"])
    relevant = [point for point in added if point[0] == block and last < point[1] <= failed_event]
    # Runtime bind receipts contain slot indices, while the compiler's keep
    # sets use logical labels. Both are dense only on some compiled programs.
    labels = program["cell_labels"]
    for row in capacity["live_generations"]:
        if any(not 0 <= cell["cell"] < len(labels) for cell in row["cells"]):
            raise ValueError("Recording workspace binding refers to an unknown tensor slot")
    # Count only measured live generations with exclusively attributable bindings
    # in the failing invocation and no future dependency at the original cut.
    attribution = None
    for point in sorted(relevant):
        at = point[1]
        keep = set(points[point]["keep_cells"]) | retained
        attributable = [
            row for row in capacity["live_generations"]
            if row["generation"] in invocation_generations
            and row["allocation_block"] == block_id and row["allocation_event"] < at
            and row["cells"] and all(
                cell["block"] == block_id and cell["event"] < at and labels[cell["cell"]] not in keep
                for cell in row["cells"])
        ]
        attributed = sum(row["bytes_per_bank"] for row in attributable)
        if attributed >= required:
            attribution = dict(before_event=at, attributed_per_bank=attributed)
            if fragmented:
                witness = next((row for row in attributable if row["generation"] in contiguous_generations), None)
                if witness is None:
                    attribution = None
                    continue
                attribution["contiguous_generation"] = witness["generation"]
                attribution["contiguous_bytes_per_bank"] = witness["bytes_per_bank"]
            break
    if attribution is None:
        return None

    candidate = dict(program, owner_completion_retirement=owner_policy)
    proof, victim = _verify_resource_retirement(candidate, points, added, retained)
    actual_invocation = simulate(candidate, program["experimental_owned_forward"]["training_steps"])
    verify_disjoint_epoch_reset_targets(candidate)
    return candidate, dict(original_recording_cuts=len(previous), added_recording_cuts=len(added),
        original_numerical_program_unchanged=True, measured_retirement_attribution=attribution,
        allocator_capacity=capacity["allocator"], actual_release_or_physical_fit_verified=False,
        dependency_simulations=proof, actual_invocation_simulation=actual_invocation,
        required_future_input_negative_control=list(victim))


def _worker_closes_without_updates(output, job, template, manifest):
    report = output / "execution/native_program_metrics.json"
    words = report.with_name("NATIVE_STEP_WORDS.bin")
    program = output / "PROGRAM.json"
    progress = output / "NATIVE_PROGRESS.jsonl"
    if (not all(path.is_file() for path in (report, words, program))
            or (progress.exists() and progress.stat().st_size)
            or any((output / name).exists() for name in ("training_metrics.json", "checkpoints", "adapter"))):
        return None
    failure = read(report)
    runtime_profile = read(job / "request.json")["context"]
    lane = dict(device=runtime_profile["device"])
    capacity = arena_capacity_receipt(failure)
    if (capacity is None or capacity["kind"] not in {"total_capacity", "fragmentation"}
            or capacity.get("memory_domain", "DRAM") != "DRAM" or "snapshot" not in capacity
            or failure.get("prepared_program_worker", {}).get("runtime") != manifest["runtime"]):
        return None
    handoff = original_workspace_handoff(failure=failure, report=report, words=words,
        worker_log=pin(job / "runtime.log"), template=template, runtime=manifest["runtime"],
        lane=lane, capacity=capacity, allow_fragmentation=True)
    if handoff is None:
        return None
    worker = failure["prepared_program_worker"]
    leases = worker["inherited_hardware_leases"]
    if ([item["mode"] for item in leases] != ["READ", "WRITE"]
            or [item["path"] for item in leases] != runtime_profile["lease_paths"]
            or [item["inherited_fd"] for item in leases] != runtime_profile["lease_descriptors"]):
        raise ValueError("Recording completion lost the original card and shared reset leases")
    expected = worker["program"]
    source = pin(program)
    if any(source[key] != expected[key] for key in source):
        raise ValueError("Recording completion retry has a different failed invocation")
    return handoff, failure, source, capacity


def prepare(program, *, template, job, output, retained_output, manifest, extend_metadata=False):
    if (not manifest or "direct_placement_scope" not in program or OFFSETS in program
            or program["device_schedule"]["mode"] != "full_step_resident"
            or program.get("trace_replay") is not False):
        return None
    observed = _worker_closes_without_updates(output, job, template, manifest)
    if observed is None:
        return None
    handoff, failure, before, capacity = observed
    snapshot = capacity["snapshot"]
    from .optimization import save

    durable = {name: dict(item, path=str(retained_output / Path(item["path"]).relative_to(output)))
               for name, item in (("failed_execution", handoff["report"]), ("failed_program", before),
                                  ("empty_observation", handoff["empty_step_words"]), ("snapshot", snapshot))}
    prepared = _checked(before)
    prior_metadata = None
    metadata = failure.get("compile_load_failure") is not None
    if extend_metadata:
        if not metadata or capacity["kind"] != "fragmentation":
            return None
        prior_metadata = _later_metadata_preparation(program, prepared, failure, snapshot, read(job / "request.json"))
        if prior_metadata is None:
            return None
    if capacity["kind"] == "fragmentation":
        from .verified_workspace_replay import _verify_roots

        if _owned_arena_boundary(prepared, failure, metadata=metadata) is None:
            return None
        _verify_roots(prepared, handoff["worker_log"], _checked(snapshot), metadata=metadata)
    selected = None if metadata else _select(prepared, failure)
    if selected is not None:
        _, proof = selected
    elif capacity["kind"] == "fragmentation":
        from .interval_workspace import original_interval_workspace_retry

        selected = original_interval_workspace_retry(prepared, failure, job / "original-observed-placement",
                                                    metadata=metadata)
        if selected is None:
            return None
        candidate, proof = selected
        placement = _checked(candidate[OFFSETS]["offset_plan"])
        placement["source_snapshot"] = durable["snapshot"]
        path = job / ("METADATA_FRAGMENTATION_OFFSETS.json" if metadata else "RECORDED_FRAGMENTATION_OFFSETS.json")
        save(path, placement)
        durable["observed_fragmentation_offsets"] = pin(path)
    else:
        return None
    progress = output / "NATIVE_PROGRESS.jsonl"
    if progress.is_file():
        durable["empty_progress"] = dict(pin(progress), path=str(retained_output / progress.name))
    path = job / "RECORDING_COMPLETION_RETRY.json"
    save(path, dict(contract=CONTRACT, template=template, **durable, proof=proof,
                    original_request=pin(job / "request.json"),
                    original_supervision=handoff["supervision"], observed_runtime_log=handoff["worker_log"],
                    **({"prior_metadata_placement": prior_metadata} if prior_metadata is not None else {})))
    return pin(path)


def _later_metadata_preparation(program, prepared, failure, snapshot, request):
    """Extend an exact startup placement only across a distinct prepared body."""
    prior = request["context"].get("observed_workspace_retry")
    if prior is None or prepared.get("observed_workspace_retry") != prior or METADATA_OFFSETS not in prepared:
        return None
    receipt = _checked(prior)
    if (receipt.get("contract") != CONTRACT or "prior_metadata_placement" in receipt
            or "observed_fragmentation_offsets" not in receipt):
        return None
    previous_failure = _checked(receipt["failed_execution"])
    old = _owned_arena_boundary(program, previous_failure, metadata=True)
    new = _owned_arena_boundary(program, failure, metadata=True)
    if old is None or new is None or old[0] != "first" or new[0] == old[0]:
        return None
    sequence = program["variant_schedule"]
    if new[0] not in {item["block"] for item in sequence["startup"] + sequence["cycle"]}:
        return None
    observed = _checked(snapshot)
    planned = prepared[METADATA_OFFSETS]["planned_requests"]
    if (observed["fixed_offset_matched_requests"] != planned
            or observed["fixed_offset_prefix_requests"] != planned
            or observed["SDK_allocations_routed"] <= planned):
        return None
    return prior


def bind(program, template, identity):
    receipt = _checked(identity)
    before = _checked(receipt["failed_program"])
    failed = _checked(receipt["failed_execution"])
    close = _checked(receipt["original_supervision"])
    words = receipt["empty_observation"]
    snapshot = receipt["snapshot"]
    recorded = failed["prepared_program_worker"]["program"]
    prior = receipt.get("prior_metadata_placement")
    if prior is not None and "prior_metadata_placement" in _checked(prior):
        raise ValueError("Metadata placement may extend the startup witness once")
    previous = bind(program, template, prior) if prior is not None else program
    if (receipt["template"] != template or receipt["contract"] != CONTRACT or before != previous
            or recorded["template"] != template or recorded["sha256"] != receipt["failed_program"]["sha256"]
            or close["returncode"] != 1 or close["safety_event"] is not None
            or failed["device_close_failure_owners_quarantined"] is not False
            or pin(words["path"]) != words or Path(words["path"]).stat().st_size
            or snapshot["sha256"] != failed["allocator_failure_snapshot"]["sha256"]
            or pin(receipt["observed_runtime_log"]["path"]) != receipt["observed_runtime_log"]):
        raise ValueError("Recording owner rebind lost its exact terminal zero-update witness")
    progress = receipt.get("empty_progress")
    if progress is not None and (pin(progress["path"]) != progress or Path(progress["path"]).stat().st_size):
        raise ValueError("Recording owner rebind cannot follow published training progress")
    del before
    observed = dict(failed, allocator_failure_snapshot=snapshot)
    placement = receipt.get("observed_fragmentation_offsets")
    attribution = receipt["proof"].get("measured_retirement_attribution", {})
    if placement is not None or "contiguous_generation" in attribution:
        from .verified_workspace_replay import _verify_roots

        metadata = observed.get("compile_load_failure") is not None
        _verify_roots(program, receipt["observed_runtime_log"], _checked(snapshot), metadata=metadata)
    if placement is not None:
        from .interval_workspace import _check_placement

        field = METADATA_OFFSETS if metadata else OFFSETS
        capacity = arena_capacity_receipt(observed)
        if (capacity["kind"] != "fragmentation" or capacity.get("memory_domain", "DRAM") != "DRAM"
                or field in program or _owned_arena_boundary(program, observed, metadata=metadata) is None):
            raise ValueError("Placement rebind lost its verified DRAM fragmentation")
        plan = _checked(placement)
        details = capacity["allocator"]
        if plan["source_snapshot"] != snapshot:
            raise ValueError("Recorded placement rebind has different allocation events")
        roots = _checked(snapshot)
        if prior is not None and _later_metadata_preparation(
                program, previous, observed, snapshot, _checked(receipt["original_request"])) != prior:
            raise ValueError("Metadata refinement lost its verified later-body allocation prefix")
        _check_placement(roots, plan, dict(bytes_per_bank=details["requested_aligned_per_bank"],
                                          alignment=details["alignment"]))
        scope = dict(contract="SOURCE_BOUND_FIXED_OFFSETS_ONLY_V1", offset_plan=placement,
                     no_lifetime_alias_math_or_capacity_change=True, planned_requests=len(plan["requests"]))
        return dict(program, **{field: scope}, observed_workspace_retry=identity)
    result = _select(program, observed)
    if result is None or result[1] != receipt["proof"]:
        raise ValueError("Recording owner rebind did not reproduce its original lifetime proof")
    candidate, _ = result
    return dict(candidate, observed_workspace_retry=identity)


def plan_unbound_retirement(program, observation):
    """Apply verified compiler cut decisions to a complete unlaunched SDK walk.

    Keep each existing cut. Verify the union against every read and carry
    before exposing a candidate. Nothing here authorizes a device submission.
    """
    if (not __debug__ or observation["contract"] != "UNBOUND_RECORDED_DEMAND_V1"
            or observation["physical_admission"] is not False or observation["unsupported"]
            or observation["decision"] != "CHANGE_LIFETIMES_OR_DOMAIN_REQUIRED"
            or not observation["min_extra_per_bank_with_same_other_owners"]
            or "direct_placement_scope" not in program
            or program.get("device_schedule", {}).get("mode") != "full_step_resident"
            or program.get("experimental_epoch_disjoint_reset_targets", {}).get("contract")
            != "WRAPPER_RETAINED_FULL_RESET_SOURCE_DEAD_EPOCH_REUSE_V3"
            or program.get("experimental_owned_forward", {}).get("training_steps") != observation["steps"]
            or program.get("trace_replay") is not False or OFFSETS in program
            or "observed_workspace_retry" in program or "original_prelaunch_resource_retirement" not in program):
        return None
    receipt = _checked(program["original_prelaunch_resource_retirement"])
    selection = receipt["selection"].get("typed_resource_selection")
    if not selection or not selection["additional_cuts"]:
        return None
    stock = program[STOCK_LIFETIMES]
    if stock["contract"] != "COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1":
        return None
    retained = (set(stock["initialization_observer_roots"])
                | set(program["bootstrap_cache_input_cells_retained_through_device_close"]))
    policy = deepcopy(program["owner_completion_retirement"])
    previous = {(row["block"], row["before_event"]): row for row in policy["points"]}
    points, added = _compiled_pressure_points(program, previous, selection, retained)
    if not added:
        return None
    verify_disjoint_epoch_reset_targets(program)
    candidate = dict(program, owner_completion_retirement=policy)
    proof, victim = _verify_resource_retirement(candidate, points, added, retained)
    invocation = simulate(candidate, observation["steps"])
    verify_disjoint_epoch_reset_targets(candidate)
    return candidate, dict(added_recording_cuts=len(added), original_recording_cuts=len(previous),
                           dependency_simulations=proof, actual_invocation_simulation=invocation,
                           required_future_input_negative_control=list(victim), physical_admission=False)


def _finite_mask_storage(program):
    """Price the original finite SplitMix tape by immutable (site, slice).

    The first upload and the recurrent destination have disjoint epochs.
    Each compiler port keeps a separate writable target. Only the private
    source of the byte copy can have multiple readers. Recording compares
    every shared update byte and checks actual physical overlap separately.
    """
    from tt_finetune.runtime.native_splitmix_inputs import PREFIX, DIRECT_CONTRACT, verify_direct_program
    from .preparation_lifetimes import future_live_dense_reset_aliases

    doc = program.get("original_splitmix_inputs", {})
    steps = program["experimental_owned_forward"]["training_steps"]
    variant = program["variant_schedule"]
    epoch = program.get("experimental_epoch_disjoint_reset_targets")
    if (not epoch or doc.get("contract") != DIRECT_CONTRACT or steps < 2
            or variant["startup"] or len(variant["cycle"]) != 1
            or "public_training_contract" not in program or doc.get("input_tape_uses_saved_mask_as_value") is not False
            or any(k in program for k in ("finite_mask_reset_storage", "geometry_variants", "terminal_evaluation",
                "public_input_transport", "source_execution_variants", "input_window_variants",
                "evaluation_schedule", "checkpoint_schedule"))):
        return None
    verify_direct_program(program)
    cycle, = variant["cycle"]
    reserved = set(epoch["source_numerical_first_keep_cells"])
    reserved.update(x["source"] for field in ("entry_bindings", "bindings") for x in cycle[field] if x["kind"] == "cell")
    reserved.update(x["first_output"] for x in epoch["pairs"])
    reserved.update(x["cycle_output"] for x in epoch["pairs"])
    def uploads(name):
        code = program["blocks"][name]
        for index, creator in enumerate(code[:-1]):
            role = creator.get("dynamic_role", "")
            if creator["kind"] != "create_owned_host" or not role.startswith(PREFIX):
                continue
            op = code[index+1]
            if (op["kind"] == "toLayout" and op["inputs"] == creator["outputs"] and len(op["outputs"]) == 1
                    and op["outputs"][0] not in reserved and not op.get("experimental_device_prefix_initializer")):
                yield role, (index+1, op, creator["bytes"])
    first = dict(uploads("first"))
    groups, pairs = {}, []
    shared = 0
    for role, (i, swap, extent) in uploads(cycle["block"]):
        if role not in first:
            continue
        j, initial, size = first[role]
        if size != extent or (initial["layout"],initial["retain_option"]) != (swap["layout"],swap["retain_option"]):
            continue
        key = (tuple(doc["ordered_site_slices"][int(role[len(PREFIX):])]), swap["layout"], swap["retain_option"], extent)
        leader = groups.setdefault(key,role)
        if leader != role:
            shared += (steps-1)*extent
        pairs.append(dict(first_event=j, cycle_event=i, first_output=initial["outputs"][0],
                          cycle_output=swap["outputs"][0], bytes=extent, mask_role=role, mask_leader=leader))
    if not pairs or future_live_dense_reset_aliases(program, {"pairs": pairs}):
        return None
    return dict(contract="FINITE_GENERATION_EXACT_MASK_UPLOAD_V1", steps=steps, pairs=pairs,
                immutable_groups=len(groups), targets_bytes=sum(r["bytes"] for r in pairs), shared_bytes=shared)


def verify_deferred_owners(program):
    """Re-derive storage from the pinned invocation before any device allocation."""
    from .original_bounded_state_transfer import POLICY, verify_prepared_policy
    from .original_optimizer_loader import original_scope
    with original_scope(program.get("original_optimizer_resources")):
        if "finite_mask_reset_storage" in program:
            parent = dict(program)
            requested = parent.pop("finite_mask_reset_storage")
            if not requested or _finite_mask_storage(parent) != requested:
                raise ValueError("Finite mask storage lost its typed consumers or immutable generations")
        if POLICY in program:
            verify_prepared_policy(program)
        else:
            verify_disjoint_epoch_reset_targets(program)


def _deferred_owner_candidate(program, pressure, runtime_contract):
    from .original_bounded_state_transfer import select_deferred_state_transfer, verify_prepared_policy

    candidate = program
    changes = {}
    policy = _finite_mask_storage(program)
    if policy is not None:
        candidate = dict(candidate, finite_mask_reset_storage=policy)
        changes["source_groups"] = policy["immutable_groups"]
        changes["separate_targets"] = len(policy["pairs"])
        changes["predicted_shared_upload_bytes"] = policy["shared_bytes"] + policy["targets_bytes"]
    deficit = pressure["min_extra_per_bank_with_same_other_owners"] * pressure["domains"]["dram"]["banks"]
    if changes.get("predicted_shared_upload_bytes", 0) < deficit:
        transfer = select_deferred_state_transfer(candidate, runtime_contract=runtime_contract)
        if transfer is not None:
            candidate = transfer
            changes["state_transfer_dependencies"] = verify_prepared_policy(candidate)
    if not changes:
        return None
    if "state_transfer_dependencies" not in changes:
        verify_disjoint_epoch_reset_targets(program)
    # Reserve the known command demand in this same *unbound* walkthrough.
    # The extra transfer changes the command stream. Both SDK descriptors
    # must be re-encoded and independently re-priced before any binding.
    from .recorded_command_reservation import RESERVATION
    current = candidate["experimental_owned_forward"]
    if pressure["command_required_bytes"] > current[RESERVATION]:
        changes["provisional_command_bytes"] = pressure["command_required_bytes"]
        candidate = dict(candidate, experimental_owned_forward=dict(
            current, **{RESERVATION: pressure["command_required_bytes"]}))
    return candidate, dict(kind="finite_upload_and_state_ownership", changes=changes, physical_admission=False)


def reconsider_unbound_program(program, pressure, *, runtime_contract, directory, sdk_libraries=None):
    """Use a complete command/wrapper inventory before changing lifetime choices.

    A different retention or compact initialization contract invalidates the
    previous placement. Recollect both bodies before charging any savings.
    """
    from .preparation_lifetimes import decode_direct_lifetimes
    from .recorded_command_reservation import before_materialization
    from .source_prefix_initialization import (
        EPOCH_CAPACITY_PREFIX_PROOF, EPOCH_RESET_TARGETS, PREFIX_POLICY,
        prepare_epoch_capacity_prefix, verify_epoch_capacity_prefix,
    )
    if not __debug__:
        raise ValueError("Unbound resource selection requires active verification")
    commands = before_materialization(program, pressure, runtime_contract)
    if commands is not None:
        return commands
    metadata_only = pressure["decision"] == "CHANGE_METADATA_LIFETIMES_REQUIRED"
    if (pressure["contract"] != "UNBOUND_RECORDED_DEMAND_V1"
            or pressure["physical_admission"] is not False or pressure["unsupported"]
            or not (metadata_only or pressure["decision"] == "CHANGE_LIFETIMES_OR_DOMAIN_REQUIRED")
            or (pressure["metadata_shortfall_per_bank"] if metadata_only
                else pressure["min_extra_per_bank_with_same_other_owners"]) <= 0
            or program["experimental_owned_forward"]["training_steps"] != pressure["steps"]
            or program.get("device_schedule", {}).get("mode") != "full_step_resident"
            or program.get("trace_replay") is not False or "direct_placement_scope" not in program
            or OFFSETS in program or METADATA_OFFSETS in program or "observed_workspace_retry" in program):
        return None
    from .stock_metadata_workspace import FIELD, refresh_cached_reshape_bound
    if metadata_only:
        fresh = refresh_cached_reshape_bound(program, pressure["domains"]["dram"]["banks"], sdk_libraries)
        if fresh is program:
            return None
        savings = (program[FIELD]["cached_reshape_headroom"]["upper_bound_per_bank_bytes"]
                   - fresh[FIELD]["cached_reshape_headroom"]["upper_bound_per_bank_bytes"])
        recording = pressure["recording"]
        if (recording["peak_per_bank"] > recording["capacity_per_bank"]
                or not pressure["metadata"] or pressure["metadata_shortfall_per_bank"] != max(
                    m["peak_per_bank"] - m["capacity_per_bank"] for m in pressure["metadata"])
                or savings < pressure["metadata_shortfall_per_bank"]):
            return None
        return fresh, dict(kind="cached_reshape_bound", physical_admission=False, sdk=sdk_libraries)
    decoded = decode_direct_lifetimes(program)
    outcome = plan_unbound_retirement(decoded, pressure)
    if outcome is not None:
        candidate, witness = outcome
        updated = candidate["owner_completion_retirement"]
        if candidate != dict(decoded, owner_completion_retirement=updated):
            raise ValueError("Retirement changed the compiled workload")
        return dict(program, owner_completion_retirement=updated), dict(witness, kind="compiler_retirement")
    def activation_candidate():
        from .activation_lifetime_replay import KEY, select
        fresh = refresh_cached_reshape_bound(program, pressure["domains"]["dram"]["banks"], sdk_libraries)
        if KEY in program or "finite_mask_reset_storage" in program:
            return None
        policy = select(program, directory)
        if not policy:
            return None
        return dict(fresh, **{KEY: policy}), dict(
            kind="literal_activation_lifetime", physical_admission=False,
            reshape_sdk=sdk_libraries if fresh is not program else None,
            regions={name: len(rows) for name, rows in policy["blocks"].items()})

    if ("original_prelaunch_resource_retirement" not in program
            or program.get(EPOCH_RESET_TARGETS, {}).get("contract")
            != "WRAPPER_RETAINED_FULL_RESET_SOURCE_DEAD_EPOCH_REUSE_V3"):
        return None
    if PREFIX_POLICY in program or EPOCH_CAPACITY_PREFIX_PROOF in program:
        return _deferred_owner_candidate(program, pressure, runtime_contract) or activation_candidate()
    selection = _checked(program["original_prelaunch_resource_retirement"])["selection"]
    observation = selection["allocator_preflight"]
    actual = _checked(observation)["actual_allocator_observation"]
    if actual["bank_count"] != pressure["domains"]["dram"]["banks"]:
        raise ValueError("Allocator bank count changed")
    del decoded
    # This is the existing device-only prefix generator. The arithmetic
    # images stay pinned, the extra PadOps receive their own L1 proof.
    candidate = prepare_epoch_capacity_prefix(program, runtime_contract=runtime_contract,
        observation=observation, original_capacity=pressure, directory=directory)
    if candidate is None:
        return activation_candidate()
    parent = verify_epoch_capacity_prefix(candidate)
    if parent != program:
        raise ValueError("Compact staging does not invert to its compiled parent")
    del parent
    from .planning import verify_direct_attention_images
    scope = candidate["direct_placement_scope"]
    if program.get("numerical_images_modified") is not False:
        verified = verify_direct_attention_images(candidate, scope["ordered_blocks_sha256"])
        if "direct_original_attention_composition" in candidate and candidate["direct_original_attention_composition"] != verified:
            raise ValueError("Compact initialization changed the verified numerical composition")
    verify_disjoint_epoch_reset_targets(candidate)
    return candidate, dict(kind="compact_dense_identity", proof=candidate[EPOCH_CAPACITY_PREFIX_PROOF],
                           physical_admission=False)
