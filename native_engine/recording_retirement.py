"""Reuse original dense retirement at a verified prelaunch arena boundary."""

from copy import deepcopy
from pathlib import Path

from .interface_owner_retirement import STOCK_LIFETIMES, _verify_resource_retirement
from .memory_policy import arena_capacity_receipt, original_workspace_handoff
from .original_resource_retirement import select_resource_retirement
from .ownership import _owned_arena_boundary
from .preparation_lifetimes import simulate, verify_disjoint_epoch_reset_targets
from .structural import pin, read


CONTRACT = "ORIGINAL_DENSE_RECORDING_COMPLETION_REBIND_V1"
OFFSETS = "experimental_compiled_workspace_offsets"


def _checked(identity):
    if pin(identity["path"]) != identity:
        raise ValueError("Recording completion evidence changed")
    return read(identity["path"])


def uses_recording_retirement(identity):
    return _checked(identity).get("contract") == CONTRACT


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
    if (capacity["kind"] != "total_capacity" or capacity.get("memory_domain", "DRAM") != "DRAM"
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
    points, added, _ = select_resource_retirement(program, previous, available)
    last = max((at for name, at in previous if name == block and at <= failed_event), default=-1)
    snapshot = _checked(capacity["snapshot"])
    block_id = snapshot["allocation_receipt_blocks"].get(block)
    if block_id is None:
        return None
    columns = snapshot["allocation_receipt_columns"]
    row_kind, row_step, row_generation = map(columns.index, ("kind", "step", "generation"))
    kinds = snapshot["allocation_receipt_kind"]
    invocation_generations = {row[row_generation] for row in snapshot["allocation_receipts"]
                              if row[row_step] == step and row[row_kind] == kinds["allocate"]}
    invocation_generations.difference_update(
        row[row_generation] for row in snapshot["allocation_receipts"]
        if row[row_step] != step and row[row_kind] == kinds["bind_cell"])
    relevant = [point for point in added if point[0] == block and last < point[1] <= failed_event]
    # Count only measured live generations with exclusively attributable bindings
    # in the failing invocation and no future dependency at the original cut.
    attribution = None
    for point in sorted(relevant):
        at = point[1]
        keep = set(points[point]["keep_cells"]) | retained
        attributed = sum(
            row["bytes_per_bank"] for row in capacity["live_generations"]
            if row["generation"] in invocation_generations
            and row["allocation_block"] == block_id and row["allocation_event"] < at
            and row["cells"] and all(
                cell["block"] == block_id and cell["event"] < at and cell["cell"] not in keep
                for cell in row["cells"])
        )
        if attributed >= capacity["allocator"]["requested_aligned_per_bank"]:
            attribution = dict(before_event=at, attributed_per_bank=attributed)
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


def prepare(program, *, template, job, output, retained_output, manifest):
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
    if capacity["kind"] == "fragmentation":
        from .interval_workspace import original_interval_workspace_retry
        from .verified_workspace_replay import _verify_roots

        _verify_roots(prepared, handoff["worker_log"], _checked(snapshot))
        selected = original_interval_workspace_retry(prepared, failure, job / "original-recorded-placement")
        if selected is None:
            return None
        candidate, proof = selected
        placement = _checked(candidate[OFFSETS]["offset_plan"])
        placement["source_snapshot"] = durable["snapshot"]
        path = job / "RECORDED_FRAGMENTATION_OFFSETS.json"
        save(path, placement)
        durable["observed_fragmentation_offsets"] = pin(path)
    else:
        selected = _select(prepared, failure)
        if selected is None:
            return None
        _, proof = selected
    progress = output / "NATIVE_PROGRESS.jsonl"
    if progress.is_file():
        durable["empty_progress"] = dict(pin(progress), path=str(retained_output / progress.name))
    path = job / "RECORDING_COMPLETION_RETRY.json"
    save(path, dict(contract=CONTRACT, template=template, **durable, proof=proof,
                    original_request=pin(job / "request.json"),
                    original_supervision=handoff["supervision"], observed_runtime_log=handoff["worker_log"]))
    return pin(path)


def bind(program, template, identity):
    receipt = _checked(identity)
    before = _checked(receipt["failed_program"])
    failed = _checked(receipt["failed_execution"])
    close = _checked(receipt["original_supervision"])
    words = receipt["empty_observation"]
    snapshot = receipt["snapshot"]
    recorded = failed["prepared_program_worker"]["program"]
    if (receipt["template"] != template or receipt["contract"] != CONTRACT or before != program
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
    placement = receipt.get("observed_fragmentation_offsets")
    if placement is not None:
        from .interval_workspace import _check_placement
        from .verified_workspace_replay import _verify_roots

        observed = dict(failed, allocator_failure_snapshot=snapshot)
        capacity = arena_capacity_receipt(observed)
        if (capacity["kind"] != "fragmentation" or capacity.get("memory_domain", "DRAM") != "DRAM"
                or OFFSETS in program or _owned_arena_boundary(program, observed) is None):
            raise ValueError("Recorded placement rebind lost its verified DRAM fragmentation")
        plan = _checked(placement)
        details = capacity["allocator"]
        if plan["source_snapshot"] != snapshot:
            raise ValueError("Recorded placement rebind has different allocation events")
        roots = _checked(snapshot)
        _verify_roots(program, receipt["observed_runtime_log"], roots)
        _check_placement(roots, plan, dict(bytes_per_bank=details["requested_aligned_per_bank"],
                                          alignment=details["alignment"]))
        scope = dict(contract="SOURCE_BOUND_FIXED_OFFSETS_ONLY_V1", offset_plan=placement,
                     no_lifetime_alias_math_or_capacity_change=True, planned_requests=len(plan["requests"]))
        return dict(program, **{OFFSETS: scope}, observed_workspace_retry=identity)
    result = _select(program, dict(failed, allocator_failure_snapshot=snapshot))
    if result is None or result[1] != receipt["proof"]:
        raise ValueError("Recording owner rebind did not reproduce its original lifetime proof")
    candidate, _ = result
    return dict(candidate, observed_workspace_retry=identity)
