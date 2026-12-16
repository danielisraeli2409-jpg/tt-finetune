"""Apply the original workspace interval planner to a measured Fit failure."""

from inspect import getfile
import json
from pathlib import Path
import re
import subprocess
import sys

from .compiler import save
from .original_optimizer_loader import ACTIVE, original_module
from .original_observed_arena import rebind_smaller_arena
from .ownership import (
    _owned_arena_boundary,
    original_dense_retirement_retry,
    original_pressure_retirement_retry,
    refine_original_dense_retirement,
)
from .structural import pin, read


def _original_offline_plan(failure, snapshot_identity, directory):
    prepare = original_module("compile_offline_intervals10065").main

    driver = Path(getfile(prepare)).resolve()
    packer = driver.with_name("pack_interval_offsets10064")
    packer_identity = pin(packer)
    if packer_identity["sha256"] != "34671c28f4dbc4db3549ed63ddb6df5a3d1c49228f757893dd665cbd9fb88e7d":
        raise ValueError("Original offline workspace packer changed")

    inputs = directory / "observed"
    inputs.mkdir()
    (inputs / "FAILED_ALLOCATION_SNAPSHOT.json").symlink_to(snapshot_identity["path"])
    save(inputs / "RESULT.json", failure)
    output = directory / "original-offline"
    arguments = ["--stage", str(inputs), "--output", str(output), "--packer", str(packer)]
    loader = ACTIVE.get()
    command = ([sys.executable, "-B", str(driver), *arguments] if loader is None
               else loader.child_command(driver, arguments))
    with (directory / "OFFLINE_PACKER.log").open("xb") as log:
        subprocess.run(
            command,
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=750,
        )
    review_path = output / "RESULT.json"
    review = read(review_path)
    if "offset_plan" not in review:
        return None
    observed = pin((inputs / "FAILED_ALLOCATION_SNAPSHOT.json").resolve())
    plan_path = Path(review["offset_plan"]["path"])
    if (review["packer"] != packer_identity or review["source_snapshot"] != observed
            or observed != snapshot_identity
            or pin(plan_path) != review["offset_plan"]):
        raise ValueError("Original offline interval proof changed")
    placement = read(plan_path)
    placement["source_snapshot"] = snapshot_identity
    return placement, pin(driver), (packer_identity, pin(review_path), pin(plan_path))


def original_interval_workspace_retry(program, failure, directory, *, metadata=False):
    """Keep the complete observed allocation prefix inside its real DRAM root."""
    if _owned_arena_boundary(program, failure, metadata=metadata) is None:
        return None
    snapshot_identity = failure.get("allocator_failure_snapshot")
    if snapshot_identity is None:
        return None
    fields = {
        name: int(value)
        for name, value in re.findall(r";([a-z_]+)=(\d+)", failure["error"])
    }
    requested = fields["requested_aligned_per_bank"]
    if not fields["largest_free_per_bank"] < requested <= fields["free_per_bank"]:
        return None
    snapshot_path = Path(snapshot_identity["path"])
    if pin(snapshot_path) != snapshot_identity:
        raise ValueError("Native workspace failure snapshot changed")
    snapshot = read(snapshot_path)
    capacities = [capacity for _, capacity in snapshot["physical_segments_base_and_per_bank_bytes"]]
    if len(capacities) != fields["segments"] or sum(capacities) != fields["reserved_per_bank"]:
        raise ValueError("Workspace snapshot differs from the measured reserved extent")
    observed_requests = snapshot["SDK_allocations_routed"]
    previous = program.get("experimental_compiled_workspace_offsets")
    if previous is not None and observed_requests < previous["planned_requests"]:
        return None

    request = dict(bytes_per_bank=requested, alignment=fields["alignment"])
    if len(capacities) > 1:
        from .segmented_workspace import original_segmented_placement

        previous_plan = None if previous is None else _checked(previous["offset_plan"])
        if metadata:
            # Stock metadata uses the SDK size-aware placement policy. Check
            # the actual physical addresses rather than replaying them with the
            # recording arena's legacy high-address policy.
            roots = snapshot["physical_segments_base_and_per_bank_bytes"]
            previous_plan = dict(segments_per_bank=capacities, requests=[
                dict(generation=row[6], bytes_per_bank=row[8], alignment=row[10],
                     segment=row[11], offset_per_bank=row[7] - roots[row[11]][0])
                for row in snapshot["allocation_receipts"] if row[0] == 0])
            if len(previous_plan["requests"]) != observed_requests:
                return None
        result = original_segmented_placement(snapshot, request, previous_plan)
        if result is None:
            return None
        placement, segmented = result
        placement["source_snapshot"] = snapshot_identity
        directory = Path(directory)
        directory.mkdir()
        offset_path = directory / "OFFSET_PLAN.json"
        save(offset_path, placement)
        authority = pin(offset_path)
        candidate = dict(program, experimental_compiled_workspace_offsets=dict(
            contract="SOURCE_BOUND_FIXED_OFFSETS_ONLY_V1",
            offset_plan=authority,
            no_lifetime_alias_math_or_capacity_change=True,
            planned_requests=len(placement["requests"]),
        ))
        return candidate, dict(
            source=pin(getfile(original_segmented_placement)),
            workspace_dependencies=(snapshot_identity, authority, *segmented["sources"]),
            failure=failure["error"], phase=failure["phase"],
            independent_interval_check=segmented["independent_segment_overlap_check"],
            original_multi_segment_placement=segmented,
            arithmetic_and_ownership_retirement_unchanged=True,
        )

    check = original_module("check_workspace_intervals10050").check
    compile_prefix = original_module("compile_workspace_intervals10047").compile_prefix

    alternatives = [compile_prefix(snapshot, request, high) for high in (False, True)]
    selected = max((row for row in alternatives if row["fits"]),
                   key=lambda row: row["largest_per_bank"], default=None)
    directory = Path(directory)
    directory.mkdir()
    if selected is None:
        offline = _original_offline_plan(failure, snapshot_identity, directory)
        if offline is None:
            return None
        placement, producer, dependencies = offline
    else:
        placement = dict(
            contract="SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1",
            requests=selected["requests"],
            segments_per_bank=capacities,
            exact_SDK_free_sequence_retained=True,
            unknown_future_requests="ORIGINAL_HIGH_BEST_FIT",
            source_snapshot=snapshot_identity,
        )
        producer = pin(Path(getfile(compile_prefix)))
        dependencies = ()
    checked = check(snapshot, placement, request)
    assert checked["requests"] == observed_requests + 1

    offset_path = directory / "OFFSET_PLAN.json"
    save(offset_path, placement)
    offset_identity = pin(offset_path)
    candidate = dict(program)
    candidate["experimental_compiled_workspace_offsets"] = dict(
        contract="SOURCE_BOUND_FIXED_OFFSETS_ONLY_V1",
        offset_plan=offset_identity,
        no_lifetime_alias_math_or_capacity_change=True,
        planned_requests=checked["requests"],
    )
    return candidate, dict(
        source=producer,
        workspace_dependencies=(snapshot_identity, offset_identity, pin(Path(getfile(check))), *dependencies),
        failure=failure["error"],
        phase=failure["phase"],
        independent_interval_check=checked,
        arithmetic_and_ownership_retirement_unchanged=True,
    )


def _checked(item):
    if pin(item["path"]) != item:
        raise ValueError("Observed workspace retry dependency changed")
    return read(item["path"])


def fixed_workspace_plan(field):
    """Load the exact original address plan before execution."""
    return _checked(field["offset_plan"])


def verify_actual_fixed_workspace(result, plan):
    """Run the original independent 10076/10057 physical receipt check."""
    from .check_actual_workspace_offsets10057 import check_actual

    workspace = result["physical_workspace"]
    if (workspace["fixed_offset_matched_requests"] != len(plan["requests"])
            or workspace["fixed_offset_prefix_requests"] != len(plan["requests"])
            or workspace["fixed_offsets_change_retirement"] is not False):
        raise ValueError("Actual workspace did not preserve the original fixed prefix")
    return check_actual(workspace, plan)


def _verified_fixed_offset_failure(program, failure):
    offsets = program.get("experimental_compiled_workspace_offsets")
    if offsets is None or _owned_arena_boundary(program, failure) is None:
        return None
    observed = failure.get("allocator_failure_snapshot")
    if observed is None:
        return None
    snapshot = _checked(observed)
    if (snapshot["fixed_offset_matched_requests"] != offsets["planned_requests"]
            or snapshot["fixed_offset_prefix_requests"] != offsets["planned_requests"]):
        return None
    _checked(offsets["offset_plan"])
    return observed, offsets["offset_plan"]


def _retirement_with_replanned_offsets(result, dependencies):
    if result is None:
        return None
    candidate, proof = result
    # A changed completion boundary invalidates the observed free sequence.
    del candidate["experimental_compiled_workspace_offsets"]
    proof["workspace_dependencies"] = dependencies
    proof["obsolete_fixed_offsets_removed_after_lifetime_change"] = True
    return candidate, proof


def original_capacity_retirement_retry(parent, program, failure):
    """Refine original ownership lifetimes when moving offsets cannot fit."""
    if _owned_arena_boundary(program, failure) is None:
        return None
    fields = dict(re.findall(r";([a-z_]+)=(\d+)", failure["error"]))
    if int(fields["requested_aligned_per_bank"]) <= int(fields["free_per_bank"]):
        return None
    dependencies = _verified_fixed_offset_failure(program, failure)
    if dependencies is None:
        return None
    if parent is None:
        return _retirement_with_replanned_offsets(
            original_dense_retirement_retry(program, failure), dependencies,
        )
    return _retirement_with_replanned_offsets(
        refine_original_dense_retirement(parent, program, failure), dependencies,
    )


def original_interval_interface_retirement_retry(program, failure):
    """Use the measured capacity failure after successful fixed placement."""
    if 'original_interval-interface-debt_retirement_retry' in program:
        return None
    previous = _verified_fixed_offset_failure(program, failure)
    if previous is None:
        return None

    from .interface_owner_retirement import original_interface_retirement_retry
    from .check_actual_workspace_offsets10057 import check_actual

    # A new completion schedule makes the recorded free sequence obsolete.
    unplaced = dict(program)
    del unplaced['experimental_compiled_workspace_offsets']
    result = original_interface_retirement_retry(unplaced, failure)
    if result is None:
        return None
    candidate, proof = result
    snapshot, offsets = previous
    offset_placement = check_actual(_checked(snapshot), _checked(offsets))
    return candidate, dict(
        proof, source=pin(__file__), verified_previous_offsets=offset_placement,
        obsolete_fixed_offsets_removed_after_lifetime_change=True,
        workspace_dependencies=[snapshot, offsets, pin(getfile(check_actual)),
                                proof['source'], *proof['workspace_dependencies']],
    )


def original_fragmentation_retirement_retry(program, failure):
    """Try the original dependency cuts after offsets alone leave the same boundary blocked."""
    dependencies = _verified_fixed_offset_failure(program, failure)
    if dependencies is None:
        return None
    retirement = original_pressure_retirement_retry(program, failure)
    if retirement is None:
        # A denser existing owner schedule can leave too little dead output
        # between its last completion and the failing allocation at 512 MiB.
        # The same source-dependency selector checks a finer interval.
        retirement = original_pressure_retirement_retry(program, failure, interval_bytes=256 << 20)
    return _retirement_with_replanned_offsets(retirement, dependencies)


def _observed_invocation_roots(program, log, original_roots, *, metadata=False):
    """Recover the original setter's physical reservation witness."""
    memory_tag = "STOCK_LOSS_METADATA_WORKSPACE " if metadata else "PRELAUNCH_MEMORY "
    roots_tag = "METADATA_DRAM_SEGMENT_RESERVATIONS " if metadata else "OWNED_SEGMENT_RESERVATIONS "
    with Path(log).open() as stream:
        rows = [row for row in stream if row.startswith((memory_tag, roots_tag))]
    views = [json.loads(row.split(" ", 1)[1]) for row in rows if row.startswith(memory_tag)]
    observed = [json.loads(row.split(" ", 1)[1]) for row in rows if row.startswith(roots_tag)]
    if len(views) != 1 or len(observed) > 1:
        return None
    memory, = views
    if metadata and (not observed or memory.get("reserved") is not True
                     or memory.get("all_owned_interleaved_DRAM_in_both_bodies") is not True):
        return None
    banks = memory["banks"]
    reserve = program["experimental_owned_forward"]["actual_allocator_safety_reserve_bytes"]
    if type(banks) is not int or banks < 1 or memory["safety_reserve_global_bytes"] != reserve:
        raise ValueError("Workspace retry disagrees with the original allocator safety reserve")
    bank_reserve = (reserve + banks - 1) // banks
    total = (memory["free_per_bank"] - bank_reserve) // 4096 * 4096
    first = min(total, memory["largest_free_per_bank"]) // 4096 * 4096
    capacity_field = "per_bank_bytes" if metadata else "owned_arena_per_bank"
    if first <= 0 or first != memory[capacity_field]:
        raise ValueError("Workspace retry disagrees with the actual owning arena")
    if not observed:
        if len(original_roots) == 1 and first == total:
            # Older single-root workers reported only the allocator view.
            # 10087 retains relative offsets and does not bind the old base.
            return [[original_roots[0][0], first]]
        return None
    measured, = observed
    roots = measured["physical_segments_base_and_per_bank_bytes"]
    ordered = sorted(roots)
    if (not roots or any(type(base) is not int or base < 0 or type(size) is not int
                         or size <= 0 or size % 4096 for base, size in roots)
            or any(base + size > next_base for (base, size), (next_base, _) in zip(ordered, ordered[1:]))
            or roots[0][1] != first or sum(size for _, size in roots) > total
            or measured["reserved_global_bytes"] != sum(size for _, size in roots) * banks
            or measured["SDK_allocations_routed"] != 0 or measured["SDK_logical_retirements"] != 0
            or measured["allocation_receipts"]):
        raise ValueError("Workspace retry requires the measured prelaunch owning DRAM roots")
    return roots


def _check_placement(snapshot, offset_plan, failed):
    if len(offset_plan["segments_per_bank"]) != 1:
        from .segmented_workspace import verify_segmented_plan

        return verify_segmented_plan(snapshot, offset_plan, failed)
    check = original_module("check_workspace_intervals10050").check

    return check(snapshot, offset_plan, failed)


def _placement_input(program, offset_plan, log):
    snapshot = _checked(offset_plan["source_snapshot"])
    last = offset_plan["requests"][-1]
    failed = {key: last[key] for key in ("bytes_per_bank", "alignment")}
    _check_placement(snapshot, offset_plan, failed)
    roots = _observed_invocation_roots(program, log, snapshot["physical_segments_base_and_per_bank_bytes"])
    if roots is None:
        return None
    snapshot["physical_segments_base_and_per_bank_bytes"] = roots
    return snapshot, failed


def _existing_offsets_fit(plan, capacity):
    return max(row["offset_per_bank"] + row["bytes_per_bank"]
               for row in plan["requests"]) <= capacity


def _failed_offset_installation(failure):
    # The original setter emits this error before any routed allocation.
    # Its phase label can still name the preceding stock metadata walk.
    return (failure.get("error") in ("offset plan capacity mismatch", "offset plan schema mismatch")
            and failure.get("status") == "FAILED"
            and failure.get("device_close_failure_owners_quarantined") is False)


def prepare_observed_workspace_retry(program, *, template, job, output, retained_output, manifest=None):
    """Prepare one placement retry after the guarded worker reports real capacity."""
    if manifest and manifest.get("source_free_preparation") and program["device_schedule"]["mode"] == "full_step_resident":
        from .recorded_command_reservation import prepare as prepare_command_reservation

        reservation = prepare_command_reservation(program, template=template, job=job, output=output,
                                                  retained_output=retained_output, manifest=manifest)
        if reservation is not None:
            return reservation
    feature = program.get("experimental_compiled_workspace_offsets")
    if feature is None:
        from .verified_workspace_replay import prepare

        placement = prepare(manifest, template=template, job=job, output=output, retained_output=retained_output)
        if placement is not None:
            return placement
        from .recording_retirement import prepare as prepare_recording_retirement

        return prepare_recording_retirement(program, template=template, job=job, output=output,
                                            retained_output=retained_output, manifest=manifest)
    report_path = output / "execution/native_program_metrics.json"
    words = report_path.with_name("NATIVE_STEP_WORDS.bin")
    if not (report_path.is_file() and words.is_file()):
        return None
    failure = read(report_path)
    if not (_failed_offset_installation(failure)
            and words.stat().st_size == 0
            and not any((output / name).exists()
                        for name in ("training_metrics.json", "checkpoints", "adapter"))):
        return None
    supervision = read(job / "supervision.json")
    request = read(job / "request.json")
    if (supervision["returncode"] <= 0 or supervision["safety_event"] is not None
            or supervision["device"] != request["context"]["device"]
            or request["output"] != str(output)
            or failure["prepared_program_worker"]["program"]["template"] != template):
        raise ValueError("Observed workspace retry has a different invocation or unsafe device closure")
    old = _checked(feature["offset_plan"])
    log = pin(job / "runtime.log")
    observed = _placement_input(program, old, log["path"])
    if observed is None:
        return None
    snapshot, failed = observed
    capacities = [size for _, size in snapshot["physical_segments_base_and_per_bank_bytes"]]
    if (capacities == old["segments_per_bank"]
            or (failure["error"] == "offset plan schema mismatch" and len(capacities) == len(old["segments_per_bank"]))):
        return None
    stage = job / "observed-workspace-retry"
    stage.mkdir()
    if len(capacities) != 1 or len(old["segments_per_bank"]) != 1:
        from .segmented_workspace import reproject_original_intervals

        new = reproject_original_intervals(snapshot, failed, old)
        if new is None:
            return None
        checked = _check_placement(snapshot, new, failed)
    elif not _existing_offsets_fit(old, capacities[0]):
        # Repack the exact original allocation and free events against the
        # newly observed capacity. This is a projection, never a device trace.
        snapshot_path = stage / "PROJECTED_OBSERVED_ALLOCATION_LIFETIMES.json"
        save(snapshot_path, snapshot)
        original_failure = Path(old["source_snapshot"]["path"]).with_name("native_program_metrics.json")
        packed = _original_offline_plan(read(original_failure), pin(snapshot_path), stage)
        if packed is None:
            return None
        new, _, _ = packed
        new["source_snapshot"] = old["source_snapshot"]
        checked = _check_placement(snapshot, new, failed)
    elif capacities[0] < old["segments_per_bank"][0]:
        new, checked = rebind_smaller_arena(old, snapshot, failed, capacities[0])
    else:
        new = dict(old, segments_per_bank=capacities)
        checked = _check_placement(snapshot, new, failed)
    target = stage / "OFFSET_PLAN.json"
    save(target, new)
    receipt = stage / "RETRY.json"
    save(receipt, dict(template=template, original_request=pin(job / "request.json"),
        original_supervision=pin(job / "supervision.json"), observed_runtime_log=log,
        failed_execution=dict(pin(report_path), path=str(retained_output / "execution" / report_path.name)),
        empty_observation=dict(pin(words), path=str(retained_output / "execution" / words.name)),
        old_plan=feature["offset_plan"], new_plan=pin(target),
        independent_interval_check=checked))
    return pin(receipt)


def verify_workspace_retry_request(request):
    context = request["context"]
    retry = _checked(context["observed_workspace_retry"])
    previous = _checked(retry["original_request"])
    clean_context = {key: value for key, value in context.items()
                     if key != "observed_workspace_retry"}
    if "prior_metadata_placement" in retry:
        clean_context["observed_workspace_retry"] = retry["prior_metadata_placement"]
    clean_context["log_path"] = previous["context"]["log_path"]
    if dict(request, context=clean_context) != previous:
        raise ValueError("Observed workspace retry changed bindings, inputs or launcher leases")


def bind_observed_workspace_retry(program, template, identity):
    """Apply only the independently checked physical coordinate change."""
    receipt = _checked(identity)
    feature = program["experimental_compiled_workspace_offsets"]
    if receipt["template"] != template or receipt["old_plan"] != feature["offset_plan"]:
        raise ValueError("Observed workspace retry targets a different numerical template")
    failure = _checked(receipt["failed_execution"])
    words = receipt["empty_observation"]
    if (not _failed_offset_installation(failure) or pin(words["path"]) != words
            or Path(words["path"]).stat().st_size):
        raise ValueError("Observed workspace retry must precede every training update")
    log = receipt["observed_runtime_log"]
    if pin(log["path"]) != log:
        raise ValueError("Observed workspace runtime capacity evidence changed")
    supervisor = _checked(receipt["original_supervision"])
    if supervisor["returncode"] <= 0 or supervisor["safety_event"] is not None:
        raise ValueError("Observed workspace retry did not follow safe worker closure")
    old, new = _checked(receipt["old_plan"]), _checked(receipt["new_plan"])
    observed = _placement_input(program, old, log["path"])
    if observed is None:
        raise ValueError("Observed workspace retry lost its measured owning roots")
    snapshot, failed = observed
    capacities = [size for _, size in snapshot["physical_segments_base_and_per_bank_bytes"]]
    if (capacities == old["segments_per_bank"]
            or (failure["error"] == "offset plan schema mismatch" and len(capacities) == len(old["segments_per_bank"]))):
        raise ValueError("Observed workspace retry has no matching change in owning roots")
    if len(capacities) != 1 or len(old["segments_per_bank"]) != 1:
        from .segmented_workspace import reproject_original_intervals

        if new != reproject_original_intervals(snapshot, failed, old):
            raise ValueError("Original segmented workspace rebind did not reproduce")
        checked = _check_placement(snapshot, new, failed)
    elif capacities[0] < old["segments_per_bank"][0] and _existing_offsets_fit(old, capacities[0]):
        original, checked = rebind_smaller_arena(old, snapshot, failed, capacities[0])
        if new != original:
            raise ValueError("Original smaller-arena rebind must preserve every planned address")
    else:
        checked = _check_placement(snapshot, new, failed)
    if (new["source_snapshot"] != old["source_snapshot"] or new["segments_per_bank"] != capacities
            or json.loads(json.dumps(checked)) != receipt["independent_interval_check"]):
        raise ValueError("Retargeted workspace offsets do not reproduce the original interval guards")
    program["experimental_compiled_workspace_offsets"] = dict(feature, offset_plan=receipt["new_plan"])
    program["observed_workspace_retry"] = identity
