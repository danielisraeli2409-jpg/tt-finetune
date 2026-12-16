"""Bind measured capacity to the existing Native schedule selection."""

import json
from hashlib import sha256
from math import prod
from pathlib import Path
import re

from .planning import plan_device_schedule, restore_measured_command_reservation
from .structural import pin, read


# MeshDevice::get/set_trace_buffers_size use uint32_t in the sealed SDK.
SDK_COMMAND_STORAGE_MAX_BYTES = (1 << 32) - 1


class IncompatibleCompiledMemoryScope(RuntimeError):
    """The observed physical budget conflicts with the compiled scope."""

    def __init__(self, message, *, source_request=None, resource_kind=None, evidence=None):
        super().__init__(message)
        self.source_request = source_request
        self.resource_kind = resource_kind
        self.evidence = evidence


class FullResidentMemoryDeclined(RuntimeError):
    """The isolated Full Resident worker drained after a verified preupdate memory decline."""

    def __init__(self, receipt, data_plan):
        super().__init__(receipt["reason"])
        self.receipt = receipt
        self.data_plan = data_plan


def verified_workspace_admission(failure, program):
    """Check the original fit predicate with the selected staged allocator geometry."""
    observed = failure["workspace_admission"]
    banks, free, largest = (observed[key] for key in ("banks", "free_per_bank", "largest_free_per_bank"))
    if (type(banks) is not int or banks <= 0 or type(free) is not int or type(largest) is not int
            or not 0 <= largest <= free):
        raise ValueError("Invalid staged Native workspace allocator geometry")
    owner = program["experimental_owned_forward"]
    reserve = owner["actual_allocator_safety_reserve_bytes"]
    command = owner["command_storage_bound_bytes"]
    cap = program["device_schedule"].get("actual_pre_model_command_reservation_cap_bytes", command)
    command = min(command, cap)
    alignment = banks * 4096
    reserved = (command + alignment - 1) // alignment * alignment
    limit = (reserve + banks - 1) // banks + 4096
    stage = observed.get("stage")
    residual = free
    if stage == "BEFORE_COMMAND_PLACEHOLDER":
        second = observed["second_largest_free_per_bank"]
        if (type(second) is not int or not 0 <= second <= largest
                or largest + second > free or observed.get("command_placeholder_attempted") is not False):
            raise ValueError("Invalid pre-command Native free spans")
        per_bank = reserved // banks
        command_fits = largest >= per_bank
        residual = free - per_bank if command_fits else 0
        upper = (min(residual, largest if second >= per_bank else max(second, largest - per_bank))
                 if command_fits else 0)
        if (observed["command_placeholder_possible"] is not command_fits
                or type(observed["post_command_workspace_upper_bound_per_bank"]) is not int
                or observed["post_command_workspace_upper_bound_per_bank"] != upper):
            raise ValueError("Native pre-command workspace bound changed")
    elif stage == "BEFORE_EAGER_STATE_SNAPSHOTS":
        if (observed.get("command_placeholder_attempted") is not True
                or "eager_snapshot_owners" not in observed):
            raise ValueError("Invalid eager state snapshot admission stage")
        upper = largest
    elif stage == "AFTER_INITIAL_OWNERS_BEFORE_PUBLIC_LOGITS_WORKSPACE":
        from tt_finetune.runtime.public_logits_loss_memory import PublicLogitsLossWorkspace

        loss = program["original_public_logits_workspace_admission"]
        geometry = {name: loss[name] for name in ("batch", "sequence", "vocabulary")}
        workspace = max(0, free - (reserve + banks - 1) // banks) // 4096 * 4096 * banks
        expected = PublicLogitsLossWorkspace(**{
            "batch_size": geometry["batch"], "sequence_length": geometry["sequence"],
            "vocabulary_size": geometry["vocabulary"],
        }).private_loss_plane_reserve_bytes
        if (loss["contract"] != "ORIGINAL_PUBLIC_LOGITS_PRIVATE_WORKSPACE_V1"
                or geometry["batch"] != program["geometry"]["B"]
                or geometry["sequence"] != program["geometry"]["S"]
                or loss["banks"] != banks or observed["scope"] != "full_step_resident"
                or observed.get("command_placeholder_attempted") is not True
                or observed.get("loss_geometry") != geometry
                or observed.get("aggregate_workspace_budget_bytes") != workspace
                or observed.get("required_private_loss_bytes") != expected
                or loss["private_loss_plane_reserve_bytes"] != expected
                or workspace >= expected):
            raise ValueError("Invalid original prelaunch public logits workspace decline")
        upper = 0
    elif stage is None and "eager_snapshot_owners" not in observed:
        upper = largest
    else:
        raise ValueError("Unknown Native workspace admission stage")
    impossible = upper <= limit
    if "eager_snapshot_owners" in observed:
        roots = observed["eager_snapshot_owners"]
        if (owner.get("preallocate_persistent_state_phi_snapshots") is not True
                or not isinstance(roots, list) or not roots
                or any(not isinstance(row, dict) or set(row) != {"label", "address", "per_bank_bytes"}
                       or any(type(value) is not int or value < 0 for value in row.values())
                       or row["per_bank_bytes"] == 0
                       for row in roots)
                or len({(row["address"], row["per_bank_bytes"]) for row in roots}) != len(roots)):
            raise ValueError("Invalid Native eager state snapshot extents")
        spans = [row["per_bank_bytes"] for row in roots]
        impossible = max(spans) > upper or residual - sum(spans) <= limit
    if (observed["contract"] != "ORIGINAL_PRE_EXECUTION_WORKSPACE_ADMISSION_V1"
            or observed["scope"] != program["device_schedule"]["mode"]
            or observed["workspace_allocation_attempted"] is not False
            or observed["numerical_command_recording_started"] is not False
            or type(observed["completed_updates"]) is not int or observed["completed_updates"] != 0
            or failure.get("device_closed") is not True
            or observed["safety_reserve_global_bytes"] != reserve
            or observed["required_strictly_more_than_per_bank"] != limit
            or observed["command_placeholder_bytes"] != reserved
            or not impossible):
        raise ValueError("Native pre-execution workspace decline disagrees with the selected owner")
    return observed


def verified_recorded_command_admission(failure, program):
    """Require an exact SDK rejection before allocating the command buffer."""
    observed = failure["command_admission"]
    keys = ("banks", "unpadded_bytes", "page_bytes", "padded_bytes", "alignment_bytes",
            "required_per_bank", "free_per_bank", "largest_free_per_bank")
    if any(type(observed.get(key)) is not int for key in keys):
        raise ValueError("Invalid recorded command allocator accounting")
    banks, raw, page, padded, alignment, requested, free, largest = (observed[key] for key in keys)
    if not (0 < banks <= 2**32 - 1 and 0 < raw <= SDK_COMMAND_STORAGE_MAX_BYTES
            and 0 < page <= 2**32 - 1 and 0 < alignment <= 2**32 - 1):
        raise ValueError("Invalid original SDK command geometry")
    pages = (raw + page - 1) // page
    pages_per_bank = (pages + banks - 1) // banks
    aligned_page = (page + alignment - 1) // alignment * alignment
    sdk_limit = observed.get("sdk_retained_command_limit_bytes")
    if sdk_limit is None:
        shortage = largest < requested
    else:
        retained = observed.get("command_bytes_retained_at_seal")
        shortage = (sdk_limit == SDK_COMMAND_STORAGE_MAX_BYTES and type(retained) is int
                    and 0 <= retained <= sdk_limit and retained + padded > sdk_limit)
    if (not (padded == pages * page and requested == pages_per_bank * aligned_page
             and 0 <= largest <= free and shortage)
            or observed.get("contract") != "ORIGINAL_RECORDED_COMMAND_DRAM_ADMISSION_V1"
            or observed.get("pool") != "DRAM"
            or observed.get("scope") != program["device_schedule"]["mode"]
            or observed.get("scope") != "full_step_resident"
            or observed.get("scope_block") not in program["device_schedule"]["regions"]
            or observed.get("original_SDK_recording_completed") is not True
            or observed.get("command_allocation_attempted") is not False
            or observed.get("unallocated_command_descriptor_retired") is not True
            or type(observed.get("completed_updates")) is not int
            or observed["completed_updates"] != 0
            or failure.get("device_closed") is not True):
        raise ValueError("Recorded command decision disagrees with the actual scope or live free span")
    return observed


def page_recorded_commands(program, *, largest_recorded_body, runtime_contract):
    """Reschedule a verified direct graph using the original paged executor."""
    from .bind_paged_main_plan13404 import POLICY

    old = program["device_schedule"]
    phase = program["experimental_owned_forward"]["phase_plan"]
    if pin(phase["path"]) != phase:
        raise ValueError("Command paging lost its original phase plan")
    if (runtime_contract.get("runtime") != old["runtime_identity"]
            or "direct_original_paged_fixed_owners_v1" not in runtime_contract.get("runtime_capabilities", ())
            or "experimental_epoch_disjoint_reset_targets" in program
            or any(key in program for key in ("terminal_evaluation", "evaluation_schedule",
                                              "checkpoint_schedule", "experimental_compiled_workspace_offsets"))):
        raise IncompatibleCompiledMemoryScope(
            "This command schedule exceeds the SDK counter and lacks compatible paged ownership")
    schedule = plan_device_schedule(program, read(phase["path"])["phase_partitions"],
        geometry=old["geometry"], runtime_identity=old["runtime_identity"], runtime_contract=runtime_contract,
        policy="bounded", observed_command_bytes=largest_recorded_body)
    schedule.update(command_storage_policy=POLICY, HOST_command_transfer_between_completed_regions=True,
                    no_full_step_autonomy_claim=True)
    return schedule


def _verify_eager_snapshot_observation(capacity, worker_log, program):
    """Match the snapshot pool to the runtime's first observed physical roots."""
    lines = worker_log.read_text().splitlines()
    prefix = "OBSERVED_INITIAL_PACKED_OWNERS "
    records = [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]
    if len(records) != 1:
        raise ValueError("Native eager state snapshot admission lost its initial owner observation")
    from .normalization import DIRECT_PHI_SNAPSHOT_CELLS

    selection = program["experimental_owned_forward"].get(DIRECT_PHI_SNAPSHOT_CELLS)
    roots = {}
    for item in json.loads(records[0]):
        if selection is not None and item["label"] not in selection:
            continue
        keys = ("label", "address", "per_bank_bytes")
        identity = item["address"], item["per_bank_bytes"]
        roots.setdefault(identity, {key: item[key] for key in keys})
    reservation = f'PRE_RESERVED_UNUSED_COMMAND_STORAGE {capacity["command_placeholder_bytes"]} bytes'
    if (list(roots.values()) != capacity["eager_snapshot_owners"]
            or lines.count(reservation) != int(capacity["command_placeholder_attempted"])
            or any(line.startswith("PRE_RESERVED_PHI_SNAPSHOTS ") for line in lines)):
        raise ValueError("Native eager state snapshot receipt disagrees with its actual preparation")


def original_workspace_handoff(*, failure, report, words, worker_log, template, runtime, lane,
                               capacity=None, allow_fragmentation=False):
    """Read an original workspace feasibility decision after the device drains."""
    phase = failure.get("phase", "")
    prelaunch = failure.get("status") == "PRE_EXECUTION_WORKSPACE_DECLINED"
    recorded = failure.get("status") == "PRE_EXECUTION_COMMAND_DECLINED"
    if (failure.get("status") not in ("FAILED", "PRE_EXECUTION_WORKSPACE_DECLINED",
                                     "PRE_EXECUTION_COMMAND_DECLINED")
            or failure.get("worker_status") != "failed"
            or failure.get("device_close_failure_owners_quarantined") is not False
            or not worker_log or Path(words).stat().st_size):
        return None
    if recorded:
        reason = ("original_recorded_command_SDK_scope" if failure["command_admission"].get(
                  "sdk_retained_command_limit_bytes") is not None else "original_recorded_command_DRAM_scope")
    elif prelaunch:
        reason = "original_pre_execution_workspace_admission"
    elif (failure.get("error") == "HOST_PHASE_WORKSPACE_HAS_NO_SAFE_CONTIGUOUS_DEVICE_HEADROOM"
            and phase.startswith("prelaunch_input_staging_")):
        reason = "original_full_step_workspace_guard"
    elif (capacity is not None and capacity["kind"] == "total_capacity"
            and capacity.get("snapshot") is not None):
        reason = "original_workspace_live_generations_exceed_capacity"
    elif (allow_fragmentation and capacity is not None and capacity["kind"] == "fragmentation"
            and capacity.get("snapshot") is not None):
        reason = "original_workspace_exact_recorded_fragmentation"
    else:
        return None
    process_log = Path(worker_log["path"])
    if pin(process_log) != worker_log:
        raise ValueError("Original workspace worker log changed")
    supervision = pin(process_log.with_name("supervision.json"))
    closed = read(supervision["path"])
    executed = failure["prepared_program_worker"]
    if (closed["returncode"] != 1 or closed["safety_event"] is not None
            or closed["device"] != lane["device"]
            or executed["program"]["template"] != template
            or executed["runtime"]["sha256"] != runtime["sha256"]):
        return None
    if pin(template["path"]) != template:
        raise ValueError("Original workspace program changed")
    program = read(template["path"])
    mode = program["device_schedule"]["mode"]
    if (program["trace_replay"] is not False or mode not in ("full_step_resident", "bounded_resident_regions")
            or (reason == "original_full_step_workspace_guard" and mode != "full_step_resident")):
        return None
    if prelaunch or recorded:
        leases = executed["inherited_hardware_leases"]
        if ([item["mode"] for item in leases] != ["READ", "WRITE"]
                or [item["inherited_fd"] for item in leases] != closed["inherited_lease_descriptors"]):
            raise ValueError("Native workspace stage lost its original reset or card lease")
        capacity = (verified_recorded_command_admission(failure, program) if recorded
                    else verified_workspace_admission(failure, program))
        if "eager_snapshot_owners" in capacity:
            _verify_eager_snapshot_observation(capacity, process_log, program)
    return dict(reason=reason, prior_mode=mode, template=template, report=pin(report),
                empty_step_words=pin(words), worker_log=worker_log, supervision=supervision,
                workspace_capacity=capacity, full_step_updates_completed=0,
                alternate_physical_fit_verified=False)


def retire_full_memory_decline(*, job, output, binding, lane, data_plan, loss_only=False,
                               stock_public_loss_only=False):
    """Preserve a clean prelaunch decline before the same Fit can select Layerwise."""
    report = output / "execution" / "native_program_metrics.json"
    words = report.with_name("NATIVE_STEP_WORDS.bin")
    program = output / "PROGRAM.json"
    progress = output / "NATIVE_PROGRESS.jsonl"
    if (not all(path.is_file() for path in (report, words, program))
            or (progress.is_file() and progress.stat().st_size)
            or any((output / name).exists() for name in ("training_metrics.json", "checkpoints", "adapter"))):
        return
    failure = read(report)
    if loss_only and (failure.get("status") != "PRE_EXECUTION_WORKSPACE_DECLINED"
            or failure.get("workspace_admission", {}).get("stage") != "AFTER_INITIAL_OWNERS_BEFORE_PUBLIC_LOGITS_WORKSPACE"):
        return
    if (failure.get("status") not in {"FAILED", "PRE_EXECUTION_WORKSPACE_DECLINED",
                                     "PRE_EXECUTION_COMMAND_DECLINED"}
            or failure.get("device_close_failure_owners_quarantined") is not False):
        return
    request = read(job / "request.json")
    if (request["output"] != str(output) or request["context"]["device"] != lane["device"]
            or request["binding"] != pin(binding.path) or request["resume"]):
        raise ValueError("Original workspace decline differs from the active invocation")
    manifest = binding.manifest
    if manifest.get("execution_scope") != "full_step_resident" or words.stat().st_size:
        return
    capacity = None if loss_only else arena_capacity_receipt(failure)
    if stock_public_loss_only:
        from .original_optimizer_loader import original_scope
        from .stock_metadata_workspace import public_bf16_loss_capacity_pressure

        if capacity is None or capacity.get("snapshot") is None:
            return
        candidate = read(program)
        with original_scope(candidate.get("original_optimizer_resources")):
            if public_bf16_loss_capacity_pressure(candidate, failure, capacity) is None:
                return
    receipt = original_workspace_handoff(failure=failure, report=report, words=words,
        worker_log=pin(job / "runtime.log"), template=manifest["template"],
        runtime=manifest["runtime"], lane=lane, capacity=capacity, allow_fragmentation=True)
    if receipt is None:
        return
    supervision = read(receipt["supervision"]["path"])
    tape = request["inputs"]
    program_pin = pin(program)
    worker = failure["prepared_program_worker"]
    if (supervision["inherited_lease_descriptors"] != request["context"]["lease_descriptors"]
            or pin(tape["path"]) != tape
            or read(tape["path"])["initial_state"]["data_plan"] != data_plan
            or worker["program"]["sha256"] != program_pin["sha256"]):
        raise ValueError("Full Resident memory evidence does not match the leased request and data")
    receipt["failed_program"] = program_pin
    retained = output.with_name(output.name + ".full-resident-workspace-" + job.name)
    if retained.exists():
        raise FileExistsError(f"Full Resident workspace evidence already exists: {retained}")
    output.rename(retained)
    def relocated(previous):
        current = pin(retained / Path(previous["path"]).relative_to(output))
        if previous["sha256"] != current["sha256"]:
            raise ValueError("Full Resident workspace evidence changed during retirement")
        return current

    for key in ("report", "empty_step_words", "failed_program"):
        receipt[key] = relocated(receipt[key])
    if capacity is not None and "snapshot" in capacity:
        capacity["snapshot"] = relocated(capacity["snapshot"])
    receipt.update(data_plan=data_plan, invocation_request=pin(job / "request.json"))
    from tt_finetune.text_data.core import write_json

    write_json(job / "FULL_RESIDENT_WORKSPACE_ADMISSION.json", receipt, overwrite=False)
    raise FullResidentMemoryDeclined(receipt, data_plan)


def select_staged_command_pressure(program, *, scope, runtime, runtime_contract, observation, directory):
    """Apply matching evidence before preparing a device command recording."""
    from .original_staged_command_pressure import PAGED, find

    pressure = find(program, scope=scope, runtime=runtime, runtime_contract=runtime_contract,
                    observation=observation)
    if pressure is not None and PAGED not in runtime_contract.get("runtime_capabilities", ()):
        conflict = Path(directory) / "ORIGINAL_COMMAND_SCOPE_CONFLICT.json"
        conflict.write_text(json.dumps(dict(physical_preflight=observation, observed_full_step_failure=pressure,
            scope=scope, runtime_identity=runtime, verified_paging_available=False,
            optimization=program["original_optimization_composition"]), indent=2) + "\n")
        raise IncompatibleCompiledMemoryScope(
            "The matched full-step command seal exceeded contiguous DRAM and this runtime has no verified paging",
            source_request=pressure.get("source_request"))
    return pressure


def staged_command_scope_cache(destination, *, args, data_plan, lane, runtime):
    # The containing binding directory identifies the exact request and
    # source roster. The horizon and actual prepared frames also bind a seal.
    if (args.runtime_mode != "isolated" or args.max_steps is None or args.auto_tune
            or args.save_strategy != "none" or args.eval_strategy != "none"
            or not data_plan or not lane.get("stable_id")):
        return None
    scope = dict(data_plan=data_plan, steps=args.max_steps, card=lane["stable_id"],
                 runtime=runtime["sha256"])
    key = sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    return Path(destination) / ("staged-command-pressure-" + key + ".json"), scope


def checked_staged_command_scope(evidence, scope):
    """Load a prior fit's bound optimizer result for a fresh allocator check."""
    from .original_staged_command_pressure import _checked

    if evidence["identity"] != scope:
        return None
    conflict = _checked(evidence["conflict"])
    settings = conflict["scope"]
    if (settings["steps"] != scope["steps"] or settings["initial_step"] != 0
            or settings["save_strategy"] != "none" or settings["eval_strategy"] != "none"
            or settings["isolated"] is not True
            or conflict["runtime_identity"]["sha256"] != scope["runtime"]
            or conflict["verified_paging_available"] is not False):
        return None
    optimized = conflict["optimization"]
    output = _checked(_checked(_checked(optimized)["output"])["program"])
    return dict(output, original_optimization_composition=optimized), settings


def runtime_capabilities(manifest, source_sha256):
    """Expose original physical-planning capabilities on verified runtime builds."""
    capabilities = list(manifest.get("runtime_capabilities", ()))
    # The original paged command code is linked into this source manifest. An
    # unreviewed runtime build must declare and verify its own capability.
    if source_sha256 == "96cc905aed4b9b2382d17279d1e26e84c8b102b21d39b2f027143358f51ad84c":
        capabilities.append("original_paged_native_commands_v1")
    if source_sha256 in (
            "edb9d64c65644f2cd4978341ed9706049b56041b3e4076b64fb70ec73f7b82cc",
            "690c96e4c05fa0228864dce275ea2aa83b39a111551b768120c38172d52c9edd"):
        capabilities.append("original_typed_compact_prefix_v3")
    return capabilities


def retained_initial_state_floor(program):
    """Price one initial optimizer root in the original disjoint-reset scope."""
    # The runtime pins initial_cells through staging, then rejects physical
    # overlap with every selected epoch-reset target. Initial lanes themselves
    # may share storage. Take the largest represented root only.
    roots = set(program["experimental_owned_forward"]["optimizer_state_cells"])
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    metadata = {}
    largest = None
    for index, event in enumerate(program["blocks"]["initialization"]):
        outputs = event["outputs"]
        if event["kind"] != "submit" or not roots.intersection(outputs):
            continue
        binary = event["binary_id"]
        module = modules[binary]
        if binary not in metadata:
            identity = module["metadata"]
            if pin(identity["path"]) != identity:
                raise ValueError("Initial optimizer state metadata changed before memory selection")
            metadata[binary] = read(identity["path"])["programs"]
        ports = metadata[binary][event["program"]]["outputs"]
        for port_index, (cell, port) in enumerate(zip(outputs, ports, strict=True)):
            if cell not in roots:
                continue
            desc = port["desc"]
            spec = desc["layout"]["memory_desc"]
            shape = desc.get("shape")
            dtype_size = {"Float32": 4, "BFloat16": 2}.get(spec["data_type"])
            if (dtype_size is None or spec["storage_type"] != "Device"
                    or spec.get("memory_config") != {"tensor_memory_layout": "Interleaved", "buffer_type": "DRAM"}
                    or spec.get("tile_shape") != {"x": 32, "y": 32}
                    or desc.get("mesh_shape") != [1, 1] or desc.get("shard_status") != "Unsharded"
                    or desc.get("local_shape") != shape or not shape or len(shape) != 2
                    or any(type(side) is not int or side <= 0 for side in shape)):
                continue
            size = prod((side + 31) // 32 * 32 for side in shape) * dtype_size
            if largest is None or largest["bytes"] < size:
                if "source_call" in event:
                    provenance = dict(original_initialization_call=event["source_call"])
                else:
                    scope = program.get("direct_placement_scope", {})
                    if cell not in scope.get("optimizer_state_owners", ()):
                        raise ValueError("Initial optimizer root lacks a verified Direct owner")
                    provenance = dict(direct_initialization_output=dict(
                        event=index, binary=binary, program=event["program"], port=port_index))
                largest = dict(bytes=size, cell=cell, shape=shape, dtype=spec["data_type"],
                               metadata=module["metadata"], **provenance)
    return largest


def retained_static_upload_bytes(program):
    """Count distinct initialized DRAM tiles needed by the training bodies."""
    from collections import Counter
    from functools import cache

    bodies = program["blocks"]
    phases = program["direct_physical_boundaries"]["phase_partitions"]
    consumers = {cell for name in phases for op in bodies[name] for cell in op["inputs"]}
    init = bodies["initialization"]
    writers = Counter(cell for op in init for cell in op["outputs"])
    layouts = {entry["label"]: entry for entry in program["layouts"]}
    modules = {entry["image"]["binary_id"]: entry["metadata"] for entry in program["modules"]}
    factories = {op["outputs"][0]: op for op in init
                 if op["kind"] in ("create_owned_host", "create_borrowed_host")
                 and op.get("initializer") is not None and len(op["outputs"]) == 1}

    @cache
    def descriptors(binary):
        identity = modules[binary]
        if pin(identity["path"]) != identity:
            raise ValueError("Static upload layout metadata changed before memory selection")
        return read(identity["path"])["programs"]

    extents = set()
    for op in init:
        if (op["kind"] != "toLayout" or op["retain_option"] != 1
                or len(op["inputs"]) != 1 or len(op["outputs"]) != 1):
            continue
        source, = op["inputs"]
        target, = op["outputs"]
        factory = factories.get(source)
        if factory is None or target not in consumers or writers[target] != 1 or writers[source] != 1:
            continue
        recipe = program["initializers"][factory["initializer"]]
        if recipe["kind"] != "CPU_creator_segment":
            continue
        shape = factory["shape"]
        dtype = {0: "Float32", 2: "BFloat16"}.get(factory["data_type_enum"])
        width = {0: 4, 2: 2}.get(factory["data_type_enum"])
        if (width is None or factory["itemsize"] != width or len(shape) != 2
                or any(side <= 0 or side % 32 for side in shape)
                or factory["stride"] != [shape[1], 1]
                or prod(shape) * width != factory["bytes"] or recipe["bytes"] != factory["bytes"]):
            continue
        layout = layouts[op["layout"]]
        desc = descriptors(layout["binary_id"])[layout["program"]]["inputs"][layout["port"]]["desc"]
        spec = desc["layout"]["memory_desc"]
        if (desc["shape"] != shape or desc["local_shape"] != shape or desc["mesh_shape"] != [1, 1]
                or desc["shard_status"] != "Unsharded" or spec["data_type"] != dtype
                or spec["storage_type"] != "Device" or spec["tile_shape"] != {"x": 32, "y": 32}
                or spec.get("memory_config") != {"tensor_memory_layout": "Interleaved", "buffer_type": "DRAM"}):
            continue
        # Count an initializer range only once, even if more than one upload
        # references it. Command/workspace and evolving optimizer owners are
        # accounted for separately.
        extents.add((recipe["offset"], recipe["offset"] + recipe["bytes"]))
    total = covered_end = 0
    for begin, end in sorted(extents):
        total += max(0, end - max(begin, covered_end))
        covered_end = max(covered_end, end)
    return total


def pre_model_command_capacity(program, observation):
    """Bound the command placeholder before selecting Full-only owners."""
    if observation is None:
        return None
    from .probe import read_allocator_observation

    memory = read_allocator_observation(observation)
    banks = memory["bank_count"]
    owner = program["experimental_owned_forward"]
    reserve = owner["actual_allocator_safety_reserve_bytes"]
    alignment = banks * 4096
    # The runtime requires workspace strictly larger than the per-bank
    # safety reserve plus a 4 KiB page remaining after the command hole.
    minimum_workspace_per_bank = (reserve + banks - 1) // banks + 4096
    aggregate_budget = memory["available_bytes"] - banks * minimum_workspace_per_bank - 1
    span_budget = banks * memory["largest_free_block_bytes"]
    budget = max(0, min(aggregate_budget, span_budget)) // alignment * alignment
    sdk_budget = SDK_COMMAND_STORAGE_MAX_BYTES // alignment * alignment
    command_bytes = owner["command_storage_bound_bytes"]
    aligned = (command_bytes + alignment - 1) // alignment * alignment
    return dict(banks=banks, available_bytes=memory["available_bytes"],
                aligned_command_bytes=aligned, command_budget_bytes=budget,
                sdk_retained_command_limit_bytes=SDK_COMMAND_STORAGE_MAX_BYTES,
                minimum_workspace_per_bank=minimum_workspace_per_bank,
                full_command_possible=aligned <= min(budget, sdk_budget))


def select(program, *, phases, geometry, runtime, runtime_contract, observation, directory,
           recorded_pressure=None, compact_oversized_resets=False, invocation_steps=None):
    """Apply the existing selector to measurements in their actual memory domain."""
    common = dict(geometry=geometry, runtime_identity=runtime, runtime_contract=runtime_contract)
    retained_full = program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
    candidate = dict(program, experimental_owned_forward=dict(program["experimental_owned_forward"]))
    if retained_full is None:
        # The original command matcher needs the complete full-body identity.
        full = plan_device_schedule(program, phases, **common, full_step_available=True, policy="full")
        candidate["device_schedule"] = full
        restore_measured_command_reservation(candidate)
    else:
        from tt_finetune.runtime.native_literal_constants import source_creator_census

        site = retained_full["site"]
        module, = [row for row in program["modules"] if row["image"]["binary_id"] == site["binary"]]
        if (module["image"]["sha256"] != retained_full["image_sha256"]
                or pin(module["image"]["path"])["sha256"] != retained_full["image_sha256"]
                or source_creator_census(program)["unprotected_record_HOST_creation_sites"] != [site]):
            raise ValueError("The original paged recording site changed after lowering")
    owner = candidate["experimental_owned_forward"]
    command_bytes = owner["command_storage_bound_bytes"]
    command_capacity = pre_model_command_capacity(candidate, observation)
    usable_upper_bound = None
    staging = None
    if recorded_pressure is not None and command_capacity is None:
        raise ValueError("Matching staged command pressure requires allocator preflight")
    if command_capacity is not None:
        banks = command_capacity["banks"]
        free = command_capacity["available_bytes"]
        alignment = banks * 4096
        sdk_budget = SDK_COMMAND_STORAGE_MAX_BYTES // alignment * alignment
        usable_upper_bound = min(command_capacity["command_budget_bytes"], sdk_budget)
        epoch_targets = candidate.get("experimental_epoch_disjoint_reset_targets")
        if epoch_targets is not None:
            from .preparation_lifetimes import verify_disjoint_epoch_reset_targets

            # The original runtime creates all first-epoch reset targets from
            # HOST storage. It keeps a reference to each independent backing
            # while it reserves the command placeholder and the DRAM arena.
            # The original compiler identifies their exact interleaved
            # physical extents. Do not charge unknown or potentially aliased
            # owners as if they were independent allocations.
            if not __debug__:
                raise RuntimeError("Original reset-owner proof requires Python assertions")
            proof = verify_disjoint_epoch_reset_targets(candidate)
            pairs = epoch_targets["pairs"]
            reset_bytes = sum(pair["bytes"] for pair in pairs)
            row_major = proof.get("original_row_major_reset_transport", False)
            # The typed producer and runtime require eight banks for row-major
            # whole pages. Tile-only plans retain their original tile alignment.
            if row_major and banks != 8:
                raise ValueError("Original row-major reset plan requires its eight-bank layout")
            bank_alignment = banks * (32 if row_major else 1024)
            if (not pairs or len({pair["first_output"] for pair in pairs}) != len(pairs)
                    or reset_bytes != epoch_targets["predicted_avoided_target_bytes"]
                    or any(pair["bytes"] % bank_alignment for pair in pairs)):
                raise ValueError("Original reset-owner proof changed its physical extent")
            aligned_command = command_capacity["aligned_command_bytes"]
            reserve = owner["actual_allocator_safety_reserve_bytes"]
            initial_state = retained_initial_state_floor(candidate)
            legacy_initialized = initial_state["bytes"] if initial_state else 0
            required = reset_bytes + aligned_command + reserve + legacy_initialized
            from .initialized_dram import (
                retained_capacity_prefix_dram, retained_direct_epoch_dram, retained_stock_streamed_reset_dram,
            )

            initialized = retained_direct_epoch_dram(candidate, banks=banks)
            projected = required
            if initialized is not None:
                projected = (reset_bytes + aligned_command
                             + banks * command_capacity["minimum_workspace_per_bank"] + 1
                             + max(legacy_initialized, initialized["retained_initialized_bytes"]))
            stock = retained_stock_streamed_reset_dram(candidate, banks=banks, steps=invocation_steps)
            prefix = retained_capacity_prefix_dram(candidate, banks=banks)
            projected += prefix
            if stock is not None:
                projected += stock["bytes"]
            staging = dict(
                scope="FULL_STEP_PRELAUNCH_DISJOINT_DRAM_RESET_OWNERS",
                proof=candidate["original_epoch_disjoint_reset_policy_proof"],
                original_producer=proof["planner"], owner_count=len(pairs),
                mandatory_reset_bytes=reset_bytes, aligned_command_bytes=aligned_command,
                retained_initial_optimizer_state=initial_state,
                safety_reserve_bytes=reserve, required_lower_bound_bytes=required,
                pre_model_available_bytes=free, measured_bank_count=banks,
                deficit_bytes=max(0, required - free), other_owners_and_workspaces_counted=False,
                physical_fit_verified=False,
                retained_initial_direct_owners=initialized,
                current_scope_required_bytes=projected,
                current_scope_deficit_bytes=max(0, projected - free),
            )
            if stock is not None:
                staging["retained_stock_streamed_resets"] = stock
            if prefix:
                staging["retained_capacity_prefix_bytes"] = prefix
            if projected > free and compact_oversized_resets and recorded_pressure is None:
                from .source_prefix_initialization import prepare_epoch_capacity_prefix

                compact = prepare_epoch_capacity_prefix(candidate, runtime_contract=runtime_contract,
                    observation=observation, original_capacity=staging, directory=directory)
                if compact is not None:
                    return select(compact, phases=phases, geometry=geometry, runtime=runtime,
                                  runtime_contract=runtime_contract, observation=observation,
                                  directory=directory, invocation_steps=invocation_steps)
            proven_lower_bound = projected if stock is not None or prefix else required
            if proven_lower_bound > free:
                path = Path(directory) / "ORIGINAL_PRELAUNCH_CAPACITY_CONFLICT.json"
                with path.open("x") as stream:
                    json.dump(dict(pre_model_observation=observation, **staging), stream, indent=2)
                    stream.write("\n")
                raise IncompatibleCompiledMemoryScope(
                    f"Original full-step reset and initial state owners, command storage and device reserve require at least "
                    f"{proven_lower_bound:,} bytes with {free:,} bytes available before model staging",
                    resource_kind="capacity", evidence=pin(path))

    # Empty-card capacity is an upper bound, not a proof that tensors,
    # alignment, and retained command buffers coexist after staging.
    pressure = recorded_pressure is not None or (
        command_capacity is not None and not command_capacity["full_command_possible"])
    if pressure or retained_full is not None:
        if "experimental_epoch_disjoint_reset_targets" in program:
            if pressure:
                raise IncompatibleCompiledMemoryScope(
                    "Native memory scope cannot fit its command reservation and requires "
                    "the original full-step epoch-reset ownership", resource_kind="command_storage",
                    evidence=dict(pre_model=observation, command_capacity=command_capacity,
                                  staged_command_pressure=recorded_pressure))
            raise RuntimeError("Original paged recording conflicts with full-step epoch-reset ownership")
        if "original_paged_native_commands_v1" not in (runtime_contract or {}).get("runtime_capabilities", ()):
            from .original_runtime_authority import matches_recorded_paged_runtime

            if not matches_recorded_paged_runtime(program, runtime_contract, retained_full):
                raise RuntimeError("Selected scope requires the verified paged command capability")
        # Original controllers used the phase/instruction contract when actual
        # per-region measurements were unavailable. A failed whole-step seal
        # is not a measurement of the bytes of a newly constructed region.
        comparative_measurement = usable_upper_bound is not None and recorded_pressure is None and retained_full is None
        schedule = plan_device_schedule(program, phases, **common, full_step_available=False,
            observed_command_bytes=command_bytes if comparative_measurement else None,
            largest_free_command_bytes=max(1, usable_upper_bound) if comparative_measurement else None)
        from .bind_paged_main_plan13404 import candidate as bind_original_paging

        if not __debug__:
            raise RuntimeError("Original command paging requires its ownership and inverse assertions")
        result = bind_original_paging(dict(program, device_schedule=schedule), runtime)
        if usable_upper_bound is not None:
            alignment = banks * 4096
            budget = usable_upper_bound // alignment * alignment
            if owner.get("command_storage_bound_bytes", 0) <= 0 or budget <= 0:
                raise RuntimeError("Native paging has no aligned command reservation within the device reserve")
            # Actual command allocations remain checked at each region seal.
            result["device_schedule"]["actual_pre_model_command_reservation_cap_bytes"] = budget
    else:
        # Keep the qualified default contract; physical admission happens at
        # the unchanged runtime checks with the actual staged buffer owners.
        full["policy"] = "auto"
        result = candidate

    review = dict(schema="NATIVE_MEMORY_EXECUTION_SELECTION_V1",
                  mode=result["device_schedule"]["mode"], observed_pre_model=observation,
                  **({"mandatory_prelaunch_dram": staging} if staging is not None else {}),
                  exact_original_staged_pressure=recorded_pressure,
                  pre_model_upper_bound_bytes=usable_upper_bound,
                  pre_model_command_capacity=command_capacity,
                  requested_full_command_reservation_bytes=command_bytes if retained_full is None else None,
                  selected_command_reservation_bytes=min(
                      result["experimental_owned_forward"]["command_storage_bound_bytes"],
                      result["device_schedule"].get("actual_pre_model_command_reservation_cap_bytes", command_bytes)),
                  total_and_contiguous_budget_stage="PRE_MODEL_UPPER_BOUND",
                  physical_fit_verified=False,
                  reason=("original_paged_recorded_Full" if retained_full is not None else
                          "matched_original_full_scope_command_seal_failure" if recorded_pressure else
                          "full_reservation_exceeds_card_bound" if pressure else "guarded_full_preparation"))
    (Path(directory) / "MEMORY_EXECUTION_SELECTION.json").write_text(
        json.dumps(review, indent=2) + "\n")
    return result


def bind_command_reservation(program):
    schedule = program.get("device_schedule", {})
    capacity = schedule.get("actual_pre_model_command_reservation_cap_bytes")
    if capacity is None:
        return program
    if (schedule["mode"] != "bounded_resident_regions"
            or schedule["command_storage_policy"] != "HOST_STAGED_SINGLE_REGION_COMMANDS"
            or type(capacity) is not int or capacity <= 0):
        raise ValueError("Native command cap needs the original paged allocation contract")
    owned = program["experimental_owned_forward"]
    return dict(program, experimental_owned_forward=dict(owned,
        command_storage_bound_bytes=min(capacity, owned["command_storage_bound_bytes"])))


def arena_capacity_receipt(failure):
    """Account for the exact generations still occupying a failed workspace."""
    error = failure.get("error", "")
    if not error.startswith("OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;"):
        return None
    fields = {key: int(value) for key, value in re.findall(r";([a-z_]+)=(\d+)", error)}
    request, free, largest = (fields.get(k) for k in
                               ("requested_aligned_per_bank", "free_per_bank", "largest_free_per_bank"))
    if request is None or free is None or largest is None or not 0 <= largest <= free:
        raise ValueError("Invalid original owned arena failure receipt")
    kind = "total_capacity" if request > free else (
        "fragmentation" if request > largest else "unexplained_placement")
    review = dict(kind=kind, phase=failure.get("phase"), allocator=fields,
                  deficit_per_bank_bytes=max(0, request - free),
                  deficit_all_banks_bytes=max(0, request - free) * fields["banks"])
    authority = failure.get("allocator_failure_snapshot")
    if authority is None:
        return review
    if pin(authority["path"]) != authority:
        raise ValueError("Original workspace generation ledger changed")
    ledger = read(authority["path"])
    domain = ledger.get("memory_domain", "DRAM")
    if domain not in {"DRAM", "L1"} or ledger["reserved_global_bytes"] != fields["reserved_per_bank"] * fields["banks"]:
        raise ValueError("Original workspace failure and snapshot describe different memory pools")
    kinds = ledger["allocation_receipt_kind"]
    live = {}
    missing_bindings = 0
    for values in ledger["allocation_receipts"]:
        row = dict(zip(ledger["allocation_receipt_columns"], values, strict=True))
        generation = row["generation"]
        if row["kind"] == kinds["allocate"]:
            if generation in live:
                raise ValueError("Original workspace generation allocated twice")
            live[generation] = dict(
                generation=generation, segment=row["segment"],
                bytes_per_bank=row["bytes_per_bank"], cells=[],
                allocation_block=row["block"], allocation_event=row["event"],
                allocation_binary=row["binary"])
        elif row["kind"] == kinds["retire"]:
            del live[generation]
        elif row["kind"] == kinds["bind_cell"]:
            if generation in live:
                live[generation]["cells"].append(dict(
                    cell=row["cell"], block=row["block"], event=row["event"], binary=row["binary"]))
            else:
                missing_bindings += 1  # Possibly a non-arena owner. Never credit it here.
    if (sum(owner["bytes_per_bank"] for owner in live.values()) != fields["live_per_bank"]
            or len(live) != fields["live_buffers"]):
        raise ValueError("Original workspace generation ledger disagrees with allocator totals")
    review.update(snapshot=authority, live_generations=sorted(
        live.values(), key=lambda owner: (-owner["bytes_per_bank"], owner["generation"])),
        live_generations_without_cell_binding=sum(not owner["cells"] for owner in live.values()),
        bindings_outside_observed_live_generations=missing_bindings,
        capacity_credit_from_ledger_bytes=0)
    if domain == "L1":
        review["memory_domain"] = domain
    return review


def original_softcap_loss_workspace_pressure(program, failure):
    """Identify one measured full-vocabulary softcap owner in the lodged arena."""
    from tt_finetune.runtime.dense_softcap_attention_memory import LOSS_ROOT_PRESSURE_CONTRACT
    from .original_head_loss_owner import FIELD, MULTIPLE_FIELD, recipe_for_program
    from .ownership import _owned_arena_boundary

    boundary = _owned_arena_boundary(program, failure)
    if (boundary is None or program.get("device_schedule", {}).get("mode") != "full_step_resident"
            or "direct_placement_scope" not in program):
        return None
    block, event = boundary
    geometry = program["geometry"]
    batch, sequence = geometry["B"], geometry["S"]
    rows = batch * sequence
    label = next((row for row in program["ports"] if row["role"] == "labels"), {})
    value_range = label.get("value_range")
    if (label.get("shape") != [batch, sequence] or not value_range or value_range[0] != -100
            or value_range[1] <= 0 or (value_range[1] + 1) % 32 or sequence % 32):
        return None
    vocabulary = value_range[1] + 1
    phases = program["direct_physical_boundaries"]["phase_partitions"][block]
    phase = next((part for part in phases if part["start_event"] <= event < part["end_event_exclusive"]), {})
    if phase.get("phase") != "head_loss_and_top_gradient":
        return None

    submit = program["blocks"][block][event]
    if submit["kind"] != "submit":
        return None
    binary = submit["binary_id"]
    declarations = program.get(MULTIPLE_FIELD, [program.get(FIELD)])
    owner = next((item for item in declarations if item
                  and binary in item.get("binary_ids", [item.get("binary_id")])), None)
    if owner is None:
        return None
    recipe_for_program(dict(program, **{FIELD: owner}))
    module, = [row for row in program["modules"] if row["image"]["binary_id"] == binary]
    image, metadata = (module[key] for key in ("image", "metadata"))
    if pin(image["path"])["sha256"] != image["sha256"] or pin(metadata["path"]) != metadata:
        raise ValueError("Original softcap loss image or metadata changed")
    compiled = read(metadata["path"])["programs"][submit["program"]]

    def is_plane(tensor):
        descriptor = tensor["desc"]
        memory = descriptor["layout"]["memory_desc"]
        return (descriptor["shape"] in ([rows, vocabulary], [batch, sequence, vocabulary])
                and descriptor["shard_status"] == "Unsharded" and memory["data_type"] == "BFloat16"
                and memory["memory_config"] == dict(tensor_memory_layout="Interleaved", buffer_type="DRAM"))

    unary = {op["type"]["type"] for op in compiled["operations"] if op["type_type"] == "EltwiseUnaryOp"
             and is_plane(op["type"]["out"])}
    if "Tanh" not in unary or sum(is_plane(tensor) for tensor in compiled["inputs"]) < 2:
        return None

    capacity = arena_capacity_receipt(failure)
    if (capacity is None or capacity["kind"] not in ("fragmentation", "total_capacity")
            or "snapshot" not in capacity or capacity.get("memory_domain") == "L1"):
        return None
    allocator = capacity["allocator"]
    size, banks = allocator["requested_aligned_per_bank"], allocator["banks"]
    if allocator["requested_global_bytes"] != size * banks or size * banks != rows * vocabulary * 2:
        return None
    ledger = read(capacity["snapshot"]["path"])
    roots = ledger["physical_segments_base_and_per_bank_bytes"]
    usable = [index for index, (_, available) in enumerate(roots) if available >= size]
    if len(usable) != 1:
        return None
    root, = usable
    root_capacity = roots[root][1]
    live = [item for item in capacity["live_generations"] if item["segment"] == root]
    matched = [item for item in live if item["bytes_per_bank"] == size
               and item["allocation_block"] == ledger["allocation_receipt_blocks"][block]
               and phase["start_event"] <= item["allocation_event"] <= event]
    live_bytes = sum(item["bytes_per_bank"] for item in live)
    # An earlier fragmentation observation can fit in the same physical root.
    # Keep the original offset placement path authoritative in that case.
    if live_bytes + size <= root_capacity or not any(
            item["allocation_event"] == event and item["allocation_binary"] == binary for item in matched):
        return None
    return dict(contract=LOSS_ROOT_PRESSURE_CONTRACT, geometry=geometry, vocabulary=vocabulary,
                block=block, event=event, binary_id=binary, image=image, metadata=metadata,
                snapshot=capacity["snapshot"], banks=banks, plane_bytes_per_bank=size,
                root_capacity_bytes_per_bank=root_capacity, live_bytes_per_bank=live_bytes,
                live_loss_planes=len(matched), live_loss_generations=[item["generation"] for item in matched],
                physical_fit_verified=False)


def original_routed_l1_retry(program, capacity, *, attempt, words):
    """Use the existing adaptive L1 owner with the routed demand that it missed."""
    policy = program.get("experimental_adaptive_L1_workspace")
    if (attempt is not None or policy is None or Path(words).stat().st_size
            or capacity.get("memory_domain") != "L1"
            or capacity["kind"] not in {"total_capacity", "fragmentation"}
            or program.get("trace_replay") is not False
            or policy.get("minimum_routed_L1_bytes_per_core") is not None
            or "experimental_zero_request_sharded_small_L1_guards" in program):
        return None
    observed = capacity["allocator"]
    demand = observed["live_per_bank"] + observed["requested_aligned_per_bank"]
    if demand <= 0 or demand % 4096:
        raise ValueError("Routed L1 demand violates the original physical page geometry")
    candidate = dict(program, experimental_adaptive_L1_workspace=dict(
        policy, minimum_routed_L1_bytes_per_core=demand))
    return candidate, dict(source=pin(__file__), workspace_dependencies=[capacity["snapshot"],
        policy["source_resource_report"]], memory_domain="L1", necessary_bytes_per_core=demand,
        original_CB_frontier_and_foreign_owner_checks=True, prior_capacity=capacity["allocator"])


def original_routed_l1_retirement(program, failure, capacity):
    """Apply original completion cuts when routed L1 is held by dead outputs."""
    if (capacity.get("memory_domain") != "L1" or capacity["kind"] != "total_capacity"
            or "experimental_adaptive_L1_workspace" not in program):
        return None
    from .ownership import (
        _owned_arena_boundary, original_dense_retirement_retry, refine_original_dense_retirement,
    )

    boundary = _owned_arena_boundary(program, failure)
    if boundary is None:
        return None
    previous = program.get('original_routed-l1-dense_retirement_retry')
    floor = -1
    if previous is None:
        planned = original_dense_retirement_retry(program, failure)
    else:
        parent = previous['prior_template']
        if pin(parent['path']) != parent:
            raise ValueError('Original routed L1 retirement parent changed')
        planned = refine_original_dense_retirement(read(parent['path']), program, failure,
                                                   tighten_interval=True)
    if planned is None:
        return None
    candidate, proof = planned
    if previous is not None:
        floor = proof['last_completion_before_failure']
    block, event = boundary
    ledger = read(capacity["snapshot"]["path"])
    block_id = ledger["allocation_receipt_blocks"].get(block)
    if block_id is None:
        return None
    labels = program["cell_labels"]
    for cut in candidate["owner_completion_retirement"]["points"]:
        if cut['block'] != block or not floor < cut['before_event'] <= event:
            continue
        before = cut["before_event"]
        keep = set(cut["keep_cells"])
        dead = [
            owner for owner in capacity["live_generations"]
            if owner['allocation_block'] == block_id and floor <= owner['allocation_event'] < before
            and owner["cells"]
            and all(
                alias["block"] == block_id and alias["event"] < before
                and 0 <= alias["cell"] < len(labels)
                and labels[alias["cell"]] not in keep
                and labels[alias["cell"]] in program["blocks"][block][alias["event"]]["outputs"]
                for alias in owner["cells"]
            )
        ]
        dead_bytes = sum(owner["bytes_per_bank"] for owner in dead)
        if dead_bytes >= capacity["deficit_per_bank_bytes"]:
            return candidate, dict(proof, workspace_dependencies=[capacity["snapshot"]],
                memory_domain="L1", original_completion_before_event=before,
                live_generations_outside_original_keep_set=[owner["generation"] for owner in dead],
                dead_owner_bytes_per_core=dead_bytes, physical_capacity_credit_granted=False)
    return None


def paged_execution_receipt(result):
    """Verify completed region dispatch without calling it full Resident."""
    count = result["HOST_hardware_workload_submissions_during_execution"]
    completed = result["terminal_CQ_completions"]
    loads = result["HOST_command_loads_between_completed_regions"]
    allocations = result["HOST_command_allocations_between_regions"]
    retirements = result["HOST_command_retirements_between_regions"]
    if (result["complete_step_one_launch"] is not False
            or result["command_storage_policy"] != "HOST_STAGED_SINGLE_REGION_COMMANDS"
            or result["device_closed"] is not True or not 0 < count == completed == loads
            or not 0 < allocations == retirements <= loads
            or result["no_HOST_numerical_submissions_inside_each_region"] is not True
            or result["HOST_numerical_tensor_allocations_or_retirements_during_execution"] != 0
            or result["all_numerical_tensor_roots_retained_until_terminal_completion"] is not True
            or result["complete_original_forward_loss_backward_remat_clipping_AdamW_graph_executed"] is not True):
        raise ValueError("Original paged Resident execution did not close its physical owners")
    return dict(mode="bounded_resident_regions", region_launches=count, region_completions=completed,
                command_loads=loads, command_allocations=allocations, command_retirements=retirements,
                no_HOST_numerical_submissions_inside_each_region=True,
                numerical_tensors_retained_until_completion=True, full_step_resident=False)
