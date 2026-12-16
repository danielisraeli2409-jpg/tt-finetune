"""Reprice the existing command placeholder from a closed SDK recording."""

from pathlib import Path

from .memory_policy import (
    SDK_COMMAND_STORAGE_MAX_BYTES, original_workspace_handoff, page_recorded_commands,
    verified_recorded_command_admission,
)
from .structural import pin, read


CONTRACT = "ORIGINAL_RECORDED_COMMAND_RESERVATION_RETRY_V1"
RESERVATION = "command_storage_bound_bytes"


def _checked(item):
    if pin(item["path"]) != item:
        raise ValueError("Recorded command reservation evidence changed")
    return read(item["path"])


def _first_body(policy, failure):
    observed = failure["command_admission"]
    return dict(policy, observed_first_padded_bytes=observed["padded_bytes"], observed_banks=observed["banks"])


def reservation(program, failure, *, previous=None):
    """Price both bodies from the safely closed SDK recording observations."""
    schedule = program["device_schedule"]
    if (program.get("direct_placement_scope") is None or schedule["mode"] != "full_step_resident"
            or program.get("trace_replay") is not False
            or any(key in program for key in ("terminal_evaluation", "evaluation_schedule",
                "checkpoint_schedule", "experimental_compiled_workspace_offsets"))
            or len(schedule["regions"]) != 2 or any(len(regions) != 1 for regions in schedule["regions"].values())
            or failure.get("status") != "PRE_EXECUTION_COMMAND_DECLINED"):
        return None
    observed = verified_recorded_command_admission(failure, program)
    banks = observed["banks"]
    alignment = banks * 4096
    old = program["experimental_owned_forward"][RESERVATION]
    placeholder = (old + alignment - 1) // alignment * alignment
    if observed.get("requested_command_placeholder_global_bytes") != placeholder:
        raise ValueError("Recorded command measurement differs from the original placeholder")
    recorded_bytes = banks * observed["required_per_bank"]
    per_body = (recorded_bytes + alignment - 1) // alignment * alignment
    retained = observed.get("command_bytes_retained_at_seal")
    if previous is None:
        if observed["scope_block"] != "first" or type(retained) is not int or retained or recorded_bytes <= placeholder:
            return None
        first_bytes = recorded_bytes
        pending = per_body * len(schedule["regions"])
    else:
        first_bytes = previous["observed_first_bytes"]
        first_padded = previous["observed_first_padded_bytes"]
        first_reservation = (first_bytes + alignment - 1) // alignment * alignment
        if (observed["scope_block"] == "first" or type(retained) is not int or retained != first_padded
                or previous["revised_bytes"] != old or previous["observed_banks"] != banks
                or old != first_reservation * len(schedule["regions"])):
            return None
        pending = first_reservation + per_body
    exact_retained = retained + observed["padded_bytes"]
    if exact_retained > SDK_COMMAND_STORAGE_MAX_BYTES:
        # This is a command-ownership change. Preserve the original arena
        # reservation and let each recorded region use its actual checks.
        return dict(previous_bytes=old, revised_bytes=old if previous is None else previous["previous_bytes"],
                    execution_mode="bounded_resident_regions", sdk_limit_bytes=SDK_COMMAND_STORAGE_MAX_BYTES,
                    observed_total_command_bytes=exact_retained,
                    largest_recorded_body_bytes=max(recorded_bytes, first_bytes))
    if pending <= placeholder:
        return None
    workspace = observed.get("routed_workspace_at_seal", {})
    reserved = workspace.get("reserved_global_bytes")
    peak = workspace.get("peak_live_routed_workspace_bytes_NOT_total_device_peak")
    if (workspace.get("memory_domain") != "DRAM" or type(reserved) is not int or type(peak) is not int
            or not 0 < peak <= reserved or pending - placeholder > reserved - peak):
        return None
    if previous is not None and pending - placeholder > reserved - previous["first_body_workspace_peak_bytes"]:
        return None
    policy = dict(previous_bytes=old, revised_bytes=pending, observed_first_bytes=first_bytes,
                  first_body_workspace_peak_bytes=peak, observed_workspace_reservation_bytes=reserved)
    if previous is not None:
        policy.update(observed_recurrent_bytes=recorded_bytes, observed_recurrent_workspace_peak_bytes=peak,
                      first_body_workspace_peak_bytes=previous["first_body_workspace_peak_bytes"])
    return policy


def prepare(program, *, template, job, output, retained_output, manifest):
    """Bind the proposal to the exact failed public invocation and lease."""
    report = output / "execution/native_program_metrics.json"
    words = report.with_name("NATIVE_STEP_WORDS.bin")
    actual = output / "PROGRAM.json"
    progress = output / "NATIVE_PROGRESS.jsonl"
    if (not manifest.get("source_free_preparation") or not all(p.is_file() for p in (report, words, actual))
            or words.stat().st_size or (progress.exists() and progress.stat().st_size)
            or any((output / name).exists() for name in ("training_metrics.json", "checkpoints", "adapter"))):
        return None
    request = read(job / "request.json")
    context = request["context"]
    if request["resume"] or request["output"] != str(output):
        return None
    previous_identity = context.get("observed_workspace_retry")
    previous = None
    first_body = None
    if previous_identity is not None:
        previous = _checked(previous_identity)
        if (previous.get("contract") != CONTRACT or previous.get("template") != template
                or "previous_command_retry" in previous):
            return None
        from .interval_workspace import verify_workspace_retry_request

        verify_workspace_retry_request(request)
        first_body = _first_body(previous["policy"], _checked(previous["failed_execution"]))
        program = dict(program, experimental_owned_forward=dict(program["experimental_owned_forward"],
            **{RESERVATION: previous["policy"]["revised_bytes"]}))
    failure = read(report)
    policy = reservation(program, failure, previous=first_body)
    if policy is None:
        return None
    handoff = original_workspace_handoff(failure=failure, report=report, words=words,
        worker_log=pin(job / "runtime.log"), template=template, runtime=manifest["runtime"],
        lane=dict(device=context["device"]))
    if handoff is None:
        return None
    worker = failure["prepared_program_worker"]
    actual_pin = pin(actual)
    leases = worker["inherited_hardware_leases"]
    if (worker["runtime"] != manifest["runtime"]
            or any(worker["program"].get(key) != value for key, value in actual_pin.items())
            or [item["path"] for item in leases] != context["lease_paths"]
            or [item["inherited_fd"] for item in leases] != context["lease_descriptors"]):
        raise ValueError("Recorded command reservation lost its program, runtime or physical lease")
    from .compiler import save

    receipt = job / "RECORDED_COMMAND_RESERVATION.json"
    save(receipt, dict(contract=CONTRACT, template=template, policy=policy,
        original_request=previous["original_request"] if previous is not None else pin(job / "request.json"),
        **({"previous_command_retry": previous_identity, "closed_retry_request": pin(job / "request.json")}
           if previous is not None else {}), original_supervision=handoff["supervision"],
        observed_runtime_log=handoff["worker_log"],
        failed_execution=dict(handoff["report"], path=str(retained_output / report.relative_to(output))),
        empty_observation=dict(handoff["empty_step_words"], path=str(retained_output / words.relative_to(output))),
        failed_program=dict(actual_pin, path=str(retained_output / actual.name))))
    return pin(receipt)


def bind(program, template, identity, fingerprint, *, runtime_contract=None, first_only=False):
    receipt = _checked(identity)
    previous_identity = receipt.get("previous_command_retry")
    previous = None
    if previous_identity is not None:
        if first_only:
            raise ValueError("Recorded command reservation already used both observations")
        request = _checked(receipt["closed_retry_request"])
        if request["context"].get("observed_workspace_retry") != previous_identity:
            raise ValueError("Recorded command reservation lost the first retry's worker request")
        from .interval_workspace import verify_workspace_retry_request

        verify_workspace_retry_request(request)
        previous = bind(program, template, previous_identity, fingerprint,
                        runtime_contract=runtime_contract, first_only=True)
    prepared_sha256 = fingerprint(program)
    if (receipt["contract"] != CONTRACT or receipt["template"] != template
            or receipt["failed_program"]["sha256"] != prepared_sha256
            or pin(receipt["failed_program"]["path"]) != receipt["failed_program"]):
        raise ValueError("Command reservation retry changed the prepared numerical program")
    words = receipt["empty_observation"]
    supervisor = _checked(receipt["original_supervision"])
    log = receipt["observed_runtime_log"]
    if (pin(words["path"]) != words or Path(words["path"]).stat().st_size
            or supervisor["returncode"] != 1 or supervisor["safety_event"] is not None or pin(log["path"]) != log):
        raise ValueError("Command reservation retry requires a safe pre-update terminal recording")
    failure = _checked(receipt["failed_execution"])
    policy = reservation(program, failure, previous=previous)
    if policy is None or policy != receipt["policy"]:
        raise ValueError("Recorded command reservation proposal did not reproduce")
    if policy.get("execution_mode") == "bounded_resident_regions":
        if first_only or runtime_contract is None:
            raise ValueError("SDK command limit requires the exact admitted paged runtime")
        program["device_schedule"] = page_recorded_commands(program,
            largest_recorded_body=policy["largest_recorded_body_bytes"], runtime_contract=runtime_contract)
    program["experimental_owned_forward"][RESERVATION] = policy["revised_bytes"]
    program["recorded_command_reservation_retry"] = identity
    return _first_body(policy, failure)


def before_materialization(program, pressure, runtime_contract):
    """Price complete SDK descriptors together, without a device failure receipt."""
    if (pressure.get("contract") != "UNBOUND_RECORDED_DEMAND_V1" or pressure["physical_admission"]
            or pressure["unsupported"] or pressure["pending_bytes"] != pressure["command_bytes"]
            or "direct_placement_scope" not in program or program.get("trace_replay") is not False
            or program["device_schedule"]["mode"] != "full_step_resident"
            or any(key in program for key in ("terminal_evaluation", "evaluation_schedule",
                                              "checkpoint_schedule", "experimental_compiled_workspace_offsets"))):
        return None
    rows = pressure["commands"]
    if ([r["block"] for r in rows] != pressure["recorded_blocks"]
            or any(len(regions) != 1 for regions in program["device_schedule"]["regions"].values())
            or set(pressure["recorded_blocks"]) != set(program["device_schedule"]["regions"])
            or sum(r["command_bytes"] for r in rows) != pressure["command_bytes"]):
        raise ValueError("Encoded command bodies differ from the device schedule")
    banks = pressure["domains"]["dram"]["banks"]
    unit = banks * 4096
    owner = program["experimental_owned_forward"]
    old = (owner[RESERVATION] + unit - 1) // unit * unit
    new = pressure["command_required_bytes"]
    if (owner["training_steps"] != pressure["steps"] or pressure["command_reserved_bytes"] != old
            or not 0 < pressure["command_bytes"] <= new or new % unit):
        raise ValueError("Changed command pool, placeholder or update scope")
    workspace = pressure["recording"]
    peak = workspace["peak_per_bank"]
    phases = pressure.get("metadata", ())
    if phases and phases[-1].get("shares_recording_arena"):
        last = phases[-1]
        if (last["segments"] != workspace["segments"]
                or last["capacity_per_bank"] != workspace["capacity_per_bank"]
                or last["final_live_per_bank"] or last["requests"] != last["retirements"]
                or any(m["peak_per_bank"] > m["capacity_per_bank"] for m in phases[:-1])):
            raise ValueError("Unconfirmed final metadata arena handoff")
        peak = max(peak, last["peak_per_bank"])
    need = new + peak*banks
    available = old + workspace["capacity_per_bank"]*banks
    if pressure["command_bytes"] > SDK_COMMAND_STORAGE_MAX_BYTES:
        from .memory_policy import IncompatibleCompiledMemoryScope
        if any(r["command_bytes"] > SDK_COMMAND_STORAGE_MAX_BYTES for r in rows):
            return None
        try:
            schedule = page_recorded_commands(program, largest_recorded_body=max(
                r["command_bytes"] for r in rows), runtime_contract=runtime_contract)
        except IncompatibleCompiledMemoryScope:
            return None
        return dict(program, device_schedule=schedule), dict(
            kind="paged_commands", physical_admission=False, recorded_bytes=pressure["command_bytes"])
    if new == old or need > available or (new < old and peak <= workspace["capacity_per_bank"]):
        return None
    # Changing the placeholder changes segment boundaries. These rows
    # never substitute for a fresh allocator pass at the revised capacity.
    return dict(program, experimental_owned_forward=dict(owner, **{RESERVATION: new})), dict(
        kind="command_reprice", physical_admission=False, previous_bytes=old, revised_bytes=new,
        expected_combined_bytes=need, previous_combined_capacity_bytes=available)
