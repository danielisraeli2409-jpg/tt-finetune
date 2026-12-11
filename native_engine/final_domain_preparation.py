"""Bind the original final-domain compile/load-only preparation policy."""

import json
import re

from .preparation_lifetimes import decode_direct_lifetimes, encode_direct_lifetimes, simulate
from .structural import pin, read


MODE = "experimental_final_domain_metadata_preparation"
PROOF = "original_prelaunch_final_domain_preparation"
LIFETIMES = "experimental_compile_load_lifetimes"
OWNERS = "owner_completion_retirement"
COMPACT_EPOCH_DOMAIN = "ORIGINAL_FINAL_DOMAIN_AFTER_COMPACT_EPOCH_PLACEMENT_V1"
DIRECT_NORMAL_L1_DOMAIN = "ORIGINAL_FINAL_DOMAIN_AFTER_DIRECT_NORMAL_L1_PLACEMENT_V1"


def _checked(item):
    if pin(item["path"]) != item:
        raise ValueError("Original final-domain preparation dependency changed")
    return read(item["path"])


def _static_resource(program):
    static = program.get("experimental_private_L1_workspace")
    if (static is None or "experimental_adaptive_L1_workspace" in program
            or "source_resource_report" not in static or "source_program" not in static):
        return None
    resource = static["source_resource_report"]
    report = _checked(resource)
    if report["program"] != static["source_program"]:
        raise ValueError("Original L1 report does not describe its source program")
    source = _checked(static["source_program"])
    if any(program[key] != source[key] for key in
           ("blocks", "modules", "layouts", "variant_schedule", "geometry")):
        return None
    return resource, report


def _original_selection(program, report):
    from .original_steady_owner_lifetimes import candidate

    schedule = program["variant_schedule"]
    active = {"first", *(row["block"] for row in schedule["startup"] + schedule["cycle"])}
    existing = {(row["block"], row["before_event"]) for row in program[OWNERS]["points"]}
    stock = program[LIFETIMES]["owner_policy"]["points"]
    if not any(row["block"] in active and (row["block"], row["before_event"]) not in existing
               for row in stock):
        return None
    explicit = decode_direct_lifetimes(program)
    selected, added = candidate(explicit)
    selected[MODE] = bool(report["private_L1_source_operations"])
    simulation = dict(selected)
    simulation.setdefault("pre_backward_completion_retirement", {"points": []})
    proof = dict(selector=pin(candidate.__code__.co_filename),
                 added=[[row["block"], row["before_event"]] for row in added],
                 previous_order=[[row["block"], row["before_event"]]
                                 for row in program[OWNERS]["points"]],
                 simulations=[simulate(simulation, count) for count in (4, 5, 24, 65)])
    if explicit is not program:
        selected = encode_direct_lifetimes(selected)
    return selected, proof


def _compact_epoch_domain(program):
    from .source_prefix_initialization import EPOCH_CAPACITY_PREFIX_PROOF, epoch_capacity_prefix_dependencies

    adaptive = program.get("experimental_adaptive_L1_workspace")
    if EPOCH_CAPACITY_PREFIX_PROOF not in program or adaptive is None:
        return None
    proof, _ = epoch_capacity_prefix_dependencies(program)
    resource = adaptive["source_resource_report"]
    if (adaptive != {**proof["previous_l1_policy"], **proof["l1_policy"]}
            or resource != proof["l1_policy"]["source_resource_report"]
            or "experimental_epoch_disjoint_reset_targets" not in program):
        raise ValueError("Compact epoch final-domain preparation changed its planned L1 domain")
    return dict(contract=COMPACT_EPOCH_DOMAIN, epoch_prefix=program[EPOCH_CAPACITY_PREFIX_PROOF],
                source_resource=resource)

def _direct_normal_l1_domain(program):
    from tt_finetune.runtime.native_l1_plan import CONTRACT

    adaptive = program.get("experimental_adaptive_L1_workspace", {})
    prefix_item = program.get("original_direct_dense_prefix")
    if (prefix_item is None or adaptive.get("contract") != CONTRACT
            or "experimental_epoch_disjoint_reset_targets" not in program):
        return None
    resource = adaptive["source_resource_report"]
    report = _checked(resource)
    if report["contract"] != CONTRACT or not report.get("normal_L1_source_operations"):
        return None
    prefix = _checked(prefix_item)
    if not prefix["selected"] or not prefix["command_capacity"]["full_command_possible"]:
        return None
    return dict(contract=DIRECT_NORMAL_L1_DOMAIN, epoch_prefix=prefix_item,
                source_resource=resource)


def prepare_prelaunch(program, *, directory):
    """Carry the original 12721/12767 policy when its typed L1 report applies."""
    lifetime = program.get(LIFETIMES, {})
    same_stock = (lifetime.get("contract") == "COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1"
                  and lifetime.get("genuine_CQ_completion_before_release") is True
                  and lifetime.get("initial_snapshot_and_all_opaque_cache_pins_still_owned") is True)
    if (not same_stock or program.get("trace_replay") is not False
            or program.get("all_submit_inputs_MAY_READ_WRITE") is not True
            or program.get("no_physical_alias_or_readonly_credit") is not True
            or program["device_schedule"]["mode"] != "full_step_resident"
            or program.get("initial_optimizer_step", 0) != 0
            or any(key in program for key in (MODE, "geometry_variants", "input_window_variants",
                "source_execution_variants", "terminal_evaluation", "evaluation_schedule",
                "checkpoint_schedule",
                "experimental_compiled_workspace_offsets"))):
        return program
    compact = _compact_epoch_domain(program) or _direct_normal_l1_domain(program)
    if compact is not None:
        # This planner changes the domain after the first compile/load walk.
        # Materialize the original program cache in those final owners before
        # command recording. Leave all numerical instructions and retirements intact.
        path = directory / "ORIGINAL_FINAL_DOMAIN_PREPARATION.json"
        with path.open("x") as stream:
            json.dump(compact, stream, indent=2)
            stream.write("\n")
        return dict(program, **{MODE: True, PROOF: pin(path)})
    if "experimental_epoch_disjoint_reset_targets" in program:
        return program
    resource = _static_resource(program)
    if resource is None:
        return program
    if not __debug__:
        raise RuntimeError("Original final-domain preparation requires Python assertions")
    identity, report = resource
    # Original 12721 promotes the retirement points for both resource scopes.
    # The absence of private L1 operations only disables the second walk.
    result = _original_selection(program, report)
    if result is None:
        return program
    candidate, proof = result
    path = directory / "ORIGINAL_FINAL_DOMAIN_PREPARATION.json"
    with path.open("x") as stream:
        json.dump(dict(proof, source_resource=identity, source_program=report["program"]),
                  stream, indent=2)
        stream.write("\n")
    return dict(candidate, **{PROOF: pin(path)})


def prelaunch_dependencies(program):
    identity = program[PROOF]
    proof = _checked(identity)
    if proof.get("contract") in (COMPACT_EPOCH_DOMAIN, DIRECT_NORMAL_L1_DOMAIN):
        return identity, proof["epoch_prefix"], proof["source_resource"]
    return identity, proof["source_resource"], proof["source_program"], proof["selector"]


def _before_prelaunch(program, proof):
    if proof.get("contract") in (COMPACT_EPOCH_DOMAIN, DIRECT_NORMAL_L1_DOMAIN):
        before = dict(program)
        del before[MODE], before[PROOF]
        return before
    current = {(row["block"], row["before_event"]): row for row in program[OWNERS]["points"]}
    before = dict(program, **{OWNERS: dict(program[OWNERS], points=[
        current[tuple(key)] for key in proof["previous_order"]
    ])})
    del before[MODE], before[PROOF]
    return before


def verify_prelaunch(program):
    identity = program[PROOF]
    proof = _checked(identity)
    before = _before_prelaunch(program, proof)
    if proof.get("contract") in (COMPACT_EPOCH_DOMAIN, DIRECT_NORMAL_L1_DOMAIN):
        if program[MODE] is not True or (_compact_epoch_domain(before)
                                       or _direct_normal_l1_domain(before)) != proof:
            raise ValueError("Original compact epoch final-domain preparation changed")
        return before
    resource = _static_resource(before)
    if resource is None or resource[0] != proof["source_resource"]:
        raise ValueError("Original final-domain resource inputs do not reproduce")
    result = _original_selection(before, resource[1])
    if result is None:
        raise ValueError("Original final-domain preparation no longer applies")
    selected, replay = result
    selector = proof["selector"]
    if (pin(selector["path"]) != selector
            or selector["sha256"] != replay["selector"]["sha256"]):
        raise ValueError("Original final-domain selector changed")
    if (dict(replay, selector=selector, source_resource=resource[0], source_program=resource[1]["program"]) != proof
            or dict(selected, **{PROOF: identity}) != program):
        raise ValueError("Original final-domain preparation or retirement changed")
    return before


def bind_invocation(program):
    """Use 12721 only with the original finite, pre-staged input ABI."""
    if PROOF not in program:
        return program
    incompatible = ("public_input_transport", "checkpoint_schedule",
                    "evaluation_schedule", "terminal_evaluation")
    if not any(key in program for key in incompatible):
        return program
    proof = program[PROOF]
    before = _before_prelaunch(program, _checked(proof))
    before["public_training_contract"] = dict(
        program["public_training_contract"], final_domain_preparation={
            "selected": False,
            "reason": "ORIGINAL_FINAL_DOMAIN_REQUIRES_FINITE_PRESTAGED_INPUTS_WITHOUT_INTERSTEP_IO",
            "original_plan": proof,
        })
    return before


def original_final_domain_preparation(program, failure, *, source_mcast_control=None):
    """Retry only recording failures reached after real compact source staging."""
    phase = failure.get("phase")
    error = failure.get("error")
    if (failure.get("status") != "FAILED"
            or failure.get("device_close_failure_owners_quarantined") is not False
            or not isinstance(phase, str) or not isinstance(error, str)
            or "/mesh_workload.cpp:" not in error
            or "Cannot load new binaries during trace capture" not in error
            or program.get("trace_replay") is not False
            or program.get("device_schedule", {}).get("mode") != "full_step_resident"
            or "experimental_adaptive_L1_workspace" not in program
            or "original_source-prefix_retirement_retry" not in program
            or MODE in program):
        return None
    match = re.fullmatch(r"step_([1-9][0-9]*)_(first|body|cycle_[0-9]+)_([0-9]+)", phase)
    if match is None:
        return None
    _, block, offset = match.groups()
    index = int(offset)
    events = program["blocks"].get(block, ())
    if index >= len(events) or events[index]["kind"] != "submit":
        return None
    event = events[index]
    receipt = dict(
        source=pin(__file__),
        failed_phase=phase,
        original_submit=event,
        policy="ORIGINAL_COMPILE_LOAD_ONLY_WALK_AFTER_FINAL_WORKSPACE_RESERVATION",
        numerical_work_and_recorded_schedule_unchanged=True,
        required_runtime_proof="FINAL_DOMAIN_METADATA_PREPARATION",
    )
    result = dict(program, **{MODE: True})
    if source_mcast_control is not None:
        from .source_mcast_retry import prepare_control

        result, control_proof = prepare_control(result, event, source_mcast_control)
        receipt.update(source_mcast_control=control_proof,
                       workspace_dependencies=control_proof["workspace_dependencies"],
                       numerical_work_and_recorded_schedule_unchanged=False)
    return result, receipt
