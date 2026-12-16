"""Prelaunch state transport from original controllers 12842 and 13256."""

from pathlib import Path

from .deferred_phi_reservation import RESERVE_SNAPSHOTS
from .original_frozen_lookup import POLICY as FROZEN_LOOKUP, PROOF as FROZEN_LOOKUP_PROOF
from .structural import pin, read


POLICY = "experimental_bounded_physical_phi_cycles"
SELECTION = "original_prelaunch_bounded_state_transfer"
PAGED_STATE_PAIR = "original_paged_optimizer_state_pair"
# Original 12842 inherits the DRAM-only placement from 12739.environment.
DRAM_PLACEMENT = "best_low"
DIRECT_FIXED_TRANSFER_CAPABILITY = "direct_original_frozen_l1_state_transfer_v1"
DEFERRED_PAIR = "verified_separate_fixed_state_roots"


def _separate_fixed_state(program):
    """A pinned optimizer pair does not depend on sharing the frozen lookup.

    Only the deferred path can bind this contract. Both private state banks
    must be actual initialized optimizer destinations, disjoint from every
    epoch reset. Physical permutation and resource checks remain mandatory.
    """
    from .normalization import direct_packed_phi_snapshot_cells

    schedule = program["device_schedule"]
    owned = program["experimental_owned_forward"]
    variants = program["variant_schedule"]
    epoch = program.get("experimental_epoch_disjoint_reset_targets")
    if (schedule["mode"] != "full_step_resident" or schedule["boundary"] != "none_inside_training"
            or schedule.get("command_storage_policy") is not None or not epoch
            or epoch["contract"] != "WRAPPER_RETAINED_FULL_RESET_SOURCE_DEAD_EPOCH_REUSE_V3"
            or variants["startup"] or len(variants["cycle"]) != 1 or program.get("trace_replay") is not False
            or program.get("initial_optimizer_step", 0) or "direct_placement_scope" not in program
            or owned.get("device_reset_prelude_enabled", True) is not True
            or any(k in program for k in (FROZEN_LOOKUP_PROOF, FROZEN_LOOKUP, "checkpoint_schedule",
                "evaluation_schedule", "terminal_evaluation", "public_input_transport", "geometry_variants",
                "input_window_variants", "source_execution_variants", "experimental_compiled_workspace_offsets"))):
        return None
    pair = direct_packed_phi_snapshot_cells(program)
    initial = program["direct_physical_boundaries"]["initial_optimizer_cell"]
    roots = owned["optimizer_state_cells"]
    if (len(pair) != 2 or pair != owned.get("direct_original_phi_snapshot_cells")
            or len(roots) != 3 or set(roots) != {initial, *pair}):
        return None
    for group in (epoch, program.get("finite_mask_reset_storage", {"pairs": []})):
        if any(set(roots).intersection((r["first_output"], r["cycle_output"])) for r in group["pairs"]):
            raise ValueError("Epoch reset uses a persistent optimizer bank")
    return pair


def select_deferred_state_transfer(program, *, runtime_contract):
    """Rebind already prepared ownership only. No change to numerical modules."""
    if (not __debug__ or POLICY in program or SELECTION in program
            or program["experimental_owned_forward"].get(RESERVE_SNAPSHOTS) is not True
            or DIRECT_FIXED_TRANSFER_CAPABILITY not in runtime_contract.get("runtime_capabilities", ())):
        return None
    pair = _separate_fixed_state(program)
    if pair is None:
        return None
    policy = dict(_authority(), direct_fixed_state_pair=pair, **{DEFERRED_PAIR: True})
    return dict(program, **{POLICY: policy}, experimental_owned_forward=dict(
        program["experimental_owned_forward"], **{RESERVE_SNAPSHOTS: False}))


def _direct_full_step_state(program):
    from .normalization import (
        DIRECT_PHI_SNAPSHOT_CELLS, POSTLINK_PRIVATE_PREFIX, direct_packed_phi_snapshot_cells,
    )

    scope = program.get(POSTLINK_PRIVATE_PREFIX, {})
    snapshot_cells = scope.get("packed_state_reader_snapshot_cells")
    owner = program["experimental_owned_forward"]
    if (not scope.get("original_loss_compaction_ports")
            or not scope.get("original_independent_frozen_input_ports")
            or not snapshot_cells or owner.get(DIRECT_PHI_SNAPSHOT_CELLS) != snapshot_cells):
        return False
    roots = direct_packed_phi_snapshot_cells(program)
    # The immutable normalized parent proves the two private read/write banks.
    # The current optimizer producers and recurrence must still identify them.
    # The existing C++ component rederives and validates the physical cycle
    # before either command stream can execute.
    return (snapshot_cells == roots
            and set(owner["optimizer_state_cells"]) == {
                *roots, program["direct_physical_boundaries"]["initial_optimizer_cell"],
            })


def _full_step_shared_state(program):
    schedule = program["device_schedule"]
    if (schedule["mode"] != "full_step_resident"
            or schedule["boundary"] != "none_inside_training"
            or schedule.get("command_storage_policy") is not None
            or FROZEN_LOOKUP_PROOF not in program):
        return False
    if "direct_placement_scope" in program:
        return _direct_full_step_state(program)
    return len(program["experimental_owned_forward"].get("optimizer_state_cells", ())) == 2

def prepare(program, *, runtime_contract=None):
    """Select the original component for paged or shared full-step plans."""
    owned = program["experimental_owned_forward"]
    variants = program["variant_schedule"]
    paged = program["device_schedule"].get("command_storage_policy") == "HOST_STAGED_SINGLE_REGION_COMMANDS"
    full_step = _full_step_shared_state(program)
    direct = full_step and "direct_placement_scope" in program
    if direct and DIRECT_FIXED_TRANSFER_CAPABILITY not in (runtime_contract or {}).get("runtime_capabilities", ()):
        return program
    if ((not paged and not full_step)
            or program["trace_replay"] is not False or program.get("initial_optimizer_step", 0)
            or not owned.get("optimizer_state_cells")
            or owned.get("device_reset_prelude_enabled", True) is not True
            or variants["startup"] or len(variants["cycle"]) != 1
            or (full_step and any(key in program for key in (
                "checkpoint_schedule", "evaluation_schedule", "terminal_evaluation", "public_input_transport")))
            or any(key in program for key in (
                "source_execution_variants", "geometry_variants", "input_window_variants",
                "experimental_epoch_disjoint_reset_targets", "experimental_compiled_workspace_offsets"))):
        if PAGED_STATE_PAIR in program:
            raise ValueError("Paged optimizer state requires its original bounded transfer")
        return program
    # 13255 composed the same permutation component with the proven shared
    # frozen owner inside full-step Resident. C++ verifies the actual addresses.
    authority = _authority()
    if direct:
        from .normalization import direct_packed_phi_snapshot_cells

        authority["direct_fixed_state_pair"] = direct_packed_phi_snapshot_cells(program)
    candidate = dict(program, **{SELECTION: authority})
    verify_prepared_policy(bind_invocation(candidate))
    return candidate


def _authority():
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    resources = Path(__file__).parent / "resources"
    runtime = NativeRuntimeSource.packaged()
    recorded = read(resources / "original-bounded-state-transfer.json")
    headers = {row["path"]: row for row in runtime.manifest()["files"] if row["root"] == "native_source"}
    authority = dict(recorded)
    for name, item in recorded.items():
        if not isinstance(item, dict):
            continue
        path = item["path"]
        if name in ("planner", "transport"):
            header = headers[path]
            if header["sha256"] != item["sha256"]:
                raise ValueError("Original bounded state-transfer header changed")
            location = runtime._file(header)
        else:
            location = (resources / path).resolve()
            if not location.is_relative_to(resources):
                raise ValueError("Original bounded state-transfer resource escaped its package")
        authority[name] = dict(item, path=str(location))
    return authority


def bind_invocation(program):
    if SELECTION not in program:
        return program
    lifecycle = any(key in program for key in (
        "checkpoint_schedule", "evaluation_schedule", "terminal_evaluation"))
    if _full_step_shared_state(program):
        if lifecycle or program.get("initial_optimizer_step", 0) or "public_input_transport" in program:
            return program
    elif (lifecycle or program["device_schedule"]["mode"] == "full_step_resident"):
        raise ValueError("Original state transfer requires the verified finite owner scope")
    if "experimental_compiled_workspace_offsets" in program:
        _verify_observed_workspace(program)
    return dict(program, **{POLICY: program[SELECTION]}, experimental_owned_forward=dict(
        program["experimental_owned_forward"], **{RESERVE_SNAPSHOTS: False}))


def _verify_observed_workspace(program):
    """Check the original offset proof on this same bounded state-transfer plan."""
    from .optimization_continuity import _checked, _replay_workspace_offsets, _retry_keys
    from .optimization_continuity import verify_retirement_failure_template

    retries = _retry_keys(program)
    schedule = program["device_schedule"]
    if (not retries or not retries[-1].startswith("original_workspace-interval-")
            or schedule["mode"] != "bounded_resident_regions"
            or schedule.get("command_storage_policy") != "HOST_STAGED_SINGLE_REGION_COMMANDS"
            or program.get("trace_replay") is not False):
        raise ValueError("Original paged state transfer needs its own checked finite workspace")
    retry = program[retries[-1]]
    previous = _checked(retry["prior_template"])
    failure = _checked(retry["failed_prelaunch_report"])
    verify_retirement_failure_template(failure, retry["prior_template"])
    words = retry["empty_observation_stream"]
    if pin(words["path"]) != words or Path(words["path"]).stat().st_size:
        raise ValueError("Original bounded workspace placement must precede any updates")
    fields = (SELECTION, "device_schedule", "blocks", "modules", "initializers", "variant_schedule",
              "owner_completion_retirement", "experimental_adaptive_L1_workspace")
    if any(previous.get(name) != program.get(name) for name in fields):
        raise ValueError("Original interval layout belongs to a different bounded owner graph")
    observed = failure["prepared_program_worker"]["program"]
    observed_program = _checked({key: observed[key] for key in ("path", "sha256")})
    if (observed_program.get(POLICY) != program[SELECTION]
            or observed_program["experimental_owned_forward"].get(RESERVE_SNAPSHOTS) is not False
            or observed_program["device_schedule"] != schedule):
        raise ValueError("Original interval layout was observed outside its bounded state-transfer scope")
    if "public_training_contract" in program:
        _verify_workspace_input_owners(program, observed_program)
    _replay_workspace_offsets(previous, program, failure, _checked(retry["pass_receipt"]))


def _verify_workspace_input_owners(program, observed):
    """A fixed placement can only reuse the input owner scope measured on device."""
    policy = program.get("public_input_transport")
    if policy != observed.get("public_input_transport"):
        raise ValueError("Original workspace placement needs its observed input transport")
    if policy is None:
        return
    if policy["contract"] != "BOUNDED_SOURCE_TYPED_INPUT_IO_V1":
        raise ValueError("The paged workspace needs the original typed input transport")
    variants = program["variant_schedule"]
    minimum_slots = 1 + len(variants["startup"]) + len(variants["cycle"])
    slot_limit = max(policy["window_size"], minimum_slots)
    requested, measured = (item["experimental_owned_forward"]["training_steps"]
                           for item in (program, observed))
    if min(requested, slot_limit) != min(measured, slot_limit):
        raise ValueError("Original workspace placement needs the same physical input window width")


def verify_prepared_policy(program):
    """Verify and return the original bounded-transfer dependency closure."""
    policy = program[POLICY]
    forward = program["experimental_owned_forward"]
    if (policy["contract"] != "BOUNDED_L1_EXACT_PHYSICAL_PERMUTATION_V1"
            or policy["source_numerical_operations_RNG_and_parameters_unchanged"] is not True
            or policy["actual_graph_recomputed_and_independently_validated_after_capture"] is not True
            or forward.get(RESERVE_SNAPSHOTS) is not False
            or forward.get("device_reset_prelude_enabled", True) is not True):
        raise ValueError("Original bounded state transfer requires its exact prepared policy")
    if policy.get(DEFERRED_PAIR) is True:
        from .preparation_lifetimes import verify_disjoint_epoch_reset_targets
        pair = _separate_fixed_state(program)
        if not pair or policy != dict(_authority(), direct_fixed_state_pair=pair, **{DEFERRED_PAIR: True}):
            raise ValueError("Deferred transfer lost its independent optimizer-bank proof")
        # Reset and compiler placement proofs refer to the unbound graph,
        # before the two DRAM snapshots are replaced by the L1 permutation.
        parent = dict(program, experimental_owned_forward=dict(forward, **{RESERVE_SNAPSHOTS: True}))
        del parent[POLICY]
        verify_disjoint_epoch_reset_targets(parent)
    elif program["device_schedule"]["mode"] == "full_step_resident":
        if not _full_step_shared_state(program):
            raise ValueError("Original full-step state transfer lost its two-bank owner proof")
        if "direct_placement_scope" in program:
            from .normalization import direct_packed_phi_snapshot_cells

            if policy.get("direct_fixed_state_pair") != direct_packed_phi_snapshot_cells(program):
                raise ValueError("Original full-step state transfer changed its compiled optimizer owner pair")
        if "public_training_contract" in program and FROZEN_LOOKUP not in program:
            raise ValueError("Original full-step state transfer requires the actual shared frozen owner")
    if PAGED_STATE_PAIR in program:
        from .normalization import direct_packed_phi_snapshot_cells
        from .original_direct_paged import BINDING

        schedule = program["device_schedule"]
        pair = program[PAGED_STATE_PAIR]
        if (BINDING not in program or schedule["mode"] != "bounded_resident_regions"
                or schedule.get("command_storage_policy") != "HOST_STAGED_SINGLE_REGION_COMMANDS"
                or not pair or pair != direct_packed_phi_snapshot_cells(program)):
            raise ValueError("Paged optimizer state lost its verified two-bank transfer")
    dependencies = {}
    for name in ("planner", "transport", "physical_component", "actual_graph_HOST_proof"):
        identity = policy[name]
        if pin(identity["path"]) != identity:
            raise ValueError(f"Original bounded state-transfer dependency changed: {name}")
        dependencies[identity["path"]] = identity["sha256"]

    component = Path(policy["physical_component"]["path"])
    result = read(component)
    execution_identity = policy.get("physical_execution")
    if execution_identity is None:
        # Previously sealed programs record this adjacent component receipt.
        execution_identity = pin(component.with_name("EXECUTION.json"))
    if pin(execution_identity["path"]) != execution_identity:
        raise ValueError("Original bounded state-transfer execution receipt changed")
    execution = read(execution_identity["path"])
    if (result["status"] != "BOUNDED_PHYSICAL_PHI_CYCLES_RAW_WORDS_PADDING_AND_EPOCH_PASS"
            or result["device_closed"] is not True
            or result["foreign_DRAM_holder_preserved"] is not True
            or result["foreign_L1_holder_preserved"] is not True
            or result["epoch_state_not_mutated"] is not True
            or len(result["cases"]) != 30 or result["DRAM_snapshot_bytes"] != 0
            or execution["observed"]["exit_code"] != 0
            or execution["observed"]["safety_event"] is not None
            or execution["source_runtime_inputs_unchanged"] is not True):
        raise ValueError("Original bounded state-transfer physical proof failed")

    host = read(policy["actual_graph_HOST_proof"]["path"])
    if (host["status"] != "ACTUAL_CPP_CAPTURED_PHI_GRAPH_INDEPENDENT_PROOF_PASS"
            or len(host["negative_cases"]) != 8):
        raise ValueError("Original bounded state-transfer graph proof failed")
    dependencies[execution_identity["path"]] = execution_identity["sha256"]
    return dependencies
