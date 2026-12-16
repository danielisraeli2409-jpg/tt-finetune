"""Bind the original typed interface-debt owner scheduler to a prepared plan."""

from copy import deepcopy
import json
import re

from .liveness import backward
from .ownership import _owned_arena_boundary, original_capacity_dependency_retirement_retry
from .preparation_lifetimes import simulate, suffix_keeps, verify_disjoint_epoch_reset_targets
from .structural import pin, read

STREAMED_BOUNDARIES = {
    "initialization_generation_complete",
    "streamed_source_owner_transition",
    "original_optimizer_phase_boundary",
}
STOCK_LIFETIMES = "experimental_compile_load_lifetimes"
EARLY_RETIREMENT = "original_prelink_resource_retirement"
EARLY_STOCK = "original_prelink_resource_retirement_stock_binding"


def _same_retirement_selection(expected, replayed):
    """Accept relocation of the same pinned original selector implementation."""
    selector = expected["selector"]
    if pin(selector["path"]) != selector:
        raise ValueError("Original resource retirement selector changed")
    if replayed["selector"]["sha256"] != selector["sha256"]:
        return False
    return (json.dumps(expected, sort_keys=True)
            == json.dumps(dict(replayed, selector=selector), sort_keys=True))


def plan(program, *, allocator_preflight, bind_stock=False):
    """Replay original 1678/2826 on a literal analysis view of the Native plan."""
    if pin(allocator_preflight["path"]) != allocator_preflight:
        raise ValueError("Allocator observation changed")
    preflight = read(allocator_preflight["path"])
    observation = preflight["actual_allocator_observation"]
    available = observation["available_bytes"]
    if (preflight["status"] != "FRESH_SELECTED_DEVICE_ALLOCATOR_OBSERVATION"
            or preflight["device_closed"] is not True
            or not 0 < available <= observation["total_bytes"]):
        raise ValueError("Original retirement requires measured allocator capacity")
    dense_identity = program.get("original_direct_dense_prefix")
    if dense_identity is not None:
        if pin(dense_identity["path"]) != dense_identity:
            raise ValueError("Original dense prefix resource receipt changed")
        if read(dense_identity["path"])["observation"] != allocator_preflight:
            raise ValueError("Original dense prefix and retirement use different allocator capacity")
    result = _plan(program, available)
    if result is None:
        result = _plan_direct_ordinal_dense_retirement(program, available)
    if result is None:
        result = _plan_direct_dense_retirement(program, available)
    if result is None:
        # Keep the original composed owners when a specialized policy has
        # already proved them. Module dependencies supply the general case.
        result = _plan(program, available, module_dependency_only=True)
    if result is None:
        return None
    candidate, proof = result
    if ("direct_placement_scope" in candidate
            and candidate.get("experimental_epoch_disjoint_reset_targets", {}).get("contract")
                == "WRAPPER_RETAINED_FULL_RESET_SOURCE_DEAD_EPOCH_REUSE_V3"):
        from .normalization import has_original_packed_state_reader
        from .ownership import original_pressure_retirement_retry

        # The original packed-state route composed reset reuse with cuts for
        # still-live recording owners. Reset reuse by itself does not bound
        # the working set owned by the recurring command recorder.
        if has_original_packed_state_reader(candidate):
            pressure = original_pressure_retirement_retry(candidate)
            if pressure is not None:
                candidate, selected_pressure = pressure
                verify_disjoint_epoch_reset_targets(candidate)
                dependencies = proof.get("compiler_retirement_dependencies", ())
                proof = dict(proof, original_packed_state_pressure_cuts=selected_pressure,
                             compiler_retirement_dependencies=[*dependencies, selected_pressure["source"]])
    from .source_prefix_initialization import SOURCE_PREFIX_PROOF

    requires_stock = SOURCE_PREFIX_PROOF in candidate
    if (requires_stock or bind_stock) and "direct_placement_scope" not in candidate:
        candidate, stock = _carry_recorded_owners_into_stock_preparation(
            candidate, required=requires_stock,
        )
        if stock is not None:
            proof["stock_preparation"] = stock
    return candidate, dict(proof, allocator_preflight=allocator_preflight)


def _carry_recorded_owners_into_stock_preparation(program, *, required=True):
    """Expose the original selected table through the existing stock runtime ABI."""
    if not __debug__:
        raise RuntimeError("Original stock ownership verification requires Python assertions")
    cycle, = program["variant_schedule"]["cycle"]
    lifetime = program[STOCK_LIFETIMES]
    if (lifetime.get("synchronized_warm_forward_completion_lifetimes")
            or lifetime["first_completion_keep_cells"] != program["completion_keep_cells"]["first"]
            or lifetime["variant_completion_keep_cells"] != {cycle["block"]: cycle["completion_keep_cells"]}):
        if not required:
            return program, None
        raise ValueError("Original recorded cut table needs the same stock end-of-step keeps")
    active = {"first", cycle["block"]}
    recorded = {(p["block"], p["before_event"]): p
                for p in program["owner_completion_retirement"]["points"] if p["block"] in active}
    stock_only = []
    for point in lifetime["owner_policy"]["points"]:
        selected = recorded.get((point["block"], point["before_event"]))
        if selected is None:
            # Bounded initialization and any remaining packed-state module
            # completions keep their existing preparation-only boundaries.
            stock_only.append(point)
        elif not set(point["keep_cells"]).issubset(selected["keep_cells"]):
            if not required:
                return program, None
            raise ValueError("Original recorded cut would remove a stock preparation owner")
    points = sorted([*recorded.values(), *stock_only], key=lambda row: (row["block"], row["before_event"]))
    policy = dict(lifetime["owner_policy"], points=points)
    simulations = [simulate(dict(program, owner_completion_retirement=policy), count)
                   for count in (5, 24)]
    candidate = dict(program, **{STOCK_LIFETIMES: dict(lifetime, owner_policy=policy)})
    return candidate, dict(recorded_points=len(recorded), preparation_only_points=len(stock_only),
                           source_dependency_simulations=simulations)


def prepare_before_linking(program, *, execution, runtime, runtime_contract, directory,
                           allocator_preflight=None):
    """Select original cuts and return the capacity observed under this lease."""
    from .adjacent_backward_reuse import eligible
    from .original_runtime_authority import matches_retained_preparation_runtime
    from .preparation_lifetimes import prepare
    from .source_prefix_initialization import SOURCE_PREFIX_AUTHORITY

    # Use the original qualified adjacent producer/consumer family and runtime.
    # Other graphs retain their existing preparation policy.
    if (eligible(program) is None
            or not matches_retained_preparation_runtime(
                program, runtime_contract, read(SOURCE_PREFIX_AUTHORITY)["qualified_runtime_source_manifest_sha256"])
            or program["owner_completion_retirement"]["points"]):
        return program, allocator_preflight
    directory.mkdir()
    analysis = prepare(program, directory=directory)
    if _retirement_inputs(analysis) is None:
        return program, allocator_preflight
    if allocator_preflight is None:
        from .probe import observe_for_fit

        allocator_preflight = observe_for_fit(**execution, runtime=runtime,
                                             directory=directory / "original-allocator-preflight")
    observation = allocator_preflight
    selected = plan(analysis, allocator_preflight=observation)
    if selected is None:
        return program, observation
    candidate, selection = selected
    receipt = directory / "ORIGINAL_PRELINK_RESOURCE_RETIREMENT.json"
    with receipt.open("x") as stream:
        json.dump(dict(previous_owners=program["owner_completion_retirement"],
                       had_pre_backward_policy="pre_backward_completion_retirement" in program,
                       selection=selection), stream, indent=2)
        stream.write("\n")
    return dict(program, owner_completion_retirement=candidate["owner_completion_retirement"],
                pre_backward_completion_retirement=candidate["pre_backward_completion_retirement"],
                **{EARLY_RETIREMENT: pin(receipt)}), observation


def verify_before_linking(program):
    """Recompute the early selection from its sealed input and real receipt."""
    from tempfile import TemporaryDirectory
    from .preparation_lifetimes import prepare

    identity, observation, _, _ = prelaunch_dependencies(program, key=EARLY_RETIREMENT)
    receipt = read(identity["path"])
    before = dict(program, owner_completion_retirement=receipt["previous_owners"])
    del before[EARLY_RETIREMENT]
    if not receipt["had_pre_backward_policy"]:
        before.pop("pre_backward_completion_retirement")
    with TemporaryDirectory(prefix="native-original-prelink-verify-") as directory:
        selected = plan(prepare(before, directory=directory), allocator_preflight=observation)
    if selected is None:
        raise ValueError("Original early resource retirement no longer applies")
    result, proof = selected
    if (not _same_retirement_selection(receipt["selection"], proof)
            or result["owner_completion_retirement"] != program["owner_completion_retirement"]
            or result["pre_backward_completion_retirement"] != program["pre_backward_completion_retirement"]):
        raise ValueError("Original early resource retirement did not reproduce")


def bind_early_stock_preparation(program, *, directory):
    candidate, proof = _carry_recorded_owners_into_stock_preparation(program)
    receipt = directory / "ORIGINAL_PRELINK_STOCK_PREPARATION.json"
    with receipt.open("x") as stream:
        json.dump(dict(previous_points=program[STOCK_LIFETIMES]["owner_policy"]["points"],
                       proof=proof), stream, indent=2)
        stream.write("\n")
    return dict(candidate, **{EARLY_STOCK: pin(receipt)})


def verify_early_stock_preparation(program):
    identity = program[EARLY_STOCK]
    if pin(identity["path"]) != identity:
        raise ValueError("Original stock preparation binding changed")
    receipt = read(identity["path"])
    lifetime = program[STOCK_LIFETIMES]
    before = dict(program, **{STOCK_LIFETIMES: dict(lifetime, owner_policy=dict(
        lifetime["owner_policy"], points=receipt["previous_points"]))})
    del before[EARLY_STOCK]
    candidate, proof = _carry_recorded_owners_into_stock_preparation(before)
    if dict(candidate, **{EARLY_STOCK: identity}) != program or proof != receipt["proof"]:
        raise ValueError("Original pre-link cuts did not reproduce the stock binding")
    return before


def prepare_for_fit(program, *, execution, runtime, directory, allocator_preflight=None):
    if (_retirement_inputs(program) is None and _direct_ordinal_dense_inputs(program) is None
            and _direct_dense_retirement_body(program) is None
            and _retirement_inputs(program, module_dependency_only=True) is None):
        return program

    if allocator_preflight is None:
        from .probe import observe_for_fit

        allocator_preflight = observe_for_fit(**execution, runtime=runtime,
                                              directory=directory / "original-allocator-preflight")
    selected = plan(program, allocator_preflight=allocator_preflight, bind_stock=True)
    if selected is None:
        return program
    result, proof = selected
    receipt = directory / "ORIGINAL_RESOURCE_RETIREMENT.json"
    review = dict(previous_owners=program["owner_completion_retirement"],
                  had_pre_backward_policy="pre_backward_completion_retirement" in program,
                  selection=proof)
    if "stock_preparation" in proof:
        review["previous_stock_points"] = program[STOCK_LIFETIMES]["owner_policy"]["points"]
    with receipt.open("x") as stream:
        json.dump(review, stream, indent=2)
        stream.write("\n")
    result["original_prelaunch_resource_retirement"] = pin(receipt)
    return result


def prelaunch_dependencies(program, *, key="original_prelaunch_resource_retirement"):
    identity = program[key]
    if pin(identity["path"]) != identity:
        raise ValueError("Original prelaunch retirement proof changed")
    receipt = read(identity["path"])
    proof = receipt["selection"]
    measurement = proof["allocator_preflight"]
    if pin(measurement["path"]) != measurement:
        raise ValueError("Original prelaunch allocator observation changed")
    return (identity, measurement, read(measurement["path"])["request"], proof["selector"],
            *proof.get("compiler_retirement_dependencies", ()))


def verify_prelaunch_retirement(program):
    identity, observation, *_ = prelaunch_dependencies(program)
    receipt = read(identity["path"])
    before = dict(program, owner_completion_retirement=receipt["previous_owners"])
    del before["original_prelaunch_resource_retirement"]
    if "previous_stock_points" in receipt:
        lifetime = before[STOCK_LIFETIMES]
        before[STOCK_LIFETIMES] = dict(lifetime, owner_policy=dict(
            lifetime["owner_policy"], points=receipt["previous_stock_points"]))
    if not receipt["had_pre_backward_policy"]:
        before.pop("pre_backward_completion_retirement")
    result = plan(before, allocator_preflight=observation, bind_stock="previous_stock_points" in receipt)
    if result is None:
        raise ValueError("Original prelaunch retirement no longer selects this program")
    selected, proof = result
    if (not _same_retirement_selection(receipt["selection"], proof)
            or dict(selected, original_prelaunch_resource_retirement=identity) != program):
        raise ValueError("Original prelaunch retirement did not reproduce its selected owners")
    return before


def original_interface_retirement_retry(program, failure):
    """Select the original typed cuts after a measured deferred-phi arena shortfall."""
    from .deferred_phi_reservation import (
        RESERVE_SNAPSHOTS, RETAINED_STATE_TRANSFER,
        uses_original_deferred_phi, verify_original_state_transfer,
    )

    owned = program.get("experimental_owned_forward", {})
    if RETAINED_STATE_TRANSFER in program:
        # The retained original uses the runtime's false default. Verify its
        # exact proof on the unplaced plan before using the same selector.
        if RESERVE_SNAPSHOTS in owned:
            return None
        verify_original_state_transfer(program)
    elif not uses_original_deferred_phi(program) or owned.get(RESERVE_SNAPSHOTS) is not False:
        return None
    live_owners = original_capacity_dependency_retirement_retry(program, failure)
    if live_owners is None:
        return None
    _, observed = live_owners
    snapshot = failure["allocator_failure_snapshot"]
    arena = read(snapshot["path"])["reserved_global_bytes"]
    block, failed_event = _owned_arena_boundary(program, failure)
    bank_sizes = {key: int(value) for key, value in re.findall(r";([a-z_]+)=(\d+)", failure["error"])}
    if arena != bank_sizes["banks"] * bank_sizes["reserved_per_bank"]:
        raise ValueError("Measured interface retirement has a different reserved arena")
    selected = _plan(program, arena)
    if selected is None:
        return None
    candidate, proof = selected
    prior = {(p["block"], p["before_event"]) for p in program["owner_completion_retirement"]["points"]}
    preceding = [p["before_event"] for p in candidate["owner_completion_retirement"]["points"]
                 if p["block"] == block and p["before_event"] <= failed_event
                 and (block, p["before_event"]) not in prior]
    if not preceding:
        return None
    return candidate, dict(
        proof, source=pin(__file__), phase=failure["phase"], measured_arena_bytes=arena,
        route_retirement_observation=observed, preceding_completion_points=preceding,
        workspace_dependencies=[snapshot, observed["source"], proof["selector"]],
    )


def _direct_ordinal_dense_inputs(program):
    """Return the actual ranked probability owner and inputs of a fixed Direct body."""
    from tt_finetune.runtime.native_ordinal_inputs import DIRECT_INPUTS, direct_ordinal_sites

    schedule = program["variant_schedule"]
    identity = program.get("ordinal_inputs")
    produced = program.get("experimental_device_original_ordinal_rng")
    if ("direct_placement_scope" not in program
            or program["device_schedule"]["mode"] != "full_step_resident"
            or identity is None or produced is None or schedule["startup"] or len(schedule["cycle"]) != 1
            or program.get("owner_completion_retirement", {}).get("points")
            or program.get("pre_backward_completion_retirement", {}).get("points")
            or any(key in program for key in ("optimizer_data_inputs", "resume_identity",
                                               "heldout_macros", "terminal_evaluation", "evaluation_schedule",
                                               "checkpoint_schedule", "geometry_variants",
                                               "input_window_variants", "source_execution_variants"))):
        return None
    if pin(identity["path"]) != identity:
        raise ValueError("Original Direct ordinal input owner changed")
    document = read(identity["path"])
    if document["schema"] != DIRECT_INPUTS or document["geometry"] != program["geometry"]:
        return None
    sites = direct_ordinal_sites(document["controller"], document["geometry"])
    probability = {role for role, site in sites.items()
                   if site["semantic"] == "ATTENTION_PROBABILITY_MT_STATE_PAGES"}
    if not probability:
        return None
    block = schedule["cycle"][0]["block"]
    bodies = produced["body_ports"]
    if set(bodies) != {"first", block} or any(
            len(rows) != len(sites)
            or {row["input_role"] for row in rows} != sites.keys()
            or {row["input_role"] for row in rows
                if row["semantic"] == "ATTENTION_PROBABILITY_MT_STATE_PAGES"} != probability
            for rows in bodies.values()):
        raise ValueError("Original Direct ordinal device producer changed its dense input roster")
    return block, identity


def _plan_direct_ordinal_dense_retirement(program, available):
    from .original_resource_retirement import select_resource_retirement
    from .ownership import original_dense_retirement_at_boundary
    from .planning import verify_direct_placement

    selected = _direct_ordinal_dense_inputs(program)
    if selected is None:
        return None
    block, ordinal = selected
    phase = program["experimental_owned_forward"]["phase_plan"]
    if pin(phase["path"]) != phase:
        raise ValueError("Original Direct ordinal phase plan changed")
    phases = read(phase["path"])["phase_partitions"]
    verify_direct_placement(program, phases, {name: program["blocks"][name] for name in phases})
    head, = [row for row in phases[block] if row["phase"] == "head_loss_and_top_gradient"]
    boundary = block, head["start_event"]
    if not boundary[1]:
        return None
    for module in program["modules"]:
        metadata = module["metadata"]
        if pin(metadata["path"]) != metadata:
            raise ValueError("Original Direct ordinal resource metadata changed")
    # Use the existing resource estimate to identify pressure before the
    # original head/loss boundary. It may only request earlier retirement.
    _, cuts, resource = select_resource_retirement(program, {}, available)
    if boundary not in cuts:
        return None
    planned = original_dense_retirement_at_boundary(program, boundary)
    if planned is None:
        return None
    candidate, dense = planned
    regions = dense["original_owner_selection"]["actual_regions"]
    namespaces = [[owner["namespace"] for owner in row["owner_regions"]] for row in regions]
    if (len(namespaces) != 2 or not namespaces[0] or namespaces[0] != namespaces[1]
            or any(not any(point["block"] == row["block"]
                           for point in candidate["owner_completion_retirement"]["points"])
                   for row in regions)):
        return None
    from . import modular_phase_resource_geometry_001

    return candidate, dict(dense, selector=dense["source"], typed_resource_selection=resource,
                           loss_boundary=list(boundary),
                           compiler_retirement_dependencies=[phase, ordinal,
                               pin(modular_phase_resource_geometry_001.__file__)])


def _direct_dense_retirement_body(program):
    """Distinguish direct dense constructors from repeated destination results."""
    schedule = program["variant_schedule"]
    epoch = program.get("experimental_epoch_disjoint_reset_targets")
    if ("direct_placement_scope" not in program
            or program["device_schedule"]["mode"] != "full_step_resident"
            or program["trace_replay"] is not False
            or program["all_submit_inputs_MAY_READ_WRITE"] is not True
            or program["no_physical_alias_or_readonly_credit"] is not True
            or schedule["retention"] != "COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT"
            or schedule["startup"] or len(schedule["cycle"]) != 1
            or program.get("owner_completion_retirement", {}).get("points")
            or program.get("pre_backward_completion_retirement", {}).get("points")
            or any(key in program for key in (
                "evaluation_schedule", "terminal_evaluation", "checkpoint_schedule",
                "geometry_variants", "input_window_variants", "source_execution_variants",
                "experimental_compiled_workspace_offsets",
            ))
            or (epoch is not None and (
                epoch["contract"] != "WRAPPER_RETAINED_FULL_RESET_SOURCE_DEAD_EPOCH_REUSE_V3"
                or epoch.get("original_row_major_reset_transport")
                or program.get("experimental_compact_source_identity_resets") is not True
                or program.get("experimental_compact_padded_identity_resets") is not True
                or "original_epoch_disjoint_reset_policy_proof" not in program))
            or not any(row["kind"] == "source_defined_dense_identity_v1"
                       for row in program["initializers"].values())):
        return None
    block = schedule["cycle"][0]["block"]
    repeated = [any(event["kind"] == "submit" and len(set(event["outputs"])) < len(event["outputs"])
                    for event in program["blocks"][body]) for body in ("first", block)]
    if epoch is None:
        if all(repeated):
            return block, True
        if any(repeated):
            return None
    # A verified dense V3 policy already supplies concrete constructor owners.
    # Repeated result labels do not replace that owner authority.
    bodies = (("first", program["completion_indices"]["first"]),
              (block, schedule["cycle"][0]["completion_index"]))
    if all(any("initializer" in event
               and program["initializers"][event["initializer"]]["kind"] == "source_defined_dense_identity_v1"
               for event in program["blocks"][body][:completion]) for body, completion in bodies):
        return block, False
    return None


def _plan_direct_dense_retirement(program, available):
    """Use original typed pressure to select the existing bounded dense owner policy."""
    from . import modular_phase_resource_geometry_001
    from .original_resource_retirement import select_resource_retirement
    from .ownership import original_dense_retirement_at_boundary
    from .planning import verify_direct_placement

    selected = _direct_dense_retirement_body(program)
    if selected is None:
        return None
    block, repeated = selected
    epoch = program.get("experimental_epoch_disjoint_reset_targets")
    epoch_dependencies = []
    review = None
    if epoch is not None:
        # V3 owns independent pre-staged reset targets. Verify its complete
        # physical-owner proof before composing the original temporary cuts.
        review = verify_disjoint_epoch_reset_targets(program)
        epoch_dependencies.extend((program["original_epoch_disjoint_reset_policy_proof"], review["planner"]))
    phase = program["experimental_owned_forward"]["phase_plan"]
    if pin(phase["path"]) != phase:
        raise ValueError("Original Direct dense phase plan changed")
    phases = read(phase["path"])["phase_partitions"]
    verify_direct_placement(program, phases, {name: program["blocks"][name] for name in phases})
    backward_parts = [row for row in phases[block] if row["phase"] == "backward_with_rematerialization"]
    if len(backward_parts) != 1:
        return None
    start = backward_parts[0]["start_event"]
    end = backward_parts[0]["end_event_exclusive"]
    scalar = program["scalar_module"]["definition"]["reusable_variant"]
    dependencies = [scalar["metadata"], *(module["metadata"] for module in program["modules"])]
    checked = {}
    for identity in dependencies:
        path = identity["path"]
        if path not in checked:
            checked[path] = pin(path)
        if checked[path] != identity:
            raise ValueError("Original Direct dense resource metadata changed")
    resource_points, cuts, resource = select_resource_retirement(program, {}, available)
    eligible_cuts = [point for point in cuts if point[0] == block and start <= point[1] < end]
    if not eligible_cuts:
        return None
    # Direct constructors accumulate temporary owners from the first proved
    # pressure frontier. Preserve the original repeated-result bridge's cut.
    boundary = max(eligible_cuts) if repeated else min(eligible_cuts)
    planned = original_dense_retirement_at_boundary(program, boundary)
    if planned is None:
        return None
    candidate, dense = planned
    regions = dense["original_owner_selection"]["actual_regions"]
    namespaces = [[owner["namespace"] for owner in row["owner_regions"]] for row in regions]
    points = candidate["owner_completion_retirement"]["points"]
    point_bodies = [point["block"] for point in points]
    if (len(namespaces) != 2 or not all(namespaces)
            or (point_bodies != ["first", block] if epoch is None
                else set(point_bodies) != {"first", block})):
        return None
    provenance = dense.get("compiled_destination_owner_provenance")
    dependencies = [phase, *epoch_dependencies]
    if repeated:
        if provenance is None or namespaces[0] != namespaces[1]:
            return None
        dependencies.append(provenance["source"])
    else:
        from .original_optimizer_loader import original_module

        original = original_module("prepare_dense_owner_retirement_1910")

        # A cold first body may create owners already provided by the fixed
        # recurrence. Check ordered namespace continuity without granting reuse.
        first_namespaces = iter(namespaces[0])
        if (provenance is not None or dense["source"] != pin(original.__file__)
                or not all(namespace in first_namespaces for namespace in namespaces[1])):
            return None
    pressure_proof = None
    prefix = program.get("original_direct_dense_prefix")
    if review is not None and review.get("existing_compact_prefix_projection") and prefix is not None:
        # V3 already proved that its pre-staged prefix and ordinary upload
        # owners are disjoint. Compose the independently selected original
        # interface-debt completions with the dense destination cuts.
        from .memory_policy import pre_model_command_capacity

        if pin(prefix["path"]) != prefix:
            raise ValueError("Original dense prefix proof changed before dependency retirement")
        prefix_proof = read(prefix["path"])
        capacity = pre_model_command_capacity(program, prefix_proof["observation"])
        if (prefix_proof.get("original_command_pressure_selects_tier") is True
                and capacity is not None and capacity == prefix_proof.get("command_capacity")
                and capacity["full_command_possible"] and capacity["available_bytes"] == available):
            retained = (set(program[STOCK_LIFETIMES]["initialization_observer_roots"])
                        | set(program["bootstrap_cache_input_cells_retained_through_device_close"]))
            existing = {(point["block"], point["before_event"]): point for point in points}
            pressure = cuts - existing.keys()
            if pressure:
                existing.update((key, resource_points[key]) for key in pressure)
                proof, victim = _verify_resource_retirement(candidate, existing, pressure, retained)
                verify_disjoint_epoch_reset_targets(candidate)
                pressure_proof = dict(source_dependency_simulations=proof,
                                      missing_future_operand_rejected=list(victim),
                                      added_resource_cuts=len(pressure))
                dependencies.append(prefix)
    elif ("direct_original_ordinal_composition" in program
          or (review is not None and review.get("typed_future_live_alias_exclusions"))):
        # An independently verified reset subset also needs the original
        # scratch retirement. Price it after the existing dense cuts.
        ordinal = program.get("direct_original_ordinal_composition")
        if ordinal is not None:
            if pin(ordinal["path"]) != ordinal:
                raise ValueError("Original ordinal composition changed before physical planning")
            from .original_ordinal_dataflow import DIRECT_CONTRACT

            ordinal_plan = read(ordinal["path"])
            if (ordinal_plan["contract"] != DIRECT_CONTRACT
                    or ordinal_plan["original_composition"] != program["original_optimization_composition"]
                    or ordinal_plan["ordinal_inputs"] != program["ordinal_inputs"]):
                raise ValueError("Original ordinal composition differs from the compiled training graph")
        retained = (set(program[STOCK_LIFETIMES]["initialization_observer_roots"])
                    | set(program["bootstrap_cache_input_cells_retained_through_device_close"]))
        existing = {(point["block"], point["before_event"]): point for point in points}
        existing, pressure, pressure_selection = select_resource_retirement(candidate, existing, available)
        if pressure:
            proof, victim = _verify_resource_retirement(candidate, existing, pressure, retained)
            if review is not None:
                verify_disjoint_epoch_reset_targets(candidate)
            pressure_proof = dict(source_dependency_simulations=proof,
                                  missing_future_operand_rejected=list(victim),
                                  added_resource_cuts=len(pressure),
                                  selection=pressure_selection)
            if ordinal is not None:
                dependencies.append(ordinal)
    return candidate, dict(dense, selector=dense["source"], typed_resource_selection=resource,
                           **({"projected_dense_epoch_dependency_cuts": pressure_proof} if pressure_proof else {}),
                           backward_boundary=list(boundary),
                           compiler_retirement_dependencies=[*dependencies,
                               pin(modular_phase_resource_geometry_001.__file__), *checked.values()])


def _retirement_inputs(program, *, module_dependency_only=False):
    schedule = program["variant_schedule"]
    direct = "direct_placement_scope" in program
    # An ordered accumulation window is a whole optimizer body. Its
    # microbatch reads are explicit module operands. Only the Direct
    # dependency selector verifies the ordered ports and every binding.
    windows = "input_window_variants" in program
    if windows and not (direct and module_dependency_only):
        return None
    phased = direct and ("direct_phased_input_completion" in program or windows)
    if ((module_dependency_only and not direct)
            or program["trace_replay"] is not False
            or program["all_submit_inputs_MAY_READ_WRITE"] is not True
            or program["no_physical_alias_or_readonly_credit"] is not True
            or schedule["retention"] != "COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT"
            or (schedule["startup"] and not direct) or (len(schedule["cycle"]) != 1 and not phased)
            or program.get("pre_backward_completion_retirement", {}).get("points")
            or any(key in program for key in (
                "evaluation_schedule", "terminal_evaluation", "checkpoint_schedule",
                "geometry_variants", "source_execution_variants",
                "experimental_compiled_workspace_offsets",
            ))):
        return None

    lifetime = program.get("experimental_compile_load_lifetimes", {})
    if (lifetime.get("contract") != "COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1"
            or lifetime.get("genuine_CQ_completion_before_release") is not True):
        return None
    dense_prefix = False
    if direct:
        from .original_streamed_owner_lifetimes import compile_policy
        from .source_prefix_initialization import MIXED_PREFIX, DYNAMIC_PREFIX, PREFIX_POLICY

        if program["device_schedule"]["mode"] != "full_step_resident":
            return None
        compact_prefix = program.get(PREFIX_POLICY, {}).get("contract") in (MIXED_PREFIX, DYNAMIC_PREFIX)
        if module_dependency_only:
            # An observed phased Direct plan already supplies each startup
            # and recurring keep set. The original resource selector consumes
            # all of those bodies and verifies their carried inputs below.
            if (compact_prefix or (schedule["startup"] and not phased)
                    or lifetime["owner_policy"].get("selection")
                    != "ACTUAL_MODULE_DEPENDENCY_GRAPH;NO_SOURCE_LAYER_TAG_ASSUMPTION"
                    or lifetime.get("initial_snapshot_and_all_opaque_cache_pins_still_owned") is not True):
                return None
        elif not compact_prefix:
            return None
        phases = program["direct_physical_boundaries"]["phase_partitions"]
        if phased or module_dependency_only:
            from .planning import verify_direct_placement

            verify_direct_placement(program, phases, {name: program["blocks"][name] for name in phases})
        if module_dependency_only:
            # The original interface-debt selector already proves its cuts
            # from typed module dependencies and the real allocator budget.
            # It does not consume compact reset transfers or layer markers.
            planned = []
        else:
            try:
                planned = compile_policy(program, phase_partitions=phases)["points"]
            except AssertionError as error:
                if error.args != ("OWNER_REGIONS_NOT_REPRESENTED",):
                    raise
                # An independently qualified dense prefix may use the same
                # typed selector without streamed layer-owner markers.
                dense_prefix = "original_direct_dense_prefix" in program
                planned = []
    else:
        planned = [point for point in lifetime["owner_policy"]["points"]
                   if point["reason"] in STREAMED_BOUNDARIES]
    if not (dense_prefix or module_dependency_only
            or any(point["reason"] == "streamed_source_owner_transition" for point in planned)):
        return None

    epoch_key = "experimental_epoch_disjoint_reset_targets"
    has_epoch_targets = epoch_key in program
    if has_epoch_targets:
        resets = program[epoch_key]
        if (resets["contract"] != "WRAPPER_RETAINED_SOURCE_DEAD_EPOCH_RESET_TARGET_REUSE_V2"
                or resets["actual_future_live_physical_overlap_check_required_before_first_recurrent_capture"] is not True):
            return None
    return schedule, lifetime, planned, has_epoch_targets


def _plan(program, available, *, module_dependency_only=False):
    from .original_resource_retirement import resource_boundaries, select_resource_retirement

    inputs = _retirement_inputs(program, module_dependency_only=module_dependency_only)
    if inputs is None:
        return None
    schedule, lifetime, planned, has_epoch_targets = inputs
    epoch_key = "experimental_epoch_disjoint_reset_targets"
    if has_epoch_targets:
        verify_disjoint_epoch_reset_targets(program)

    candidate = deepcopy(program)
    policy = candidate["owner_completion_retirement"]
    anchor = lifetime["owner_policy"]
    # The existing initial and scalar observers remain explicit consumers.
    for field in ("schema", "anchor", "anchor_shape", "anchor_dtype",
                  "anchor_bytes", "anchor_untilize", "anchor_blocking"):
        if policy[field] != anchor[field]:
            raise ValueError("Original retirement changed its completion anchor")
    observers = set(lifetime["initialization_observer_roots"])
    cache_pins = set(program["bootstrap_cache_input_cells_retained_through_device_close"])
    retained = cache_pins | observers
    existing = {(p["block"], p["before_event"]): p for p in policy["points"]}
    for point in planned:
        existing.setdefault((point["block"], point["before_event"]),
                            dict(point, keep_cells=sorted(set(point["keep_cells"]) | retained)))

    for item in candidate["modules"]:
        info = item["metadata"]
        if pin(info["path"]) != info:
            raise ValueError("Original retirement ABI metadata changed")
    existing, pressure, selection = select_resource_retirement(candidate, existing, available)

    if not pressure:
        return None
    proof, victim = _verify_resource_retirement(candidate, existing, pressure, retained)
    if has_epoch_targets:
        verify_disjoint_epoch_reset_targets(candidate)
    return candidate, {
        "streamed_and_original_cut_count": len(existing) - len(pressure),
        "added_resource_cuts": len(pressure),
        "selected_logical_debt_threshold_bytes": selection["retireable_debt_limit_bytes"],
        "source_dependency_simulations": proof,
        "missing_future_operand_rejected": victim,
        "selector": pin(resource_boundaries.__code__.co_filename),
        "unchanged_reset_owner_count": len(candidate[epoch_key]["pairs"]) if has_epoch_targets else 0,
        "unchanged_reset_target_bytes": candidate[epoch_key]["predicted_avoided_target_bytes"] if has_epoch_targets else 0,
        "retained_state_observers": sorted(observers),
        "actual_device_execution_and_capacity_pending": True,
    }


def _verify_resource_retirement(candidate, existing, pressure, retained):
    schedule = candidate["variant_schedule"]
    keeps_by_body = [("first", candidate["completion_keep_cells"]["first"]),
                     *((row["block"], row["completion_keep_cells"]) for row in schedule["startup"] + schedule["cycle"])]
    for target, keep in keeps_by_body:
        indices = {at for block, at in pressure if block == target}
        keeps = suffix_keeps(candidate["blocks"][target], keep, retained, (), indices)
        for at in indices:
            point = existing[target, at]
            typed_keep = set(point["keep_cells"])
            if typed_keep | retained != set(keeps[at]):
                raise ValueError(f"Original resource retirement changes a live Source operand: {target}:{at}")
            point["keep_cells"] = keeps[at]

    candidate["owner_completion_retirement"]["points"] = sorted(existing.values(), key=lambda p: (p["block"], p["before_event"]))
    candidate.setdefault("pre_backward_completion_retirement", {"points": []})
    horizons = (5, 24)
    if "input_window_variants" in candidate:
        # Exercise entry, recurrent transfers and all terminal variants,
        # including shorter windows, even for long accumulation cycles.
        prefix = 1 + len(schedule["startup"])
        period = len(schedule["cycle"])
        horizons = sorted({n for n in horizons if n >= prefix}
                          | {prefix, *range(prefix + period + 1, prefix + 2 * period + 1)})
    proof = [simulate(candidate, horizon) for horizon in horizons]
    for block, index in sorted(pressure):
        must_keep = backward(candidate["blocks"][block][index:], set()) & set(
            existing[block, index]["keep_cells"]) - retained
        if not must_keep:
            continue
        victim = (block, index, min(must_keep))
        try:
            simulate(candidate, max(horizons) if "input_window_variants" in candidate else 5, victim)
        except AssertionError as rejection:
            missing = rejection.args[0] if rejection.args else None
            if (isinstance(missing, tuple) and missing[:2] == ("MISSING_DECLARED_INPUT", block)
                    and missing[2] >= index and victim[2] in candidate["blocks"][block][missing[2]]["inputs"]):
                break
            raise
        raise ValueError("Original resource retirement accepted a missing future operand")
    else:
        raise ValueError("Original resource retirement has no observable future operand for its negative check")
    return proof, victim
