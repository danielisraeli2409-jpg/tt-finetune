"""Compose the existing Source generation, packed-phase and pressure policies."""

from copy import deepcopy
import json

from .original_optimizer_loader import original_module
from .structural import pin, read


def _verified_document(item):
    if pin(item["path"]) != item:
        raise ValueError("Original layered retirement authority changed")
    return read(item["path"])


def _packed_phase_cuts(program, available, existing, pins):
    phase = _verified_document(program["experimental_owned_forward"]["phase_plan"])
    for block, parts in phase["phase_partitions"].items():
        region, = [part for part in parts if part["phase"] == "gradient_processing_clipping_and_AdamW"]
        for event in range(region["start_event"], region["end_event_exclusive"]):
            key = (block, event)
            if program["blocks"][block][event]["kind"] != "submit" or key in existing:
                continue
            if key not in available:
                raise ValueError("Source packed phase lost its compiler-proved ownership")
            point = deepcopy(available[key])
            point["keep_cells"] = sorted(set(point["keep_cells"]) | pins)
            point["reason"] = "SOURCE_METADATA_DEPENDENCY_CUT_IN_SOURCE_PACKED_OPTIMIZER_PHASE"
            yield point


def plan(program, *, authority):
    from .preparation_lifetimes import simulate

    transform = original_module('prepare_dense_owner_retirement_1920').transform
    select = original_module('prepare_pressure_dependency_cuts9816').select

    dense = _verified_document(authority["dense"])
    packed = _verified_document(authority["packed"])
    pressure = _verified_document(authority["pressure"])
    expected_sources = (dense["producer"], packed["producer"], pressure["selector"])
    if any(pin(item["path"]) != item for item in expected_sources):
        raise ValueError("Original ownership pass source changed")
    if (program["owner_completion_retirement"]["points"]
            or program.get("pre_backward_completion_retirement", {}).get("points")
            or "original_source_completion_retention" not in program):
        raise ValueError("Original layered retirement needs the untouched Source completion policy")
    parent = dict(program)
    del parent["owner_completion_retirement"]
    parent.pop("pre_backward_completion_retirement", None)
    candidate, selection = transform(parent, dense["selection"]["max_pending_owner_regions"])
    policy = candidate["owner_completion_retirement"]
    dense_count = len(policy["points"])
    metadata = candidate["experimental_compile_load_lifetimes"]["owner_policy"]
    available = {(point["block"], point["before_event"]): point for point in metadata["points"]}
    existing = {(point["block"], point["before_event"]) for point in policy["points"]}
    pins = {cell for op in candidate["blocks"]["initialization"] for cell in op["outputs"]}
    observer = candidate["experimental_owned_forward"]
    pins.update(observer["optimizer_state_cells"], observer["final_optimizer_state_cells"],
                candidate["bootstrap_cache_input_cells_retained_through_device_close"])
    packed_points = list(_packed_phase_cuts(candidate, available, existing, pins))
    policy["points"].extend(packed_points)
    pressure_points, scores = select(candidate, pressure["interval_bytes"])
    policy["points"].extend(pressure_points)
    policy["points"].sort(key=lambda point: (point["block"], point["before_event"]))
    coordinates = [(point["block"], point["before_event"]) for point in policy["points"]]
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("Source retirement passes assigned conflicting ownership cuts")
    if (len(packed_points), len(pressure_points)) != (len(packed["added_points"]), pressure["added_count"]):
        raise ValueError("Source packed or pressure cut scope differs from the original")
    simulations = [simulate(candidate, horizon) for horizon in (5, 24, 65)]
    point = pressure_points[0]
    block, event = point["block"], point["before_event"]
    inputs = candidate["blocks"][block][event]["inputs"]
    permanent = set(candidate["bootstrap_cache_input_cells_retained_through_device_close"])
    victim = (block, event, min(set(inputs) & set(point["keep_cells"]) - permanent))
    try:
        simulate(candidate, 5, victim)
    except AssertionError as error:
        if not error.args or error.args[0] != ("MISSING_DECLARED_INPUT", block, event):
            raise
        negative = str(error)
    else:
        raise ValueError("Source retirement proof retained a missing future operand")
    restored = dict(candidate)
    restored["owner_completion_retirement"] = program["owner_completion_retirement"]
    if "pre_backward_completion_retirement" not in program:
        restored.pop("pre_backward_completion_retirement")
    if restored != program:
        raise ValueError("Source retirement composition changed executable math or ports")
    receipt = dict(contract="ORIGINAL_LAYERED_SOURCE_OWNER_RETIREMENT_V1", original=authority,
                   generation_points=dense_count, packed_points=len(packed_points),
                   pressure_points=len(pressure_points), original_generation_selection=selection,
                   original_pressure_scores=scores, source_dependency_simulations=simulations,
                   rejected_missing_future_input=list(victim), negative_outcome=negative,
                   only_original_owner_boundaries_changed=True)
    return candidate, receipt


def prepare(program, *, authority, directory):
    candidate, receipt = plan(program, authority=authority)
    path = directory / "ORIGINAL_LAYERED_OWNER_RETIREMENT.json"
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    candidate["original_layered_owner_retirement"] = pin(path)
    return candidate
