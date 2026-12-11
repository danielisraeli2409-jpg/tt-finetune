"""Run the original 5366 retention repricing over its sealed observations."""

from collections import defaultdict
from hashlib import sha256
from inspect import getfile
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from .optimization import checked_reference, pin, read, save


SCHEMA = "ORIGINAL_RETENTION_PLACEMENT_INPUTS_V1"


def _register(item, dependencies):
    identity = checked_reference(item)
    dependencies[identity["path"]] = identity
    return Path(identity["path"])


def _read(item, dependencies):
    return read(_register(item, dependencies))


def _decode_program(program, archive, dependencies):
    path = _register(archive, dependencies)
    output = subprocess.run(["zstd", "-dc", "--", str(path)], check=True,
                            stdout=subprocess.PIPE).stdout
    if sha256(output).hexdigest() != program["sha256"]:
        raise ValueError("Original retention program archive decodes to different bytes")
    return json.loads(output)


def _load_implementation(pricing, source_root, dependencies):
    producer = _register(pricing["producer"], dependencies)
    sources = {
        _register(dict(path=path, sha256=digest), dependencies)
        for path, digest in pricing["sources"].items()
    }
    if producer.parent != source_root or any(path.parent != source_root for path in sources):
        raise ValueError("Original retention placement dependencies leave the measured source root")

    import price_retention_high_end_5366 as original
    from retention_placement_forecast_5365 import replay

    # Verify the actual imports used by the historical orchestrator, including
    # the placement implementation called under its scoped Timeline override.
    if Path(getfile(original)).resolve(strict=True) != producer:
        raise ValueError("Original retention repricing implementation changed")
    imported = {
        Path(getfile(component)).resolve(strict=True)
        for component in (original.Timeline, original.union_holds, original.ModuleProfiles,
                          original.reservation_witness, original.forecast_scenarios, replay)
    }
    if imported != sources:
        raise ValueError("Original retention placement imports differ from the measured implementation")
    return original


def _reprice(review_identity, inputs_identity, dependencies, source_root):
    if not __debug__:
        raise RuntimeError("Original retention placement requires Python assertions")
    review = _read(review_identity, dependencies)
    inputs = _read(inputs_identity, dependencies)
    if (inputs["schema"] != SCHEMA or inputs["review_sha256"] != review_identity["sha256"]
            or inputs["retained_port_plan"] != review["port_plan"]):
        raise ValueError("Original retention placement inputs do not bind the reviewed policy")
    pricing = _read(review["pricing"], dependencies)
    matching = [row for row in pricing["cases"] if row["result"] == inputs["observed_result"]]
    if len(matching) != 1:
        raise ValueError("Original retention observation is absent or ambiguous in the measured repricing")
    expected = matching[0]
    for field, role in (("execution", "observed_execution"),
                        ("reservation_witness_execution", "capacity_failure_execution"),
                        ("reservation_witness_log", "capacity_failure_log")):
        if expected[field] != inputs[role]:
            raise ValueError(f"Original placement {role} differs from measured repricing")
    replaced, wanted = expected["old_consumer"], expected["witnessed_replacement"]
    if review["placement_policy"] != "BEST_FIT_HIGH" or review["witnessed_module"]["image"]["binary_id"] != wanted:
        raise ValueError("Original retention placement reviewed a different policy or module")

    original = _load_implementation(pricing, source_root, dependencies)
    result = _read(inputs["observed_result"], dependencies)
    execution = _read(inputs["observed_execution"], dependencies)
    samples = _read(inputs["observed_samples"], dependencies)
    if (execution["observed"]["exit_code"] != 0 or not execution["source_runtime_inputs_unchanged"]
            or execution["observed"]["safety_event"] is not None or not samples["all4_loss_words_exact"]):
        raise ValueError("Original allocation observation failed its execution or loss-word checks")
    cfg = _read(inputs["observed_contract"], dependencies)["inputs"]
    prepared = _read(cfg["prepared_forward"], dependencies)
    if result["prepared_forward"] != cfg["prepared_forward"] or prepared["program"] != expected["program"]:
        raise ValueError("Original retention allocation observation belongs to a different program")
    baseline_result = _read(inputs["baseline_result"], dependencies)
    if baseline_result["program"] != inputs["baseline_program"]:
        raise ValueError("Original recomputation control refers to a different program")
    program = _decode_program(prepared["program"], inputs["observed_program_archive"], dependencies)
    baseline = _decode_program(inputs["baseline_program"], inputs["baseline_program_archive"], dependencies)
    spec = _read(inputs["retained_port_plan"], dependencies)

    ready, = [row for row in result["absolute_allocator_views_outside_execution_window"]
              if row["phase"] == "owned_ready_allocator_view"]
    dram, = [row for row in ready["pools"] if row["pool"] == "DRAM"]
    banks = dram["num_banks"]
    workspace = result["physical_workspace"]
    timeline = original.Timeline(workspace, banks)
    model = original.ModuleProfiles(timeline, program)
    by_layer = defaultdict(lambda: dict(replacements={}, holds=[], proofs=[]))
    signatures = []
    for step, block in ((1, "first"), (2, "cycle_0")):
        block_id, = [i for i, name in timeline.blocks.items() if name == block]
        templates = [model.profile(key) for key in model.groups if key[:2] == (block_id, step)
                     and model.event(key).get("binary_id") == wanted]
        if not templates or len({profile.signature for profile in templates}) != 1:
            raise ValueError("Original retention requires one witnessed allocation signature per body")
        signatures.extend(templates)
        for layer in timeline.prefix_holds(program, spec, step=step, block=block):
            producer_event, consumer_event = layer["producer_event"], layer["consumer_event"]
            consumer = program["blocks"][block][consumer_event]
            if consumer.get("binary_id") != replaced:
                continue
            key = block_id, step, consumer_event
            old = model.profile(key)
            old_call = baseline["blocks"][block][consumer_event]
            producer = program["blocks"][block][producer_event]
            bindings = [model.binding(key, cell) for cell in consumer["inputs"][:len(old_call["inputs"])]]
            for seam in spec["seams"]:
                cell = producer["outputs"][seam["producer_output_port"]]
                binding = model.binding((block_id, step, producer_event), cell)
                port = seam["consumer_existing_input_port"]
                if port is None:
                    bindings.append(binding)
                else:
                    bindings[port] = binding
            outputs = [old_call["outputs"][i] for i in spec["consumer_preserve_output_ports"]]
            proof = model.prove_replacement(old, templates[0], proposed_input_bindings=bindings,
                                            proposed_output_cells=outputs)
            record = by_layer[layer["ordinal"]]
            record["replacements"][key] = old, templates[0]
            record["holds"].append(layer)
            record["proofs"].append(dict(key=key, proof=proof))
    if len({profile.signature for profile in signatures}) != 1:
        raise ValueError("Original retention allocation profiles differ across schedule bodies")
    unchanged = model.replay({}, {})
    if (not unchanged["fits"] or not unchanged["all_original_addresses_reproduced"]
            or unchanged["peak_live_global_bytes"] != timeline.peak):
        raise ValueError("Original allocation trace did not reproduce its addresses and peak")

    failure = _read(inputs["capacity_failure_result"], dependencies)
    failed_execution = _read(inputs["capacity_failure_execution"], dependencies)
    failed_log = _register(inputs["capacity_failure_log"], dependencies)
    observed = failed_execution["observed"]
    if (not failed_execution["source_runtime_inputs_unchanged"] or observed["safety_event"] is not None
            or observed["log"] != str(failed_log) or observed["log_sha256"] != inputs["capacity_failure_log"]["sha256"]
            or "OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;" not in failure["error"]):
        raise ValueError("Original capacity warning is not the sealed workspace reservation witness")
    reserved = workspace["reserved_global_bytes"]
    changed_segments = original.reservation_witness(failed_log, reserved, banks)
    if changed_segments == timeline.segments:
        raise ValueError("Original retention capacity witness did not change reservation geometry")
    scenarios = [("original_observed", timeline.segments), ("changed_retention_observed", changed_segments)]
    for item in inputs["additional_reservations"]:
        log = _register(item["log"], dependencies)
        scenarios.append((item["name"], original.reservation_witness(log, reserved, banks)))

    def forecast(ordinals):
        replacements = {key: pair for ordinal in ordinals
                        for key, pair in by_layer[ordinal]["replacements"].items()}
        holds = [hold for ordinal in ordinals for hold in by_layer[ordinal]["holds"]]
        return original.forecast_scenarios(model, replacements, original.union_holds(holds), scenarios)

    prior, = [row for row in _read(inputs["prior_selection"], dependencies)["cases"]
              if row["result"] == expected["result"] and row["program"] == expected["program"]]
    prior_forecast = forecast(prior["selected_additional_layer_ordinals"])
    timings = defaultdict(list)
    for step in result["device_module_envelopes"]["steps"][-2:]:
        for row in step["modules"]:
            timings[row["binary_id"], row["event"]].append(row["envelope_ms"])
    new_cost = mean(value for (binary_id, _), values in timings.items() if binary_id == wanted for value in values)
    ranking = []
    for ordinal, record in by_layer.items():
        _, _, event = next(key for key in record["replacements"] if key[1] == 2)
        old_cost = mean(timings[replaced, event])
        saving = old_cost - new_cost
        if saving <= 0:
            continue
        record.update(old_consumer_envelope_ms=old_cost, witnessed_new_consumer_envelope_ms=new_cost,
                      predicted_saved_envelope_ms=saving)
        ranking.append((saving, ordinal))
    ranking.sort(reverse=True)
    forecasts = []
    for count in range(len(ranking), -1, -1):
        selected = [ordinal for _, ordinal in ranking[:count]]
        placement = forecast(selected)
        forecasts.append(dict(additional_layers=count, layer_ordinals=selected, forecast=placement))
        if placement["fits"]:
            break
    if not forecasts[-1]["forecast"]["fits"]:
        raise ValueError("No original retention prefix fits the observed reservation geometries")

    row = dict(
        model=cfg["model"], geometry=cfg["geometry"], result=inputs["observed_result"],
        execution=inputs["observed_execution"], program=prepared["program"],
        reservation_witness_log=inputs["capacity_failure_log"],
        reservation_witness_execution=inputs["capacity_failure_execution"],
        prior_selection_forecast_in_observed_reservation_geometries=prior_forecast,
        placement_policy="BEST_FIT_HIGH", old_consumer=replaced, witnessed_replacement=wanted,
        witnessed_calls=len(signatures),
        witnessed_profile_signature=sha256(repr(signatures[0].signature).encode()).hexdigest(),
        unchanged_replay=unchanged, available_optional_layers=len(by_layer),
        selected_additional_layer_ordinals=selected, forecasts=forecasts,
        priced_remaining_consumer_saved_envelope_ms=sum(
            by_layer[i]["predicted_saved_envelope_ms"] for i in selected),
        cost_scope="ACTUAL_SAME_RUN_SUFFIX_ENVELOPES;INCLUDES_REQUIRED_BACKWARD_ONLY_WORK;NOT_A_FULL_STEP_SPEEDUP_PREDICTION",
        selection_scope="HIGHEST_MEASURED_SAVING_PREFIX_FITTING_ALL_OBSERVED_RESERVATION_GEOMETRIES;NOT_GLOBAL_SUBSET_OPTIMALITY",
        selected_binding_proofs=[dict(layer=i, proofs=by_layer[i]["proofs"]) for i in selected],
        layer_costs=[dict(layer=i, **{key: value for key, value in record.items() if key in
                    ("old_consumer_envelope_ms", "witnessed_new_consumer_envelope_ms",
                     "predicted_saved_envelope_ms")}) for i, record in sorted(by_layer.items())],
        fit_is_HOST_forecast_not_hardware_acceptance=True, no_training_admission_veto=True,
        actual_changed_plan_capture_and_full_step_measurement_required=True,
        full_Qwen3_prefix_not_assumed_from_unwitnessed_allocation_template=True,
    )
    if (json.dumps(row, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False)
            or sorted(selected) != review["selected_additional_layers"]):
        raise ValueError("Original repricing did not reproduce its complete measured placement report")
    return row


def replay_original_placement(review_identity, inputs_identity, dependencies, *, directory, source_root,
                              supervised=False):
    """Reproduce the original HOST forecast without changing the caller's Timeline."""
    parent_group = os.getpgrp()
    if supervised and (os.getpid() != parent_group or os.getsid(0) != parent_group):
        raise ValueError("Original retention placement requires its supervised worker's process group")
    directory = Path(directory).absolute()
    directory.mkdir(exist_ok=False)
    source_root = Path(source_root).resolve(strict=True)
    source_identity = pin(__file__)
    request = directory / "REQUEST.json"
    save(request, dict(review=review_identity, inputs=inputs_identity,
                       implementation=source_identity, source_root=str(source_root),
                       supervised_by_parent=supervised))
    request_identity = pin(request)
    environment = os.environ.copy()
    for name in ("LD_PRELOAD", "PYTHONOPTIMIZE", "TT_VISIBLE_DEVICES", "TT_METAL_VISIBLE_DEVICES",
                 "TT_FINETUNE_NATIVE_WORKER_CONTEXT", "TT_FINETUNE_PHYSICAL_CARD_INDEX"):
        environment.pop(name, None)
    roots = (str(Path(__file__).resolve().parents[1]), str(source_root), environment.get("PYTHONPATH", ""))
    environment.update(PYTHONPATH=os.pathsep.join(root for root in roots if root), PYTHONSAFEPATH="1",
                       PYTHONDONTWRITEBYTECODE="1", PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                       USE_TORCH_XLA="0", XLA_REGISTER_INSTALLED_PLUGINS="0")
    command = [sys.executable, "-B", "-m", __name__, str(request)]
    log = directory / "runtime.log"
    if supervised:
        # Keep the repricer in the outer supervisor's cancellation group.
        # The inner process takes no device lease descriptors.
        with log.open("x") as stream:
            status = subprocess.run(command, env=environment, stdout=stream,
                                    stderr=subprocess.STDOUT, close_fds=True).returncode
    else:
        from .launch import supervise

        status = supervise(command, environment=environment, descriptors=(), job=directory,
                           lane=None, profile={})
    if status:
        raise RuntimeError(f"Original retention placement forecast failed. See {log}")
    result_path = directory / "RESULT.json"
    receipt = read(result_path)
    output_paths = [request, result_path]
    if supervised:
        if receipt["process_group"] != parent_group or receipt["pid"] == os.getpid():
            raise ValueError("Original retention placement escaped its enclosing supervision")
    else:
        supervision_path = directory / "supervision.json"
        supervision = read(supervision_path)
        if (receipt["pid"] != supervision["pid"] or receipt["process_group"] != supervision["pid"]
                or supervision["returncode"] != 0 or supervision["device"] is not None
                or supervision["inherited_lease_descriptors"] or supervision["safety_event"] is not None):
            raise ValueError("Original retention placement did not complete under HOST-only supervision")
        output_paths.append(supervision_path)
    if (receipt["request"] != request_identity or pin(request) != request_identity
            or receipt["implementation"] != source_identity):
        raise ValueError("Original retention placement did not complete under its sealed HOST request")
    registered = {}
    for item in [source_identity, review_identity, inputs_identity, *receipt["inputs"]]:
        _register(item, registered)
    for path in output_paths:
        established = pin(path)
        registered[established["path"]] = established
    dependencies.update(registered)
    return receipt["row"]


def _worker(request_path):
    request_identity = pin(request_path)
    request = read(request_path)
    implementation = pin(__file__)
    if request["implementation"] != implementation:
        raise ValueError("Original retention placement worker differs from its request")
    dependencies = {}
    row = _reprice(request["review"], request["inputs"], dependencies,
                   Path(request["source_root"]).resolve(strict=True))
    save(request_path.parent / "RESULT.json",
         dict(request=request_identity, implementation=implementation, row=row,
              inputs=list(dependencies.values()), pid=os.getpid(), process_group=os.getpgrp()))


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
