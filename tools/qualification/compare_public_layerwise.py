"""Check a closed installed Layerwise request against a pinned development trajectory.

Differing executable builds are expected. Neither a matched development
trajectory nor a first use at a new width provides independent qualification.
"""
import argparse
import math
from pathlib import Path

from compare_reference import (
    closed, compare_checkpoint_outputs, floating, layerwise_inputs, load, pin, read, require,
    verified, write,
)
from prove_relocated_cursor import replay_row
from strategy_evidence import LAYERWISE, _layerwise_selection
from verify_layerwise_receipts import audit


def previous_evidence(receipt):
    reference = read(receipt)
    request = verified(reference["frozen"])
    cp = verified(reference["checkpoint"])
    path = cp.parent.parent / "training_metrics.json"
    base = cp.parent.parent.parent
    origin = read(base / "PUBLIC_FIT_RESULT.json")
    original = read(path)
    require(reference["case"] == origin["case"] and origin["public_train_called"]
            and origin["status"] == "returned" and reference["clean_release"]
            and reference["host_sequence_matches"] and reference["source"] == 0
            and reference["execution"] == original["execution"]["mode"] == LAYERWISE
            and original["global_steps"] == reference["updates"] == len(reference["losses"])
            and Path(original["checkpoint"]) == cp
            and original["step_losses"] == reference["losses"]
            and original["step_e2e_seconds"] == reference["times"], "historical trajectory")
    launch = read(request)
    relocated = origin["request"]
    for key in ("output_dir", "compile_cache_dir", "device", "device_id"):
        if key in launch["training"] or key in relocated["training"]:
            require(key in launch["training"] and key in relocated["training"], "relocation fields")
            relocated["training"][key] = launch["training"][key]
    require(relocated == launch, "no historical training overrides")
    verified(reference["export"])
    selection, = base.glob("cache/native/layerwise-workspaces/*/blackhole_training/generated/"
                           + path.parent.name + "/original-layerwise-*/selection.json")
    return reference, original, path, selection


def compare(trial, receipt):
    protocol, public = closed(trial, source=False)
    previous, original, old, selected = previous_evidence(receipt)
    stage = read(verified(protocol["input_pins"]))
    request = read(verified(previous["frozen"]))
    model = request["model"]
    dataset = Path(request["train_dataset"])
    require(stage["baseline_request_sha256"] == previous["frozen"]["sha256"]
            and previous["case"] == protocol["case"] == public["case"]
            and public["frozen_commit"] == protocol["source_commit"]
            and public["request_sha256"] == stage["request_sha256"]
            and public["dataset_sha256"] == stage["dataset_sha256"] == pin(dataset)["sha256"]
            and public["checkpoint"] == model["name_or_path"] and public["revision"] == model["revision"]
            and public["expected_updates"] == previous["updates"], "model, invocation, data")
    current = trial / "run/training/training_metrics.json"
    metrics = read(current)
    count = public["expected_updates"]
    require(metrics["global_steps"] == count and metrics["status"] == "completed"
            and metrics["gradient_accumulation_steps"] == 1, "single microbatch receipts")
    selection = read(selected)
    windows = read(verified(selection["update_windows"]))
    frames = load(verified(selection["staged_batches"]))
    require(previous["physical"] == [list(frame["input_ids"].shape) for frame in frames],
            "historical physical inputs")
    old_clocks = read(verified(selection["checkpoint_cursors"]))["cursors"]
    historical_state = load(verified(previous["checkpoint"]))
    require(len(old_clocks) == count and old_clocks[-1]
            == historical_state["metrics"]["trainer_state"]["prepared_data"]["cursor"],
            "historical cursor")
    inputs = layerwise_inputs(current, metrics, frames, windows, original)
    ordered = replay_row(dict(case=public["case"], revision=public["revision"], checkpoint=public["checkpoint"],
                              original_metrics=pin(old), dataset=pin(dataset)), current, trial)
    state = compare_checkpoint_outputs(verified(previous["checkpoint"]), current)
    before = historical_state["optimizer_state_dict"]
    now = load(metrics["checkpoint"])["optimizer_state_dict"]
    # Full packed parameters and both moments were compared as typed bytes above.
    # Physical addresses and plan fingerprints can legitimately change.
    def optimizer_contract(item):
        return {k: v for k, v in item.items() if k not in ("physical_plan_fingerprint", "optimizer_state")}

    actual = metrics["execution"]
    losses = floating(metrics["step_losses"], "<f")
    clocks = metrics["step_e2e_seconds"]
    require(count == len(clocks) and all(math.isfinite(v) and v > 0 for v in clocks),
            "complete positive elapsed times")
    checks = dict(
        losses=losses == floating(previous["losses"], "<f") and count == len(losses),
        state=all(state["checks"].values()), optimizer_options=optimizer_contract(before) == optimizer_contract(now),
        no_source=actual["source_optimizer_updates"] == 0, native=actual["mode"] == LAYERWISE
        and actual["fallback"] is None and actual["actual_executor"] == "resident_exact"
        and actual["exact_resume_state_saved"] and actual["persistent_physical_state"],
        frames=all(inputs["checks"].values()), tokens=all(
            metrics[name] == original[name] for name in ("step_useful_tokens", "step_sequence_lengths")),
        cursor=all(ordered[k] is True for k in ("all_normalized_batches_equal",
            "exact_runtime_terminal_cursor", "exact_reference_terminal_cursor")),
    )
    result = audit(trial)
    return dict(case=public["case"], strategy=LAYERWISE, manifest=protocol["manifest_sha256"],
                campaign_protocol=pin(trial / "RUN_PROTOCOL.json"), public=pin(trial / "run/PUBLIC_FIT_RESULT.json"),
                metrics=pin(current), previous=pin(receipt), selection=pin(selected),
                current_selection=pin(_layerwise_selection(current.parent, current)),
                checkpoint=state, checks=checks, losses_f32le=losses, inputs=inputs, cursor=ordered,
                physical=result, timing="OPEN_FIRST_USE_PER_WIDTH",
                public_invocation_seconds=public["fit_elapsed_seconds"],
                sequence_lengths=metrics["step_sequence_lengths"], step_e2e_seconds=clocks,
                original_step_e2e_seconds=previous["times"], useful_tokens=metrics["step_useful_tokens"],
                status="EXACT_INSTALLED_REGRESSION" if all(checks.values()) else "DIVERGENCE",
                independent_numerical_qualification=False, automatic_release_credit=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "receipt", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary = compare(args.trial.resolve(strict=True), args.receipt.resolve(strict=True))
    write(args.out, summary)
    print(summary["status"], summary["checks"])
    raise SystemExit(0 if all(summary["checks"].values()) else 1)
