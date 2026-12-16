"""Compare an installed five-update public recording to the matched frozen application."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

from compare_reference import closed, require, compare_checkpoint_outputs, pin, read, verified, write
from prove_relocated_cursor import replay_row
from compare_resident import within_release_budget

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk_deferred_resources"))
from verify_public_observation import observe


def elapsed(directory):
    entries = [json.loads(s) for s in (directory / "NATIVE_PROGRESS.jsonl").read_text().splitlines()]
    metrics = read(directory / "training_metrics.json")
    steps = [r["device_step_marker_ms"] for r in entries]
    require(metrics["step_timing_scope"] == "DEVICE_FULL_STEP_BOUNDARY_ENVELOPES;DIAGNOSTIC_MARKERS_INCLUDED"
            and len(entries) == 5 and [r["optimizer_step"] for r in entries] == list(range(1,6))
            and all(0 < t and math.isfinite(t) and t/1000 == actual
                    for t,actual in zip(steps, metrics["step_seconds"], strict=True)),
            "identical complete-step timing scope")
    return dict(ms=steps, recurring_ms=statistics.mean(steps[1:]), physical_tokens=metrics["physical_tokens"],
                useful_tokens=metrics["useful_tokens"], metrics=pin(directory / "training_metrics.json"))


def compare(trial, previous, frames, original):
    protocol, public = closed(trial, source=False)
    base = previous/"training"
    training = trial / "run/training"
    metadata = verified(protocol["input_pins"])
    matched = read(previous/"OBSERVATION.json")
    require(public["case"] == protocol["case"] == read(previous/"PUBLIC_FIT_RESULT.json")["case"]
            and public["public_train_called"] and public["status"] == "returned"
            and public["frozen_commit"] == protocol["source_commit"] and public["worker_modules"]
            and not any("source_worker" in value for value in public["worker_modules"]),
            "same case, separate public request")
    proof = observe(trial/"run", base, base, frames, original, installed_stage=metadata.parent)
    checkpoint = compare_checkpoint_outputs(read(base/"training_metrics.json")["checkpoint"],
                                            training/"training_metrics.json")
    new = elapsed(training)
    old = elapsed(base)
    original_raw = Path(read(original)["train_dataset"])
    cursor = replay_row(dict(case=public["case"],revision=public["revision"],checkpoint=public["checkpoint"],
                         original_metrics=old["metrics"],dataset=pin(original_raw)),
                        training/"training_metrics.json",trial)
    cursor_checks = ("all_normalized_batches_equal", "exact_runtime_terminal_cursor",
                     "exact_reference_terminal_cursor")
    checks = dict(all_artifacts=all(proof["development_artifact_matches"].values()),
        frames=matched["exact_frame_sha256"] == proof["exact_frame_sha256"],
        losses=matched["raw_losses"] == proof["raw_losses"], state=all(checkpoint["checks"].values()),
        cursor=all(cursor[k] is True for k in cursor_checks), horizon=proof["updates"] == public["expected_updates"] == 5,
        safety=proof["device_closed"] and proof["sealed"]["unexpected"] == proof["before_device_close"]["unexpected"] == 0
        and proof['planned_mesh_DRAM_bytes'] == proof['measured_mesh_DRAM_bytes'],
        no_source=proof["source_updates"] == 0,
        tokens=all(new[k] == old[k] for k in ["physical_tokens","useful_tokens"]))
    performance = (new["recurring_ms"] / old["recurring_ms"] - 1)*100
    return dict(case=public["case"], manifest=protocol["manifest_sha256"], public=pin(trial/"run/PUBLIC_FIT_RESULT.json"),
                observation=proof, cursor=cursor, previous=pin(previous/"OBSERVATION.json"), checkpoint=checkpoint,
                current_time=new, previous_time=old, delta_percent=performance, checks=checks,
                status="EXACT_INSTALLED_REGRESSION" if all(checks.values()) else "DIVERGENCE",
                timing=("WITHIN_1_PERCENT" if within_release_budget(new["recurring_ms"], old["recurring_ms"])
                        else "OPEN_PERFORMANCE"),
                independent_numerical_qualification=False, automatic_release_credit=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("trial", "previous", "frames", "original", "destination"):
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    result = compare(*(p.resolve(strict=True) for p in (a.trial, a.previous, a.frames, a.original)))
    write(a.destination, result)
    print({key:result[key] for key in ("status","checks","timing","delta_percent")})
    raise SystemExit(0 if all(result["checks"].values()) else 1)
