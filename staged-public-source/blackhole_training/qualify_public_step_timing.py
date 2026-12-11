"""Accept a fixed-geometry public timing window with an XLA compilation guard.

Requires an already accepted public correctness/resume/reload authority on the
same execution source and PJRT binary. Never turns audited training timings,
estimated compilation residuals, or an unknown compile counter into a result.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from blackhole_training.qualify_public_streamed_workflow import require_native, require_runtime


def distribution(values):
    values = sorted(values)
    def percentile(fraction):
        index = fraction*(len(values)-1)
        lo,hi = math.floor(index),math.ceil(index)
        return values[lo]+(values[hi]-values[lo])*(index-lo)
    return dict(median=statistics.median(values),p10=percentile(.1),p90=percentile(.9))


def qualify(metrics, observer, *, warmups=4, minimum_steps=20):
    require_native(metrics)
    if warmups < 4 or minimum_steps < 20:
        raise ValueError("at least four warmups and twenty measurements are required")
    if metrics.get("audit_training_state") is not False or metrics.get("resident_evolving_audit"):
        raise ValueError("tensor audits are not a timing authority")
    if (observer.get("completed") is not True or len(observer.get("loops",[])) != 1
        or observer.get("scope") != "public_loop_timing_observer"):
        raise ValueError("one completed public training loop is required")
    if any(observer.get(key) is not False for key in (
        "adds_device_fences","adds_tensor_reads","per_step_file_writes")):
        raise ValueError("timing observer changed the execution/measurement contract")
    loop = observer["loops"][0]
    if loop.get("ops_type") != "tt_finetune.runtime.resident_training_ops.ResidentTrainingOps":
        raise ValueError("this verifier requires the synchronized resident TrainingOps contract")
    rows = loop["steps"]
    if len(rows) != metrics.get("global_steps") or len(rows) < warmups+minimum_steps:
        raise ValueError("incomplete or insufficient measured steps")
    if [r["step"] for r in rows] != list(range(1,len(rows)+1)):
        raise ValueError("timing requires fresh consecutive training steps")
    if [r["seconds"] for r in rows] != metrics.get("step_e2e_seconds"):
        raise ValueError("observer and public loop timers differ")
    shapes = {tuple(r["sequence_lengths"]) for r in rows}
    if len(shapes) != 1 or len(next(iter(shapes))) != 1:
        raise ValueError("fixed single-microbatch geometry required; variable buckets need separate qualification")
    if [list(r["sequence_lengths"]) for r in rows] != metrics.get("step_sequence_lengths"):
        raise ValueError("observed and public physical shapes differ")
    for field,key in (("useful_tokens","step_useful_tokens"),("padded_tokens","step_padded_tokens")):
        if [r[field] for r in rows] != metrics.get(key):
            raise ValueError("observed and public token counts differ")
    selected = rows[warmups:]
    previous = rows[warmups-1]
    for row in selected:
        before,after = row.get("compile_samples_before"),row.get("compile_samples_after")
        if (type(before) is not int or type(after) is not int or before < 0
            or after != before or row.get("compile_samples_delta") != 0
            or before != previous.get("compile_samples_after_callback")
            or type(row.get("compile_samples_after_callback")) is not int
            or row["compile_samples_after_callback"] < after):
            raise ValueError("measured steps contain compilation or unknown compile counters")
        if (not all(math.isfinite(row[k]) and row[k] > 0 for k in ("seconds","host_interval_seconds"))
            or row["host_interval_seconds"] < row["seconds"]
            or row.get("loss") is None or not math.isfinite(row["loss"])
            or not 0 < row["useful_tokens"] <= row["padded_tokens"]):
            raise ValueError("invalid timing, loss or token sample")
        previous = row
    useful = sum(r["useful_tokens"] for r in selected)
    physical = sum(r["padded_tokens"] for r in selected)
    return dict(status="accepted",scope="fixed_geometry_public_training_latency",
        warmup_steps=warmups,measured_steps=len(selected),physical_sequence=next(iter(shapes))[0],
        measured_step_numbers=[r["step"] for r in selected],
        public_loop_ms=distribution([1000*r["seconds"] for r in selected]),
        training_interval_ms=distribution([1000*r["host_interval_seconds"] for r in selected]),
        useful_tokens=useful,physical_tokens=physical,padding_fraction=1-useful/physical,
        useful_tokens_per_second=useful/sum(r["host_interval_seconds"] for r in selected),
        measured_xla_compilations=0,
        metal_jit_counter_separately_observed=False,
        timing_contract="synchronized public optimizer steps including loss read; outer interval also includes epoch/dataloader setup",
        excluded=["model loading","tokenization","warmup steps","progress/checkpoint/validation callbacks",
                  "final save/export","observer sampling"],
        comparison_to_safe_baseline=False,family_complete=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--authority",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--warmups",type=int,default=4)
    args = parser.parse_args()
    paths = dict(authority=args.authority,metrics=args.run/"training_metrics.json",
        observer=args.run/"step_timing_observer.json",runtime=args.run/"worker_pjrt_runtime.json",
        configuration=args.run/"PUBLIC_NATIVE_DEMO.report.json")
    data = {name:json.loads(path.read_text()) for name,path in paths.items()}
    authority,metrics = data["authority"],data["metrics"]
    if authority.get("status") != "accepted" or authority.get("stages") != dict(
        evolving="accepted",resume="accepted",reload="accepted"):
        raise ValueError("a completed correctness/resume/reload authority is required")
    require_runtime(data["runtime"],authority["pjrt_sha256"])
    stage = authority["stage_metrics"]["train"]
    trained_path = Path(stage["path"])
    if hashlib.sha256(trained_path.read_bytes()).hexdigest() != stage["sha256"]:
        raise ValueError("public correctness authority changed")
    trained = json.loads(trained_path.read_text())
    if metrics["execution"]["resident"]["runtime_source_hash"] != stage["runtime_source_hash"]:
        raise ValueError("benchmark execution source differs from its correctness authority")
    reference = json.loads(Path(authority["reference"]).read_text())
    if hashlib.sha256(Path(authority["reference"]).read_bytes()).hexdigest() != authority["reference_sha256"]:
        raise ValueError("reference authority changed")
    configuration = data["configuration"]
    for key in ("model","rank","alpha","use_rslora"):
        if configuration[key] != reference[key]:
            raise ValueError(f"timing {key} differs from qualified contract")
    if (configuration["max_sequence_length"] != reference["context_ceiling"]
        or metrics["data_pipeline"]["contract_hash"] != trained["data_pipeline"]["contract_hash"]):
        raise ValueError("timing dataset/context differs from its public correctness authority")
    if configuration.get("benchmark_timing_requested") is not True:
        raise ValueError("benchmark mode was not requested")
    result = qualify(metrics,data["observer"],warmups=args.warmups)
    if result["physical_sequence"] not in {r["selected_sequence_bucket"] for r in reference["steps"]}:
        raise ValueError("timing physical sequence has not passed the evolving authority")
    result.update(model=reference["model"],rank=reference["rank"],alpha=reference["alpha"],
        use_rslora=reference["use_rslora"],runtime_source_hash=stage["runtime_source_hash"],
        pjrt_sha256=authority["pjrt_sha256"],
        input_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()})
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
