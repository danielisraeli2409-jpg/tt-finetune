"""Bounded fresh-process train/resume/PEFT-reload qualification, without timing claims."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from blackhole_training.compare_training_resume import compare
from blackhole_training.qualify_public_streamed_evidence import qualify
from blackhole_training.summarize_streamed_training import summarize
from blackhole_training.verify_adapter_reload import verify
from blackhole_training.qualify_public_native_demo import add_data_worker_arguments


def run_stage(command, log):
    """Each stage launches a new public trainer process; failures stop the sequence."""
    with log.open("w") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"qualification stage exited {result.returncode}; see {log}")


def load(path):
    return json.loads(path.read_text())


def checkpoint_state_isolated(path):
    """Preserve the exact serialized-state verifier without a resident Torch parent."""
    result = subprocess.run([sys.executable,'-m','blackhole_training.hash_checkpoint_state',str(path)],
                            check=True,capture_output=True,text=True)
    state = json.loads(result.stdout)
    if not isinstance(state,dict) or not {'sha256','step','trainable','trainable_runtime_wrapper','optimizer_logical'} <= state.keys():
        raise ValueError('isolated checkpoint verifier returned incomplete state')
    return state


def require_native(metrics):
    execution = metrics.get("execution") or {}
    if (metrics.get("status") != "completed"
        or execution.get("actual_executor") != "resident_exact"
        or execution.get("fallback") is not None
        or (execution.get("resident") or {}).get("execution_family") != "streamed_resident"):
        raise ValueError("public stage did not complete through the streamed native candidate")


def require_runtime(evidence, expected_sha256):
    if (evidence.get("candidate_loaded") is not True or evidence.get("completed") is not True
        or evidence.get("sha256") != expected_sha256):
        raise ValueError("public stage lacks completion evidence for the selected PJRT binary")


def load_completed_stage(destination, plugin_sha256):
    """Read terminal on-disk evidence; never reuse a live model/PJRT process."""
    metrics = load(destination / "training_metrics.json")
    require_native(metrics)
    require_runtime(load(destination / "worker_pjrt_runtime.json"),plugin_sha256)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--separate-reference", action="store_true",
                        help="join a separately executed bounded oracle; never a candidate-only reference")
    parser.add_argument("--reference-runtime", type=Path,
                        help="required with --separate-reference: terminal oracle PJRT loading evidence")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pjrt-candidate", type=Path, required=True)
    parser.add_argument("--worker-timeout", type=int, default=1800)
    parser.add_argument("--completed-train", type=Path,
                        help="reuse completed train artifacts, still requiring a strict reference join; resume/reload remain fresh processes")
    add_data_worker_arguments(parser)
    args = parser.parse_args()
    if args.separate_reference != (args.reference_runtime is not None):
        parser.error('--separate-reference and --reference-runtime must be used together')
    reference = load(args.reference)
    if args.separate_reference:
        from blackhole_training.streamed_reference_only import summarize_reference_only
        authority = summarize_reference_only(reference, minimum_steps=20)
        steps = authority["reference_steps"]
    else:
        authority = summarize(reference, minimum_steps=20)
        steps = authority["exact_steps"]
    if reference.get("reference_parameter_order") != "model":
        parser.error("workflow requires a completed model-order reference")
    root = args.output.resolve()
    plugin_sha256 = hashlib.sha256(args.pjrt_candidate.read_bytes()).hexdigest()
    if args.reference_runtime is not None:
        require_runtime(load(args.reference_runtime),plugin_sha256)
    root.mkdir(parents=True, exist_ok=False)
    report = dict(scope="single_configuration_public_correctness_workflow", status="running",
        stages={}, stage_metrics={}, performance_accepted=False, family_complete=False,
        reference=str(args.reference.resolve()),
        reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        reference_execution_mode=("separate_process_bounded_oracle" if args.separate_reference
                                  else "paired_internal_exact"),
        pjrt_sha256=plugin_sha256,
        data_worker_request=dict(tokenization_workers=args.tokenization_workers,
                                 dataloader_workers=args.dataloader_workers))
    if args.reference_runtime is not None:
        report['reference_runtime'] = dict(path=str(args.reference_runtime.resolve()),
            sha256=hashlib.sha256(args.reference_runtime.read_bytes()).hexdigest())
    def publish():
        (root / "WORKFLOW.report.json").write_text(json.dumps(report, indent=2) + "\n")
    common = [sys.executable,"-m","blackhole_training.qualify_public_native_demo",
        "--model",reference["model"],"--rank",str(reference["rank"]),"--alpha",str(reference["alpha"]),
        "--max-sequence-length",str(reference["context_ceiling"]),
        "--train",str(args.train.resolve()),"--eval",str(args.eval.resolve()),
        "--audit","--eval-steps","8","--pjrt-candidate",str(args.pjrt_candidate.resolve()),
        "--worker-timeout",str(args.worker_timeout),
        "--tokenization-workers",str(args.tokenization_workers),
        "--dataloader-workers",str(args.dataloader_workers)]
    if not reference["use_rslora"]:
        common.append("--ordinary-lora")
    def execute(name, count, *extra):
        report["current_stage"] = name
        publish()
        reuse_artifacts = name == "train" and args.completed_train is not None
        destination = args.completed_train.resolve(strict=True) if reuse_artifacts else root / name
        if not reuse_artifacts:
            run_stage([*common,"--output",str(destination),"--steps",str(count),*extra], root / f"{name}.log")
        metrics = load_completed_stage(destination,plugin_sha256)
        report["stage_metrics"][name] = dict(path=str(destination / "training_metrics.json"),
            sha256=hashlib.sha256((destination / "training_metrics.json").read_bytes()).hexdigest(),
            runtime_source_hash=metrics["execution"]["resident"].get("runtime_source_hash"),
            existing_completed_artifacts=reuse_artifacts)
        publish()
        return destination, metrics
    def accept(name, result):
        (root / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        report["stages"][name] = result["status"]
        publish()
        if result["status"] != "accepted":
            raise ValueError(f"{name} failed its evidence gate")
    try:
        trained, metrics = execute("train", steps)
        accept("evolving", qualify(reference, metrics, minimum_steps=steps, require_model_order=True,
                                   separate_reference=args.separate_reference))
        split = steps // 2
        checkpoints = list((trained / "checkpoints").glob(f"checkpoint_step{split}_epoch*.pt"))
        if len(checkpoints) != 1:
            raise ValueError("expected exactly one public midpoint checkpoint")
        resumed, resumed_metrics = execute("resume", steps, "--resume-checkpoint", str(checkpoints[0]))
        checkpoint = checkpoint_state_isolated(trained / "checkpoints/final_model.pth")
        accept("resume", compare(metrics, resumed_metrics, split_step=split,
            authority_checkpoint=checkpoint,
            resumed_checkpoint=checkpoint_state_isolated(resumed / "checkpoints/final_model.pth")))
        reloaded, reload_metrics = execute("reload", 20, "--adapter", str(trained / "peft_adapter"))
        accept("reload", verify(reload_metrics, source_checkpoint=checkpoint,
            final_checkpoint=checkpoint_state_isolated(reloaded / "checkpoints/final_model.pth"), minimum_steps=20))
        report["status"] = "accepted"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        publish()
        raise
    publish()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
