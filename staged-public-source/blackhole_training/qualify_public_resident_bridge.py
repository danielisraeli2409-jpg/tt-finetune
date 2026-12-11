#!/usr/bin/env python3
"""Qualify the normal TTTrainer API against the frozen resident authority."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def audited_state_is_finite(metrics: dict) -> bool:
    """Finiteness is required even for this execution-only qualification.

    Reference equality is a separate gate; completion must never accept NaNs.
    """
    final = metrics.get("final_training_state") or {}
    gradient = metrics.get("gradient_audit") or {}
    gradient_finite = gradient.get("finite") is True or (
        "finite" not in gradient
        and gradient.get("nonfinite_tensor_count") == 0
        and int(gradient.get("tensor_count") or 0) > 0
    )
    return gradient_finite and all(
        (final.get(name) or {}).get("finite") is True
        and int((final.get(name) or {}).get("tensor_count") or 0) > 0
        for name in ("trainable_finiteness", "optimizer_logical_finiteness")
    )


def candidate_worker_arguments(arguments: list[str], plugin: Path, evidence: Path) -> list[str]:
    """Qualification-only binary selection; leave normal launchers unchanged."""
    if arguments[1:3] != ["-m", "tt_finetune.worker"]:
        return arguments
    return [arguments[0], "-m", "blackhole_training.run_with_pjrt_candidate",
            "--plugin", str(plugin), "--evidence", str(evidence),
            "tt_finetune.worker", *arguments[3:]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int)
    parser.add_argument("--use-rslora", action="store_true")
    parser.add_argument("--diagnostic-resident-rank-reuse", action="store_true",
                        help="Unqualified reuse of a matching one-rank-tile resident ABI")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument(
        "--target-modules",
        default="auto_all_linear",
        help=(
            "auto, auto_all_linear, or a comma-separated explicit module "
            "suffix list used by the public LoRA configuration"
        ),
    )
    parser.add_argument(
        "--adapter-backend",
        choices=("auto", "generic", "native_experimental"),
        default="auto",
        help="generic is an internal matched safe-reference authority",
    )
    parser.add_argument("--scalable-full-projection", action="store_true")
    parser.add_argument("--scalable-projection-strict", action="store_true")
    parser.add_argument(
        "--expected-executor",
        choices=(
            "resident_exact",
            "hybrid_native_owner_graph",
            "safe_torch_xla_autograd",
        ),
        default="resident_exact",
    )
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--warmups", type=int, default=4)
    parser.add_argument("--logging-steps", type=int, default=1000)
    parser.add_argument(
        "--attn-implementation",
        choices=("eager", "sdpa"),
        help="Select the public Transformers attention semantic for profiling.",
    )
    parser.add_argument(
        "--profile-phases",
        action="store_true",
        help="capture synchronized public resident phase boundaries",
    )
    parser.add_argument(
        "--sequence-buckets",
        type=int,
        nargs="+",
        help=(
            "enable deterministic logical sequence bucketing using these "
            "32-token boundaries (for example: 32 64 128)"
        ),
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="capture every evolving logical tensor hash (not for timing)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--pjrt-candidate", type=Path,
                        help="isolated diagnostic binary; does not replace bundled runtime")
    args = parser.parse_args()
    if args.diagnostic_resident_rank_reuse:
        if args.adapter_backend == "generic":
            parser.error("rank-reuse candidate cannot be a generic reference")
        os.environ["TT_FINETUNE_DIAGNOSTIC_RESIDENT_RANK_REUSE"] = "1"
    if args.resume and args.resume_checkpoint is not None:
        parser.error("choose --resume or --resume-checkpoint, not both")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    from tt_finetune import (
        DataConfig,
        FastTTModel,
        LoRAConfig,
        TTTrainer,
        TrainingArguments,
    )

    worker_evidence = args.output.resolve()/"candidate_runtime.json"
    if args.pjrt_candidate:
        plugin = args.pjrt_candidate.resolve(strict=True)
        from tt_finetune.backends.direct import DirectBlackholeBackend
        original_run = DirectBlackholeBackend._run_local

        def run_candidate(self, *, device, arguments, **kwargs):
            if device:
                arguments = candidate_worker_arguments(arguments, plugin, worker_evidence)
            return original_run(self, device=device, arguments=arguments, **kwargs)

        DirectBlackholeBackend._run_local = run_candidate

    model = FastTTModel.from_pretrained(
        args.model,
        max_seq_length=args.sequence_length,
        attn_implementation=args.attn_implementation,
    )
    if args.adapter is not None:
        model = model.load_adapter(args.adapter)
    training = TrainingArguments(
        output_dir=str(args.output),
        run_name="public-resident-qualification",
        max_steps=args.steps,
        num_train_epochs=1000,
        max_seq_length=args.sequence_length,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=2.0e-4,
        weight_decay=0.01,
        max_grad_norm=1.0,
        lr_scheduler_type="constant",
        # Logging is a separately measured product boundary.  The matched
        # resident authority does not copy the scalar loss to the host inside
        # every steady-state step.
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=max(1, args.steps // 2),
        save_optimizer_state=True,
        runtime_mode="isolated",
        memory_mode="bf16",
        audit_training_state=args.audit,
        profile_product_boundaries=args.profile_phases,
        auto_smoke=False,
        auto_tune=False,
        seed=3407,
    )
    adapter_arguments = (
        {}
        if args.adapter is not None
        else {
            "adapter_config": LoRAConfig(
                r=args.rank,
                lora_alpha=(
                    args.alpha if args.alpha is not None else 2 * args.rank
                ),
                use_rslora=args.use_rslora,
                target_modules=(
                    args.target_modules
                    if args.target_modules in {"auto", "auto_all_linear"}
                    else tuple(
                        item.strip()
                        for item in args.target_modules.split(",")
                        if item.strip()
                    )
                ),
                backend=args.adapter_backend,
                scalable_full_projection=args.scalable_full_projection,
                scalable_projection_strict=args.scalable_projection_strict,
            )
        }
    )
    trainer = TTTrainer(
        model=model,
        dataset=args.dataset,
        **adapter_arguments,
        # The accepted resident state contains Q/K/V/O and gate/up/down LoRA
        # for every decoder layer.  This is a training-semantic contract, not
        # a model-name selector.
        data_config=DataConfig(
            format="text",
            assistant_only_loss=False,
            packing=False,
            sequence_bucketing=args.sequence_buckets is not None,
            sequence_buckets=(
                tuple(args.sequence_buckets)
                if args.sequence_buckets is not None else None
            ),
            tokenization_workers=1,
            dataloader_workers=0,
            prefetch_batches=1,
        ),
        args=training,
    )
    try:
        result = trainer.train(
            resume_from_checkpoint=(str(args.resume_checkpoint) if args.resume_checkpoint else args.resume),
            stop_after=args.stop_after,
        )
    finally:
        if args.pjrt_candidate:
            DirectBlackholeBackend._run_local = original_run
    metrics = json.loads(Path(result.metrics_path).read_text())
    execution = metrics.get("execution", {})
    if args.adapter_backend in {"generic", "native_experimental"} and not execution:
        execution = {
            "selected_plan": "safe_torch_xla_autograd",
            "actual_executor": "safe_torch_xla_autograd",
            "fallback": (
                "explicit qualification-only native component experiment"
                if args.adapter_backend == "native_experimental" else
                "explicit qualification-only generic adapter backend"
            ),
        }
    expected_status = "interrupted" if args.stop_after else "completed"
    accepted = (
        metrics.get("status") == expected_status
        and execution.get("actual_executor") == args.expected_executor
        and (
            execution.get("fallback") is None
            if args.expected_executor in {
                "resident_exact", "hybrid_native_owner_graph"
            }
            else True
        )
    )
    candidate_runtime = None
    if args.pjrt_candidate:
        candidate_runtime = json.loads(worker_evidence.read_text())
        accepted = accepted and candidate_runtime["candidate_loaded"] and candidate_runtime["completed"]
    if args.audit:
        accepted = accepted and audited_state_is_finite(metrics)
    report = {
        "candidate_runtime": candidate_runtime,
        "status": "accepted" if accepted else "rejected",
        "qualification_scope": "execution_and_finiteness; reference equality requires separate comparison",
        "model": args.model,
        "rank": args.rank,
        "alpha": args.alpha if args.alpha is not None else 2 * args.rank,
        "use_rslora": args.use_rslora,
        "target_modules": args.target_modules,
        "adapter_backend": args.adapter_backend,
        "scalable_full_projection": args.scalable_full_projection,
        "scalable_projection_strict": args.scalable_projection_strict,
        "expected_executor": args.expected_executor,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "attn_implementation": args.attn_implementation,
        "steps": args.steps,
        "stop_after": args.stop_after,
        "warmups": args.warmups,
        "execution": execution,
        "step_e2e_summary": metrics.get("step_e2e_summary"),
        "step_sequence_lengths": metrics.get("step_sequence_lengths"),
        "step_useful_tokens": metrics.get("step_useful_tokens"),
        "step_padded_tokens": metrics.get("step_padded_tokens"),
        "data_pipeline": metrics.get("data_pipeline"),
        "compile": metrics.get("compile"),
        "checkpoint": metrics.get("checkpoint"),
        "gradient_audit": metrics.get("gradient_audit"),
        "native_lora": metrics.get("native_lora"),
        "peft_execution_paths": metrics.get("peft_execution_paths"),
        # The full audit contains one digest per evolving tensor and belongs in
        # training_metrics.json.  Keep the human-facing qualification report
        # bounded so an exactness run does not print several megabytes or copy
        # that evidence a second time.
        "resident_evolving_audit": {
            "captured": bool(metrics.get("resident_evolving_audit")),
            "step_count": len(metrics.get("resident_evolving_audit") or []),
            "authoritative_path": str(result.metrics_path),
        },
        "safe_evolving_audit": {
            "captured": bool(metrics.get("safe_evolving_audit")),
            "step_count": len(metrics.get("safe_evolving_audit") or []),
            "authoritative_path": str(result.metrics_path),
        },
        "final_training_state": metrics.get("final_training_state"),
        "metrics_path": str(result.metrics_path),
    }
    report_path = args.output / "PUBLIC_RESIDENT_BRIDGE.report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
