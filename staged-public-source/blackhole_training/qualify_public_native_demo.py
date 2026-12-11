#!/usr/bin/env python3
"""Qualify a real public chat workload through native owners.

This is deliberately a public-API qualification rather than a kernel harness.
The model identifier is an input only; execution admission remains entirely
architecture- and geometry-driven inside tt-finetune.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_data_workers(value):
    if value == "auto":
        return value
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("workers must be auto or a non-negative integer") from error
    if count < 0:
        raise argparse.ArgumentTypeError("workers must be auto or a non-negative integer")
    return count


def add_data_worker_arguments(parser):
    parser.add_argument("--tokenization-workers", type=parse_data_workers, default="auto",
                        help="host qualification resource control; does not change data semantics")
    parser.add_argument("--dataloader-workers", type=parse_data_workers, default="auto",
                        help="0 avoids extra Python dataloader processes on bounded hosts")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--ordinary-lora", action="store_true",
                        help="use alpha/rank scaling instead of alpha/sqrt(rank)")
    parser.add_argument("--benchmark-timing", action="store_true",
                        help="observe compile counts outside step timing; disables intermediate save/eval, requires separate qualification")
    parser.add_argument("--max-sequence-length", type=int, default=4096)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--audit", action="store_true",
                        help="capture evolving state digests; this run is not a performance authority")
    parser.add_argument("--adapter", type=Path,
                        help="reload a PEFT export through the public model interface")
    parser.add_argument("--pjrt-candidate",type=Path,
                        help="qualify an explicit runtime binary without replacing the bundled plugin")
    parser.add_argument("--worker-timeout",type=int,default=1200)
    add_data_worker_arguments(parser)
    args = parser.parse_args()
    if args.benchmark_timing and (args.audit or args.steps < 24 or not args.pjrt_candidate
                                 or args.adapter or args.resume or args.resume_checkpoint or args.stop_after):
        parser.error("timing requires a fresh candidate run of at least 24 steps, without tensor audits or resume/reload")

    from tt_finetune import (
        DataConfig,
        FastTTModel,
        LoRAConfig,
        TTTrainer,
        TrainingArguments,
    )

    if args.pjrt_candidate:
        import sys
        from tt_finetune.backends.direct import DirectBlackholeBackend
        plugin = args.pjrt_candidate.resolve(strict=True)
        args.output.mkdir(parents=True,exist_ok=True)
        evidence = (args.output/"worker_pjrt_runtime.json").resolve()
        original = DirectBlackholeBackend._run_local
        def run_candidate(self,*,device,arguments,**kwargs):
            if device and arguments[:3] == ["python","-m","tt_finetune.worker"]:
                worker = ["tt_finetune.worker",*arguments[3:]]
                if args.benchmark_timing:
                    worker = ["blackhole_training.observe_public_step_timing","--output",
                              str((args.output/"step_timing_observer.json").resolve()),*worker]
                arguments = ["timeout","--kill-after=15s",str(args.worker_timeout),
                    sys.executable,"-m","blackhole_training.run_with_pjrt_candidate",
                    "--plugin",str(plugin),"--evidence",str(evidence),
                    *worker]
            return original(self,device=device,arguments=arguments,**kwargs)
        DirectBlackholeBackend._run_local = run_candidate

    model = FastTTModel.from_pretrained(
        args.model,
        max_seq_length=args.max_sequence_length,
    )
    if args.adapter is not None:
        from dataclasses import replace
        model = model.load_adapter(args.adapter)
        # PEFT reload correctly defaults to portable automatic execution.
        # This rehearsal explicitly selects the experimental executor while
        # retaining every imported numerical/topology field and adapter path.
        loaded_config = replace(model.adapter_config, backend="native_experimental",
                                scalable_full_projection=False, scalable_projection_strict=False)
        if (loaded_config.r != args.rank or loaded_config.lora_alpha != args.alpha
            or loaded_config.use_rslora != (not args.ordinary_lora)):
            raise ValueError("reloaded adapter does not match the requested LoRA scaling/rank/alpha contract")
        model = replace(model, lora=loaded_config, adapters=tuple(
            replace(item, adapter=loaded_config) if item.name == model.adapter_name else item
            for item in model.adapters))
    trainer = TTTrainer(
        model=model,
        train_dataset=args.train,
        eval_dataset=args.eval,
        adapter_config=None if args.adapter is not None else LoRAConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            use_rslora=not args.ordinary_lora,
            target_modules="auto_all_linear",
            backend="native_experimental",
        ),
        data_config=DataConfig(
            format="chat",
            assistant_only_loss=True,
            truncation=False,
            packing="auto",
            sequence_bucketing="auto",
            tokenization_workers=args.tokenization_workers,
            dataloader_workers=args.dataloader_workers,
            prefetch_batches=2,
        ),
        args=TrainingArguments(
            output_dir=str(args.output),
            run_name=f"public-native-{'lora' if args.ordinary_lora else 'rslora'}-r{args.rank}",
            max_steps=args.steps,
            num_train_epochs=1000,
            max_seq_length=args.max_sequence_length,
            per_device_train_batch_size=1,
            learning_rate=2.0e-4,
            weight_decay=0.01,
            max_grad_norm=1.0,
            lr_scheduler_type="constant",
            logging_steps=args.logging_steps,
            eval_steps=args.steps+1 if args.benchmark_timing else args.eval_steps,
            save_strategy="none" if args.benchmark_timing else "steps",
            save_steps=max(1, args.steps // 2),
            save_optimizer_state=True,
            runtime_mode="isolated",
            memory_mode="bf16",
            auto_smoke=False,
            auto_tune=False,
            audit_training_state=args.audit,
            seed=3407,
        ),
    )
    result = trainer.train(
        resume_from_checkpoint=(str(args.resume_checkpoint) if args.resume_checkpoint else args.resume),
        stop_after=args.stop_after,
    )
    # The direct public training path already performs the authoritative PEFT
    # export and returns it in ``TrainResult``.  Re-exporting to that same
    # non-empty directory only tests the overwrite guard, not adapter export.
    export_path = Path(result.adapter_dir)
    metrics = json.loads(Path(result.metrics_path).read_text())
    report = {
        "status": metrics.get("status"),
        "model": args.model,
        "rank": args.rank,
        "alpha": args.alpha,
        "use_rslora": not args.ordinary_lora,
        "max_sequence_length": args.max_sequence_length,
        "steps": args.steps,
        "stop_after": args.stop_after,
        "audit_requested": args.audit,
        "benchmark_timing_requested": args.benchmark_timing,
        "performance_authority": False,
        "evolving_audit_steps": len(metrics.get("resident_evolving_audit") or []),
        "execution": metrics.get("execution"),
        "native_lora": metrics.get("native_lora"),
        "native_grouped_mlp": metrics.get("native_grouped_mlp"),
        "native_composed_attention": metrics.get(
            "native_composed_attention"
        ),
        "peft_execution_paths": metrics.get("peft_execution_paths"),
        "data_pipeline": metrics.get("data_pipeline"),
        "step_sequence_lengths": metrics.get("step_sequence_lengths"),
        "step_useful_tokens": metrics.get("step_useful_tokens"),
        "step_padded_tokens": metrics.get("step_padded_tokens"),
        "step_e2e_summary": metrics.get("step_e2e_summary"),
        "steady_step_e2e_summary": metrics.get(
            "steady_step_e2e_summary"
        ),
        "compile": metrics.get("compile"),
        "training_losses": metrics.get("step_losses"),
        "validation": {
            "initial_loss": metrics.get("initial_validation_loss"),
            "history": metrics.get("validation_history", []),
            "final_loss": metrics.get("final_validation_loss"),
        },
        "adapter_export": str(export_path),
        "metrics_path": str(result.metrics_path),
    }
    report_path = args.output / "PUBLIC_NATIVE_DEMO.report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    expected_status = "interrupted" if args.stop_after and args.stop_after < args.steps else "completed"
    return 0 if metrics.get("status") == expected_status else 2


if __name__ == "__main__":
    raise SystemExit(main())
