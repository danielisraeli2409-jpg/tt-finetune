"""Small command-line surface for installation checks and YAML training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    import sys
    from ._diagnostics import describe
    from ._terminal import Console

    argv = sys.argv[1:]
    debug = "--debug" in argv
    if debug:
        argv.remove("--debug")
    console = Console()
    try:
        _run(argv)
    except KeyboardInterrupt:
        console.write("TT-Finetune interrupted. Check the last saved checkpoint before resuming.\n")
        raise SystemExit(130) from None
    except Exception as error:
        if debug:
            raise
        notes = getattr(error, "__notes__", ())
        message = next((n for n in reversed(notes) if n.startswith("TT-Finetune  |  ")), None)
        message = message or describe(error, command=argv[0] if argv else None)
        title, _, body = message.partition("\n")
        console.write(console.paint("✗ " + title, "error") + "\n" + body +
                      "\n  Traceback     Repeat the command with --debug for full details.\n")
        raise SystemExit(1) from None


def _run(argv):
    if argv and argv[0] == "data":
        from .text_data.cli import main as data_main

        data_main(argv[1:])
        return
    parser = argparse.ArgumentParser(prog="tt-finetune")
    parser.add_argument("--debug", action="store_true", help="show full Python tracebacks")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "data", help="prepare, inspect and validate text datasets on CPU"
    )
    doctor = commands.add_parser("doctor", help="check the Blackhole runtime")
    doctor.add_argument("--workspace")
    doctor.add_argument("--json", action="store_true")
    doctor.add_argument(
        "--smoke",
        action="store_true",
        help="compile and execute a tiny operation on the attached device",
    )
    train = commands.add_parser("train", help="train from a public YAML file")
    train.add_argument("config", type=Path)
    train.add_argument("--workspace")
    train.add_argument("--resume", nargs="?", const=True, default=False)
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise public CPU data preparation without opening a device",
    )
    train.add_argument(
        "--limit", type=int, default=1000, help="bounded CPU dry-run inspection rows"
    )
    supports = commands.add_parser(
        "supports", help="query static model/geometry support without compiling"
    )
    supports.add_argument("model")
    supports.add_argument("--rank", type=int, default=8)
    supports.add_argument("--batch-size", type=int, default=1)
    supports.add_argument("--sequence-length", type=int, default=128)
    supports.add_argument("--targets", nargs="+")
    supports.add_argument("--precision", choices=["bfloat16", "bf16", "torch.bfloat16"], default="bfloat16")
    supports.add_argument(
        "--adapter-type",
        choices=["lora", "ia3", "rslora", "dora", "lora_plus"],
        default="lora",
    )
    supports.add_argument(
        "--feedforward-targets", nargs="+", default=["ia3_feedforward"]
    )
    supports.add_argument("--use-rslora", action="store_true")
    supports.add_argument("--use-dora", action="store_true")
    supports.add_argument("--lora-dropout", type=float, default=0.0)
    supports.add_argument(
        "--lora-bias", choices=["none", "all", "lora_only"], default="none"
    )
    supports.add_argument("--lora-plus-lr-ratio", type=float)
    supports.add_argument("--layers-to-transform", nargs="+", type=int)
    supports.add_argument(
        "--memory-mode", choices=["auto", "bf16"],
        default="auto",
    )
    supports.add_argument("--revision")
    supports.add_argument("--trust-remote-code", action="store_true")
    cache = commands.add_parser(
        "cache", help="inspect measured execution-plan profiles"
    )
    cache.add_argument("--workspace")
    cache.add_argument("--path", type=Path)
    cache.add_argument("--json", action="store_true")
    adapter = commands.add_parser(
        "adapter", help="inspect or merge a standard PEFT adapter"
    )
    adapter_commands = adapter.add_subparsers(dest="adapter_command", required=True)
    inspect = adapter_commands.add_parser("inspect")
    inspect.add_argument("path", type=Path)
    merge = adapter_commands.add_parser("merge")
    merge.add_argument("path", type=Path)
    merge.add_argument("--base-model", required=True)
    merge.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "doctor":
        from .environment import RuntimeEnvironment, host_data_dependencies

        environment = RuntimeEnvironment.discover(args.workspace)
        payload = {
            **environment.to_dict(),
            "host_data_dependencies": host_data_dependencies(),
        }
        if args.smoke and environment.ready:
            from .environment import run_device_smoke

            payload["device_smoke"] = run_device_smoke()
            if payload["device_smoke"]["status"] != "passed":
                payload["ready"] = False
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("tt-finetune runtime:", "ready" if payload["ready"] else "not ready")
            print("mode:", environment.runtime_mode or "none")
            print("python:", environment.runtime_python or "none")
            if args.smoke:
                smoke = payload.get("device_smoke", {})
                print("device smoke:", smoke.get("status", "not run"))
                if smoke.get("error"):
                    print("-", smoke["error"])
            for problem in environment.problems:
                print("-", problem)
        raise SystemExit(0 if payload["ready"] else 1)

    if args.command == "supports":
        from .config import IA3Config, LoRAConfig
        from .trainer import SFTTrainer

        if args.targets is None:
            targets = IA3Config.target_modules if args.adapter_type == "ia3" else LoRAConfig.target_modules
        else:
            targets = args.targets[0] if len(args.targets) == 1 else args.targets
        feedforward = (
            args.feedforward_targets[0]
            if len(args.feedforward_targets) == 1 else args.feedforward_targets
        )
        result = SFTTrainer.supports(
            model=args.model,
            rank=args.rank,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            target_modules=targets,
            adapter_type=args.adapter_type,
            feedforward_modules=feedforward,
            use_rslora=args.use_rslora,
            use_dora=args.use_dora,
            lora_dropout=args.lora_dropout,
            lora_bias=args.lora_bias,
            lora_plus_lr_ratio=args.lora_plus_lr_ratio,
            layers_to_transform=args.layers_to_transform,
            precision=args.precision,
            memory_mode=args.memory_mode,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
        )
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
        raise SystemExit(0 if result.supported else 2)

    if args.command == "cache":
        from .runtime.autotuner import ExecutionProfileCache

        root = (
            Path(
                args.workspace
                or os.environ.get("TT_FINETUNE_WORKSPACE")
                or Path.home() / ".cache/tt-finetune/workspace"
            )
            .expanduser()
            .resolve()
        )
        path = (
            args.path.expanduser().resolve()
            if args.path is not None
            else root / "generated/profiles/profiles.json"
        )
        payload = {
            **ExecutionProfileCache(path).describe(),
            "executable_persistence": {
                "cross_process_deserialization": False,
                "same_process_reuse": True,
                "reason": (
                    "the installed PJRT runtime does not expose safe "
                    "executable deserialization"
                ),
            },
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Measured profiles: {payload['profile_count']}")
            print(f"Cache: {payload['cache_path']}")
            for item in payload["entries"]:
                print(
                    f"- {item['profile_key']} | "
                    f"{item['graph_partition']} | "
                    f"{item['median_ms']} ms | compile estimate "
                    f"{item.get('estimated_compile_seconds')} s"
                )
            print(
                "Cross-process executable deserialization: unavailable; "
                "measured plans and same-process executables remain reusable"
            )
        return

    if args.command == "adapter":
        from .adapters import inspect_adapter, merge_adapter

        if args.adapter_command == "inspect":
            print(json.dumps(inspect_adapter(args.path).to_dict(), indent=2))
            return
        output = merge_adapter(
            base_model=args.base_model,
            adapter=args.path,
            output_dir=args.output,
        )
        print(json.dumps({"merged_model": str(output)}, indent=2))
        return

    from .trainer import SFTTrainer

    trainer = SFTTrainer.from_yaml(
        args.config, **({"workspace": args.workspace} if args.workspace else {})
    )
    if args.dry_run:
        print(json.dumps(trainer.data_plan(max_records=args.limit), indent=2))
        return
    import sys
    from contextlib import redirect_stdout

    # Keep the CLI result on stdout even with verbose backend logging.
    with redirect_stdout(sys.stderr):
        result = trainer.train(resume_from_checkpoint=args.resume)
    print(
        json.dumps(
            {
                "output_dir": str(result.output_dir),
                "adapter_dir": str(result.adapter_dir),
                "metrics": str(result.metrics_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
