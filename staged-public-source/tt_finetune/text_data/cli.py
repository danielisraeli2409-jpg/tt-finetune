"""CPU-only commands, also available as ``tt-finetune data ...``."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

from .core import DataError, dumps, write_json


def parser():
    root = argparse.ArgumentParser(
        prog="tt-finetune data",
        description="CPU-only text preparation; never opens a device",
    )
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("templates", help="list frozen text templates")
    for name in ("inspect", "preview", "prepare"):
        cmd = commands.add_parser(name)
        cmd.add_argument("source")
        cmd.add_argument("--tokenizer", required=True)
        cmd.add_argument("--tokenizer-revision")
        cmd.add_argument("--revision")
        cmd.add_argument("--split", default="train")
        cmd.add_argument("--name")
        cmd.add_argument("--config", type=Path, help="DataConfig JSON file")
        cmd.add_argument("--sequence-length", type=int, default=128)
        cmd.add_argument("--batch-size", type=int, default=1)
        cmd.add_argument("--limit", type=int, default=1000)
        cmd.add_argument(
            "--count-records",
            action="store_true",
            help="also count all rows in a finite source using bounded memory",
        )
        cmd.add_argument("--output", type=Path)
        cmd.add_argument("--local-files-only", action="store_true")
        cmd.add_argument(
            "--dry-run",
            action="store_true",
            help="inspect the full CPU pipeline without exporting or executing training",
        )
    recipe = commands.add_parser("recipe")
    recipe.add_argument("path", type=Path)
    recipe.add_argument("--output", type=Path)
    recipe.add_argument("--dry-run", action="store_true")
    recipe.add_argument("--limit", type=int, default=3)
    convert = commands.add_parser("convert")
    convert.add_argument("source")
    convert.add_argument("--format", default="auto")
    convert.add_argument("--target", default="messages")
    convert.add_argument("--output", required=True, type=Path)
    convert.add_argument("--limit", type=int, default=10000)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    from . import DataRecipe, load_dataset, prepare_data, list_chat_templates
    from ..config import DataConfig

    if args.command == "templates":
        print(dumps(list_chat_templates()))
        return
    if args.command == "recipe":
        recipe = DataRecipe.from_file(args.path)
        if args.dry_run or args.output is None:
            print(
                dumps(
                    {
                        "recipe": recipe.fingerprint,
                        "preview": recipe.preview(args.limit),
                    }
                )
            )
        else:
            print(dumps({"export": str(recipe.export(args.output))}))
        return
    if args.command == "convert":
        from .schema import normalize_record, convert_record

        config = DataConfig(format=args.format)
        ds = (
            load_dataset(args.source)
            .take(args.limit)
            .map(
                lambda row: convert_record(normalize_record(row, config), args.target)[
                    0
                ],
                fingerprint={"convert": args.target, "format": args.format},
            )
        )
        print(dumps({"export": str(ds.export(args.output))}))
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        revision=args.tokenizer_revision,
        local_files_only=args.local_files_only,
        trust_remote_code=False,
    )
    from ..public_config import read_config
    config = DataConfig.from_object(read_config(args.config) if args.config else {})
    source = load_dataset(
        args.source,
        revision=args.revision,
        split=args.split,
        name=args.name,
        streaming=True,
    )
    plan = prepare_data(
        source,
        tokenizer,
        config,
        max_seq_length=args.sequence_length,
        batch_size=args.batch_size,
        sample_limit=args.limit,
    )
    if args.command == "prepare" and not args.dry_run:
        if args.output is None:
            raise DataError("prepare requires --output or --dry-run")
        output = plan.export(args.output)
        write_json(str(output) + ".plan.json", plan.contract, overwrite=False)
        print(dumps({"output": str(output), "plan": plan.fingerprint}))
        return
    from .inspection import measure_batches

    result = plan.inspect(
        max_records=args.limit,
        preview=3 if args.command == "preview" else 1,
        count_records=args.count_records,
    )
    if not result["malformed_records"]:
        result["actual_cpu_batches"] = measure_batches(
            plan, max_batches=min(args.limit, 100)
        )
    if args.output:
        write_json(args.output, result, overwrite=False)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["malformed_records"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
