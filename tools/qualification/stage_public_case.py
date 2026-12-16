"""Stage one pinned request for the clean installed runner without copying plan artifacts."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from run_public_case import digest, write


def verified(reference):
    path = Path(reference["path"])
    if digest(path) != reference["sha256"]:
        raise ValueError(f"Frozen input bytes differ: {path}")
    return path


def tokenizer_files_at(source):
    names = {"added_tokens.json", "chat_template.jinja", "merges.txt", "special_tokens_map.json",
             "spiece.model", "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json",
             "vocab.txt"}
    return sorted(path for path in source.iterdir() if path.name in names)


def copy_tokenizer(source, target):
    target.mkdir(parents=True, exist_ok=True)
    records = {}
    for asset in tokenizer_files_at(source):
        content = asset.resolve(strict=True)
        shutil.copy2(content, target / asset.name)
        records[asset.name] = {"sha256": digest(content), "bytes": content.stat().st_size}
    if "tokenizer_config.json" not in records and "tokenizer.json" not in records:
        raise ValueError(f"Tokenizer assets incomplete: {source}")
    return records


def build_stage(ledger, case, destination, *, snapshot_override=None, tokenizer_snapshot=None):
    index = json.loads(ledger.read_text())
    row, = (entry for entry in index["rows"] if entry["case"] == case)
    original = json.loads(verified(row["request"]).read_text())
    dataset = verified(row["dataset"])
    public_yaml = row.get("entry_point") == "SFTTrainer.from_yaml"
    if public_yaml and "training" not in original:
        raise ValueError("Missing original public YAML training section")
    if "training" in original:
        if (set(original) != {"model", "tokenizer", "training", "adapter", "data", "train_dataset"}
                or Path(original["train_dataset"]).resolve() != dataset.resolve()
                or original["model"]["name_or_path"] != row["checkpoint"]
                or original["model"]["revision"] != row["revision"]
                or original["model"]["max_seq_length"] != original["training"]["max_seq_length"]
                or original["model"]["dtype"] != "bfloat16"):
            raise ValueError("The archived public YAML does not match the pinned request and input")
        original = dict(model=original["model"], tokenizer=original["tokenizer"],
                        args=original["training"], adapter_config=original["adapter"],
                        data_config=original["data"])
    snapshot = (snapshot_override or Path(row["candidate_snapshot_path"])).resolve(strict=True)
    if snapshot.name != row["revision"]:
        raise ValueError("Local snapshot revision differs from the frozen request")

    expected = {weight["sha256"] for weight in row["weight_pins"]}
    model_files = {}
    found = set()
    for item in sorted(snapshot.iterdir()):
        if not item.is_file() or item.suffix not in {".json", ".safetensors", ".bin", ".py", ".txt", ".model", ".jinja"}:
            continue
        source = item.resolve(strict=True)
        if item.suffix in {".safetensors", ".bin"}:
            if source.name not in expected and item.is_symlink():
                continue
            sha = digest(source)
            if sha not in expected:
                if item.is_symlink():
                    raise ValueError(f"Checkpoint bytes differ from their snapshot identity: {item.name}")
                continue
            found.add(sha)
        else:
            sha = digest(source)
        model_files[item.name] = dict(source=source, sha256=sha, bytes=source.stat().st_size)
    if not expected or "config.json" not in model_files:
        raise ValueError(f"Pinned checkpoint config or expected weight inventory missing: {snapshot}")
    if found != expected:
        raise ValueError(f"Pinned weights absent from {snapshot}: {', '.join(sorted(expected - found))}")

    for pin in row["weight_pins"]:
        if "filename" in pin:
            shard = model_files.get(pin["filename"])
            if not shard or any(shard[key] != pin[key] for key in ("sha256", "bytes")):
                raise ValueError(f"Frozen shard has changed: {pin['filename']}")

    model_options = dict(original["model"]) if isinstance(original["model"], dict) else {}
    model_options.pop("name_or_path", None)
    model_options.update(max_seq_length=original["args"]["max_seq_length"], dtype="bfloat16")
    if model_options.get("revision", row["revision"]) != row["revision"]:
        raise ValueError("Conflicting model revision in source request")
    model_options.pop("revision", None)
    settings = dict(original["args"])
    settings.pop("compile_cache_dir")
    settings.pop("output_dir")
    if settings.get("backend", "auto") != "auto" or settings.get("runtime_mode", "isolated") != "isolated":
        raise ValueError("Frozen request requires an explicit backend or nonisolated runtime")

    tokenizer = original.get("tokenizer")
    if tokenizer is not None:
        tokenizer = dict(tokenizer) if isinstance(tokenizer, dict) else {"name_or_path": tokenizer}
        if (tokenizer["name_or_path"] == row["checkpoint"]
                and tokenizer.get("revision") == row["revision"]):
            tokenizer_assets = snapshot
            tokenizer_target = None
        elif Path(tokenizer["name_or_path"]).is_absolute():
            tokenizer_assets = Path(tokenizer["name_or_path"])
            tokenizer["name_or_path"] = "tokenizer"
            tokenizer["staged_local_path"] = True
            tokenizer_target = destination / "tokenizer"
        else:
            revision = tokenizer.get("revision")
            if tokenizer_snapshot is None or tokenizer_snapshot.name != revision:
                raise ValueError("Separate saved tokenizer requires its exact pinned snapshot")
            tokenizer_assets = tokenizer_snapshot
            tokenizer_target = destination / "huggingface/hub" / (
                "models--" + tokenizer["name_or_path"].replace("/", "--")
            ) / "snapshots" / revision
    repo = "models--" + row["checkpoint"].replace("/", "--")
    relative_snapshot = Path("huggingface/hub") / repo / "snapshots" / row["revision"]
    destination.mkdir(parents=True, exist_ok=False)
    for name, item in model_files.items():
        target = destination / relative_snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix in {".safetensors", ".bin"}:
            subprocess.run(["cp", "--reflink=always", "--", str(item["source"]), str(target)],
                           check=True, capture_output=True, text=True)
        else:
            shutil.copy2(item["source"], target)
    tokenizer_files = None
    if tokenizer is not None and tokenizer_target is not None:
        tokenizer_files = copy_tokenizer(tokenizer_assets, tokenizer_target)
    shutil.copy2(dataset, destination / "training.jsonl")
    public_runner = destination / "run_public_case.py"
    shutil.copy2(Path(__file__).with_name(public_runner.name), public_runner)
    request = destination / "REQUEST.json"
    write(request, dict(case=case, checkpoint=row["checkpoint"], revision=row["revision"],
                        distribution_version=index["distribution_version"], frozen_commit=index["frozen_commit"],
                        model_options=model_options, tokenizer=tokenizer, dataset="training.jsonl",
                        public_yaml=public_yaml,
                        args=settings, adapter_config=original["adapter_config"],
                        data_config=original["data_config"]))
    write(destination / "INPUTS.json", dict(
        request_sha256=digest(request), dataset_sha256=row["dataset"]["sha256"],
        baseline_request_sha256=row["request"]["sha256"], snapshot=str(relative_snapshot),
        runner_sha256=digest(public_runner),
        model_files={name: {key: value for key, value in item.items() if key != "source"}
                     for name, item in model_files.items()},
        tokenizer_files=tokenizer_files, historical_references_available_to_training=False,
    ))


def stage(ledger, case, destination, *, snapshot_override=None, tokenizer_snapshot=None):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".stage-") as scratch:
        stage_root = Path(scratch) / case
        build_stage(ledger, case, stage_root, snapshot_override=snapshot_override,
                    tokenizer_snapshot=tokenizer_snapshot)
        if destination.exists():
            raise FileExistsError(destination)
        stage_root.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("case")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--tokenizer-snapshot", type=Path)
    options = parser.parse_args()
    stage(options.ledger, options.case, options.destination.resolve(), snapshot_override=options.snapshot,
          tokenizer_snapshot=options.tokenizer_snapshot)
