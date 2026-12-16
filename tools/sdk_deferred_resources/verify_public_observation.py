"""Audit public replay against development artifacts. Never qualifies an independent reference."""
import argparse
import json
import math
import struct
from pathlib import Path

from verify_training_placement import audit_execution, check, digest, read


def verify_local_tokenizer(request, original, installed_stage, stage):
    """Normalize a relocated tokenizer only after checking the complete staged asset set."""
    staged = read(installed_stage / "REQUEST.json").get("tokenizer") or {}
    if staged.get("staged_local_path") is not True:
        return
    from stage_public_case import tokenizer_files_at

    target = installed_stage / "tokenizer"
    source = Path(original["tokenizer"]["name_or_path"])
    pins = stage["tokenizer_files"]
    check(staged["name_or_path"] == "tokenizer" and source.is_absolute()
          and request["tokenizer"]["name_or_path"] == str(target)
          and not target.is_symlink() and target.is_dir()
          and pins and set(pins) == {f.name for f in target.iterdir()}
          == {f.name for f in tokenizer_files_at(source)}
          and {"tokenizer_config.json", "tokenizer.json"}.intersection(pins),
          "Local tokenizer asset set or path changed")
    for name, pin in pins.items():
        local = target / name
        reference = source / name
        check(local.is_file() and not local.is_symlink() and reference.is_file()
              and local.stat().st_size == reference.stat().st_size == pin["bytes"]
              and digest(local) == digest(reference) == pin["sha256"],
              f"Tokenizer identity mismatch for {name}")
    request["tokenizer"]["name_or_path"] = original["tokenizer"]["name_or_path"]


def observe(output, previous, export, frozen, original, *, installed_stage=None):
    trial = output / "training"
    source = trial / "recording/bound"
    exe = trial / "execution"
    old = previous / "execution"
    tape = Path(read(source / "INPUT.json")["inputs"]["path"])
    proof, metrics = audit_execution(source, trial, tape.parents[1] / "request.json")
    final = read(output / "PUBLIC_FIT_RESULT.json")
    original_request = read(original)
    input_record = read(frozen)
    check(final["status"] == "returned" and final["public_train_called"] and proof["public_request"],
          "Public API did not complete")
    check(digest(original) == input_record["frozen_sha256"], "Original request changed")
    if installed_stage is None:
        request = read(output / "REQUEST.yaml")
        check(request == final["request"], "Public request mismatch")
    else:
        relocation = output / 'relocated.yaml'
        request = read(relocation)
        stage = read(installed_stage / "INPUTS.json")
        check(final["entry_point"] == "SFTTrainer.from_yaml"
              and digest(relocation) == final["relocated_sha256"]
              and final["request_sha256"] == stage["request_sha256"] == digest(installed_stage / "REQUEST.json")
              and final["dataset_sha256"] == stage["dataset_sha256"] == input_record["dataset_sha256"]
              and stage["baseline_request_sha256"] == input_record["frozen_sha256"]
              and not stage["historical_references_available_to_training"],
              "Unverified installed request relocation")
        verify_local_tokenizer(request, original_request, installed_stage, stage)
        for config in (request, original_request):
            check(digest(Path(config.pop('train_dataset'))) == input_record["dataset_sha256"],
                  "Dataset bytes changed")
    for key in ("output_dir", "compile_cache_dir"):
        request["training"].pop(key, None)
        original_request["training"].pop(key, None)
    check(request == original_request, "Public request differs from frozen input")
    steps = proof["updates"]
    check(steps == request["training"]["max_steps"] == 5, "Different training horizon")
    frames = tape.with_name("frames.bin")
    check(digest(tape) == read(source / "INPUT.json")["inputs"]["sha256"]
          and frames.stat().st_size == input_record["frames_bytes"]
          and digest(frames) == input_record["frames_sha256"], "Different training frames")
    check(metrics["prepared_data_state"]["cursor"]["optimizer_step"] == steps, "Cursor mismatch")
    debug = read(exe / "NATIVE_STEP_WORDS.bin.REUSE_DEBUG.json")
    rows = [r for r in metrics["boundary_checks"] if r["scope"] == "EVOLVING_TRAINING_LOSS_ONLY"]
    losses = []
    for i, (row, word) in enumerate(zip(rows, debug["raw_loss_ledger_words"], strict=True)):
        check(row["step"] == i + 1 and row["bytes"] in (2, 4) and row["finite"], "Invalid observation")
        bits = word if row["bytes"] == 4 else (word & 65535) << 16
        losses.append(struct.unpack("<f", struct.pack("<I", bits))[0])
    check(len(losses) == debug["committed_epochs"] == steps and all(map(math.isfinite, losses)), "Invalid losses")
    matches = {}
    for suffix in ("", ".FORWARD_SNAPSHOT.bin", ".TERMINAL_STATE.bin"):
        name = "NATIVE_STEP_WORDS.bin" + suffix
        check((exe / name).stat().st_size > 0, "Empty training artifact")
        matches[name] = [digest(root / name) for root in (old, exe)]
    adapter = "adapter_model.safetensors"
    matches[adapter] = [digest(root / adapter) for root in (export / "peft_adapter", trial / "peft_adapter")]
    check(matches[adapter][-1] == digest(output / "adapter" / adapter), "Public export mismatch")
    prior = read(old / "native_program_metrics.json")
    return dict(**proof, independent_numerical_qualification=False, performance_qualification=False,
                gradient_dump=False, development_artifact_matches={k: a == b for k, (a, b) in matches.items()},
                previous_current_sha256=matches, raw_losses=debug["raw_loss_ledger_words"], losses=losses,
                previous_current_mean_ms_including_startup_update=[
                    m["mean_ms_per_training_step_NOT_clean_benchmark"] for m in (prior, metrics)],
                exact_frame_sha256=input_record["frames_sha256"], fit_elapsed_seconds=final["fit_elapsed_seconds"],
                previous_data_state_identical=metrics["prepared_data_state"] == prior["prepared_data_state"],
                request_sha256=input_record["frozen_sha256"], previous_controller=str(previous))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output", "previous", "export", "frozen", "original"):
        parser.add_argument(arg, type=lambda v: Path(v).resolve(strict=True))
    results = observe(**vars(parser.parse_args()))
    print(json.dumps(results, indent=2))
