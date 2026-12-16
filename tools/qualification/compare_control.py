"""Compare public training with the original advanced API controls, outside training."""
import fcntl

import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import struct
import subprocess


def pin(path):
    with path.open("rb") as f:
        return dict(path=str(path),sha256=hashlib.file_digest(f,"sha256").hexdigest(),bytes=path.stat().st_size)


def read(path):
    return json.loads(Path(path).read_text())


def tensor_hash(tensor):
    import torch

    contiguous = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(memoryview(contiguous.numpy())).hexdigest()


def checkpoint_state(path):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    optimizer = checkpoint["optimizer_state_dict"]
    packed = optimizer["optimizer_state"]
    trainer = checkpoint.get("metrics", {}).get("trainer_state", {})
    cursor = (trainer.get("prepared_data") or {}).get("cursor") or {}
    cursor_fields = ("version", "epoch", "batch_cursor", "sample_order_prefix", "prefix_sha256",
                     "optimizer_step", "accumulation_index")
    return {
        "step": checkpoint["step"],
        "clock": {key: optimizer[key] for key in
                  ("optimizer_step", "learning_rate_index", "completed_micro_steps")},
        "packed_bytes": packed.nbytes,
        "packed_shape": list(packed.shape),
        "packed_dtype": str(packed.dtype),
        "packed_sha256": tensor_hash(packed),
        "packed_sections": dict(zip(("parameters", "first_moment", "second_moment"),
                                    map(tensor_hash, packed.chunk(3)), strict=True)),
        "logical_adapter_tensors": {
            key: {"sha256": tensor_hash(value), "shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in sorted(checkpoint["model_state_dict"].items())
        },
        "cursor": {key: cursor[key] for key in cursor_fields if key in cursor},
    }


def encoded_losses(values, kind):
    words = [struct.pack("<f", value) for value in values]
    if kind == "BF16":
        if any(word[:2] != b"\0\0" for word in words):
            raise ValueError("A reported loss does not match the BF16 word representation")
        words = [word[2:] for word in words]
    return b"".join(words).hex()

STATE_FIELDS = ("step", "clock", "packed_bytes", "packed_shape", "packed_dtype",
                "packed_sha256", "packed_sections", "logical_adapter_tensors")

def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def verified(item):
    p = Path(item["path"] if "path" in item else item["original_path"])
    current = pin(p)
    check(current["sha256"] == item["sha256"] and ("bytes" not in item or current["bytes"] == item["bytes"]),
          f"Pinned artifact differs: {p}")
    return p

def peft_matches(current, original):
    from safetensors import safe_open
    current, original = Path(current), Path(original)
    configs = [read(path / "adapter_config.json") for path in (current, original)]
    if any(configs[0].get(key) != configs[1].get(key) for key in ("peft_type", "r")):
        return False
    tensors = [path / "adapter_model.safetensors" for path in (current, original)]
    with (safe_open(tensors[0], framework="pt", device="cpu") as new,
          safe_open(tensors[1], framework="pt", device="cpu") as reference):
        if new.keys() != reference.keys() or not new.keys():
            return False
        for key in new.keys():
            candidate, expected = new.get_tensor(key), reference.get_tensor(key)
            if (not candidate.numel() or candidate.shape != expected.shape or candidate.dtype != expected.dtype
                    or tensor_hash(candidate) != tensor_hash(expected)):
                return False
    return True

def lane_idle(registration, lane, device):
    state = Path(registration["namespace"]["lock_state"]["path"])
    if (state / f"card-{lane['index']}-quarantine.json").exists():
        return False
    lock = Path(lane["card_lock"]["path"])
    if lock.stat().st_ino != lane["card_lock"]["identity"]["inode"]:
        raise ValueError(f"Original card lock changed: {lock}")
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    attribution = subprocess.run(["fuser", str(device)], capture_output=True)
    return attribution.returncode == 1 and not attribution.stdout and not attribution.stderr

def accumulation_losses(new, old, manifest, run_folder):
    progress = new["committed_training_progress"]
    path = Path(progress["path"])
    check(path.is_relative_to(run_folder) and progress["publication_scope"] == "AFTER_EXISTING_TERMINAL_CQ_COMPLETION_ONLY",
          "Loss observations do not belong to the completed invocation")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    count = manifest["expected_updates"]
    check(len(rows) == count and progress["emitted_events"] == count
          and [row["optimizer_step"] for row in rows] == list(range(1, count + 1)),
          "Committed optimizer update receipt does not match the expected horizon")
    words = [[item["word"] for item in row["loss_observations"]] for row in rows]
    check(all(len(step) == manifest["accumulation"] for step in words), "A microbatch loss observation is missing")
    oracle = read(verified(manifest["baseline"]))
    actual = [struct.pack("<f", x).hex() for x in new["train_losses"]]
    expected = [struct.pack("<f", x).hex() for x in old["train_losses"]]
    return dict(exact_microbatch_loss_words=words == oracle["loss_words"], exact_aggregated_FP32_loss_words=actual == expected,
                observed_microbatch_words=words, observed_aggregate_FP32_words=actual, native_progress=pin(path))


def compare(case, run_folder, terminal_path, baseline):
    manifest = read(baseline)
    terminal = read(terminal_path)
    if terminal["returncode"] != 0:
        public = read(verified(terminal["public_result"])) if terminal.get("public_result") else {}
        return dict(status="FAILED_FIRST_ATTEMPT", case=case,
                    public_entry_reached=terminal.get("attempted_public_start"),
                    observed_error=public.get("error"), error_type=public.get("error_type"),
                    exit_code=terminal["returncode"], clean_card_idle=terminal["clean_card_idle"],
                    guarded_terminal=pin(terminal_path), stdout_stderr=terminal["stdout_stderr"])
    check(terminal["clean_card_idle"], "The guarded job did not close cleanly")
    result_path = verified(terminal["public_result"])
    check(result_path == run_folder / "PUBLIC_FIT_RESULT.json", "Unexpected public result origin")
    result = read(result_path)
    old_path = verified(manifest["original_metrics"])
    old = read(old_path)
    current_path = Path(result["metrics"])
    check(current_path.is_relative_to(run_folder), "Public metrics come from outside the first run")
    new = read(current_path)
    new_raw = pin(verified(new["physical_state"]))
    checkpoint = checkpoint_state(Path(new["checkpoint"]))
    expected_checkpoint = checkpoint_state(Path(old["checkpoint"]))
    state_clock = checkpoint["clock"]
    worker_archive = read(current_path.with_name("FIT_PREPARATION.json"))
    state_equal = all(checkpoint[k] == expected_checkpoint[k] for k in STATE_FIELDS)
    losses = {}
    if manifest["accumulation"] > 1:
        losses = accumulation_losses(new, old, manifest, run_folder)
        exact_loss_words = losses["exact_microbatch_loss_words"] and losses["exact_aggregated_FP32_loss_words"]
    else:
        words = encoded_losses(new["train_losses"], "BF16")
        losses["observed_BF16_loss_words"] = words
        exact_loss_words = words == encoded_losses(old["train_losses"], "BF16")
    checks = dict(
        ordinary_public_return=result["status"] == "returned",
        automatic_full_resident=new["execution"]["actual_executor"] == "native_device_owned"
        and result["execution"]["requested"] == "auto",
        expected_updates=new["optimizer_step"] == new["invocation_steps"] == manifest["expected_updates"],
        exact_loss_words=exact_loss_words,
        exact_raw_state=all(new_raw[k] == manifest["original_physical_state"][k] for k in ("sha256", "bytes")),
        exact_decoded_state_and_adamw_clock=state_equal,
        correct_completed_micro_steps=state_clock["completed_micro_steps"] ==
        manifest["expected_updates"] * manifest["accumulation"],
        exact_peft_values=peft_matches(result["export"], old_path.parent / "peft_adapter"),
        zero_source=worker_archive["source_optimizer_updates"] == 0
        and not any("source_worker" in module for module in result["worker_modules"]),
        clean_native_device_close=new["device_closed"] is True,
    )
    return dict(status="EXACT_INSTALLED_COMPONENT_COMPARISON" if all(checks.values()) else "OPEN_COMPARISON",
                case=case, checks=checks, numerical_loss_evidence=losses, observed_raw_state=new_raw,
                observed_optimizer_clock=state_clock, historical=manifest["baseline"], guarded_terminal=pin(terminal_path),
                performance_scope=new.get("step_timing_scope"))
