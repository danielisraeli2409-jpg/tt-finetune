"""Independently reconstruct ordered Native input frames for literal pretokenized requests."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from compare_resident import ArtifactPaths, input_tape, read, roster_case, sha, verified

ROLES = {"input_ids", "labels", "attention_mask"}
FIELDS = ("role", "data_type_enum", "itemsize", "shape", "stride", "bytes")
CURSOR_FIELDS = ("version", "epoch", "batch_cursor", "optimizer_step", "accumulation_index")
PREFIX_FIELDS = ("sample_order_prefix", "prefix_sha256")
PROOF_SCOPE = "PINNED_ORIGINAL_PRETOKENIZED_ABI"


def require(predicate, issue):
    if not predicate:
        raise ValueError(issue)


def recorded_program(runtime, count, row, resolve):
    worker = runtime["prepared_program_worker"]
    require(runtime["actual_provider_token_tape_bound"] is True
            and runtime["historical_token_tape_used_for_training"] is False
            and runtime["actual_input_frames_staged_before_launch"] == worker["prepared_input_frames"] == count,
            "Runtime does not attest to the whole new typed provider sequence")
    plan = read(resolve(worker["program"]))
    require(plan["model"] == dict(repo=row["checkpoint"], revision=row["revision"]), "Compiled checkpoint mismatch")
    ports = [{k:item[k] for k in FIELDS} for item in plan["ports"]]
    if any(p["role"] == "token_lookup_rows" for p in ports):
        require(plan["experimental_device_frozen_lookup"]["contract"] == "RAW_NORMALIZED_TOKEN_IDS_TO_FROZEN_BF16_LOOKUP_V1"
                and runtime["HOST_embedding_payload_frames_ignored"] == count
                and "HOST_EMBEDDING_PAYLOAD_NOT_READ" in runtime["actual_input_origin"],
                "Legacy BF16 port was not independently proven unused on every update")
    return ports, worker["program"]


def ordered_bytes(dataset, ports, batch, width, steps, payload):
    roles = [p["role"] for p in ports]
    require(len(set(roles)) == len(roles) and ROLES <= set(roles) <= ROLES | {"token_lookup_rows"},
            "Only fixed direct integer ports plus the reserved zero lookup slot are covered")
    for port in ports:
        reserved = port["role"] == "token_lookup_rows"
        shape = port["shape"]
        stride = [math.prod(shape[i+1:]) for i in range(len(shape))]
        require(shape[:2] == [batch, width] and all(isinstance(n, int) and n > 0 for n in shape)
                and len(shape) == (3 if reserved else 2) and port["stride"] == stride
                and (port["data_type_enum"], port["itemsize"]) == ((2, 2) if reserved else (14, 8))
                and port["bytes"] == math.prod(shape) * port["itemsize"], "Unsupported non-dense Native port")
    expected = hashlib.sha256()
    per_port = {name: hashlib.sha256() for name in roles}
    sized = 0
    counts = dict(useful_tokens=0, physical_tokens=0, supervised_targets=0)
    integer_row = struct.Struct(f"<{width}q")
    zeroes = bytes(65536)
    with dataset.open("rb") as original, payload.open("rb") as current:
        for step in range(steps):
            rows = [json.loads(original.readline()) for _ in range(batch)]
            for record in rows:
                require(set(record) == ROLES and all(isinstance(record[k], list) and len(record[k]) == width
                    and all(type(v) is int for v in record[k]) for k in ROLES), "Expected full-width literal integer inputs")
                require(all(v == 1 for v in record["attention_mask"]), "Specialized all-token proof needs all mask words set")
                counts["useful_tokens"] += width
                counts["physical_tokens"] += width
                counts["supervised_targets"] += sum(v != -100 for v in record["labels"][1:])
            for port in ports:
                role = port["role"]
                if role == "token_lookup_rows":
                    remaining = port["bytes"]
                    chunks = (zeroes[:min(remaining-i,len(zeroes))] for i in range(0,remaining,len(zeroes)))
                else:
                    chunks = (integer_row.pack(*row[role]) for row in rows)
                for wanted in chunks:
                    require(current.read(len(wanted)) == wanted,
                            f"Installed worker has different {role} bytes at update {step+1}")
                    expected.update(wanted)
                    per_port[role].update(wanted)
                    sized += len(wanted)
        require(not original.read(1) and not current.read(1), "Unexpected records or trailing frame bytes")
    return dict(sha256=expected.hexdigest(), bytes=sized), counts, {k:v.hexdigest() for k,v in per_port.items()}


def prove(inventory, directory):
    plan = read(directory / "RUN_PROTOCOL.json")
    case = plan["case"]
    row = roster_case(case, inventory)
    metrics_path = directory / "run/training/training_metrics.json"
    closure = read(directory / "DEVICE_CLOSE.json")
    terminal = read(verified(closure["terminal"]))
    public = read(verified(closure["result"]))
    require(terminal["returncode"] == 0 and closure["idle_after_exit"] is True
            and closure["card"] == plan["stable_card"]
            and verified(closure["result"]).resolve() == directory / "run/PUBLIC_FIT_RESULT.json"
            and verified(closure["terminal"]).resolve() == directory / "TERMINAL.json"
            and public["case"] == case and public["status"] == "returned" and public["public_train_called"]
            and metrics_path.resolve(strict=True) == Path(public["metrics"]).resolve(strict=True),
            "Frame verification requires a closed matching installed public invocation")
    request = read(verified(row["original_request"]))
    args, data = request["args"], request["data_config"]
    dataset = verified(row["dataset"])
    batch, width, steps = (args[k] for k in ("per_device_train_batch_size", "max_seq_length", "max_steps"))
    require(Path(request["train_dataset"]).resolve() == dataset.resolve() and data["format"] == "pretokenized"
            and data["packing"] is False and data["append_eos_token"] is False
            and not data.get("shuffle") and not args.get("shuffle")
            and args["gradient_accumulation_steps"] == 1 and tuple(data.get("sequence_buckets") or [width]) == (width,)
            and args["save_strategy"] == "none", "Only literal fixed-width original requests are covered")
    paths = ArtifactPaths.from_row(row)
    accepted = read(verified(row["exact_engine_acceptance"]))
    reference = accepted["reference"]
    require(accepted["status"] == "PASS" and accepted["case"] == case
            and reference["metrics"] == row["original_metrics"], "Missing accepted original runtime pin")
    original_metrics = read(paths.verified(reference["metrics"]))
    original_runtime = read(paths.verified(reference["runtime"]))
    current_metrics = read(metrics_path)
    runtime_path = Path(current_metrics["native_runtime_report"]).resolve(strict=True)
    require(runtime_path.is_relative_to(metrics_path.parent.resolve()), "Runtime report escaped this invocation")
    current_runtime = read(runtime_path)
    original_ports, original_program = recorded_program(original_runtime, steps, row, paths.verified)
    current_ports, current_program = recorded_program(current_runtime, steps, row, verified)
    require(original_ports == current_ports, "The two observed executable frame ABIs differ")
    observed_tape = input_tape(metrics_path, verify_payload=True)
    require(observed_tape is not None, "Current verified worker tape missing")
    jobs = []
    for job_path in metrics_path.parent.parent.glob("compile-cache/native/jobs/*/request.json"):
        job = read(job_path)
        if Path(job.get("output","")).resolve() == metrics_path.parent.resolve() and job.get("inputs"):
            jobs.append(job)
    require(len(jobs) == 1, "Expected one attributable input-producing worker")
    tape = read(verified(jobs[0]["inputs"]))
    payload = verified(tape["payload"])
    require(payload.is_relative_to(metrics_path.parent.parent.resolve())
            and tape["contract"] == current_runtime["prepared_data_state"]["input_contract"]
            and tape["steps"] == steps == current_metrics["invocation_steps"] == original_metrics["invocation_steps"]
            and observed_tape["checkpoint_updates"] == [] and observed_tape["checkpoint_policy"]["strategy"] == "none"
            and observed_tape["optimizer_update_epochs"] == [0] * steps, "Frame transport or bound update horizon differs")
    old_cursor = original_runtime["prepared_data_state"]["cursor"]
    new_cursor = current_runtime["prepared_data_state"]["cursor"]
    require(all(old_cursor[k] == new_cursor[k] for k in CURSOR_FIELDS)
            and old_cursor == original_metrics["prepared_data_state"]["cursor"]
            and new_cursor == current_metrics["prepared_data_state"]["cursor"], "Committed original and installed cursor counters differ")
    cursor_pin = None
    metrics_sha = sha(metrics_path)
    if any(old_cursor[k] != new_cursor[k] for k in PREFIX_FIELDS):
        cursor_path = directory / "RELOCATED_CURSOR_COMPARISON.json"
        cursor = read(cursor_path)
        require(cursor["case"] == case and cursor["metrics_sha256"] == metrics_sha
                and cursor["same_dataset"] == row["dataset"]["sha256"]
                and all(cursor[k] is True for k in ("all_normalized_batches_equal","exact_runtime_terminal_cursor",
                                                     "exact_reference_terminal_cursor"))
                and all(cursor["staged_replayed_cursor"][k] == new_cursor[k] for k in CURSOR_FIELDS + PREFIX_FIELDS)
                and all(cursor["original_replayed_cursor"][k] == old_cursor[k] for k in CURSOR_FIELDS + PREFIX_FIELDS),
                "Source relocation needs the verified original and installed ordered cursor replay")
        cursor_pin = dict(path=str(cursor_path), sha256=sha(cursor_path))
    digest, counts, digests = ordered_bytes(dataset, original_ports, batch, width, steps, payload)
    require(digest == observed_tape["payload"] and counts == observed_tape["token_counts"]
            and all(original_metrics[k] == current_metrics[k] == v for k,v in counts.items()),
            "Frame hashes or actual token counts disagree")
    return dict(case=case, scope=PROOF_SCOPE, exact=True, metrics_sha256=metrics_sha,
                reference_metrics=row["original_metrics"], historical_runtime=reference["runtime"],
                historical_program=original_program, current_program=current_program, dataset=row["dataset"],
                original_request=row["original_request"], relocated_cursor=cursor_pin, ordered_ports=original_ports,
                expected_ordered_payload=digest, observed_worker_payload=tape["payload"], port_digests=digests,
                updates=steps, token_counts=counts, archived_worker_tape_used=False,
                scope_detail="Independent expected physical bytes derived from every literal source row and original program ABI. The reserved BF16 lookup slot is compared to canonical zeros and reported unused by both real runtimes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    proof = prove(args.inventory, args.trial.resolve(strict=True))
    output = args.trial / "ORDERED_FRAME_AUTHORITY.json"
    with output.open("x") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(proof["case"], proof["exact"], proof["expected_ordered_payload"])
