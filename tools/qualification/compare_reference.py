"""Post-close Source trajectory comparison. Never used for compilation or training.

The two trainers must have received the same sealed input contract. This measures
agreement with the original path. It does not decide independence of math owners,
nor can a checkpoint alone prove transient gradient or RNG equivalence.
"""
import argparse
import math
from pathlib import Path
import struct

from compare_control import pin
from compare_resident import compare_checkpoint_outputs, read, verified
from run_public_case import write
from strategy_evidence import _layerwise_selection, LAYERWISE


def require(test, field):
    if not test:
        raise ValueError("Missing or inconsistent evidence: " + field)


def inside(root, path):
    path = Path(path).resolve(strict=True)
    require(path.is_relative_to(root), f"{path} is not in {root}")
    return path


def closed(trial, *, source):
    protocol = read(trial / "RUN_PROTOCOL.json")
    terminal = trial / "TERMINAL.json"
    exit_status = read(terminal)
    witness = read(trial / "DEVICE_CLOSE.json")
    result = trial / "run" / ("REFERENCE_RESULT.json" if source else "PUBLIC_FIT_RESULT.json")
    require(protocol["purpose"] == ("original_reference" if source else "installed_public")
            and Path(protocol["run_directory"]) == trial / "run"
            and not protocol["baseline_reference_visible_in_train"]
            and protocol["fresh_compile_cache"], "isolated launch")
    require(witness["idle_after_exit"] is True and witness["card"] == protocol["stable_card"]
            and witness["observed_ns"] >= exit_status["ended_ns"] >= protocol["started_ns"]
            and witness["result"] == pin(result) and witness["terminal"] == pin(terminal)
            and exit_status["returncode"] == 0, "device closure")
    for key in ("input_pins", "pip_provenance", "pip_report", "runner", "inventory"):
        verified(protocol[key])
    return protocol, read(result)


def tensor_equal(first, second):
    import torch
    return (first.dtype == second.dtype and first.shape == second.shape
            and torch.equal(first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8)))


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def floating(values, code):
    require(values and all(math.isfinite(v) for v in values), "finite trajectory")
    return [struct.pack(code, v).hex() for v in values]


def layerwise_inputs(metrics_path, metrics, rows, windows, original):
    selection_path = _layerwise_selection(metrics_path.parent, metrics_path)
    selection = read(selection_path)
    frames = load(verified(selection["staged_batches"]))
    actual = read(verified(selection["update_windows"]))
    require(len(frames) == len(rows) and len(windows["windows"]) == len(metrics["batch_identity_history"]),
            "input frame and step counts")
    exact = [a.keys() == b.keys() and all(tensor_equal(a[k], b[k]) for k in a)
             for a, b in zip(frames, rows, strict=True)]
    clocks = read(verified(selection["checkpoint_cursors"]))["cursors"]
    checkpoint = load(metrics["checkpoint"])
    cursor = checkpoint["metrics"]["trainer_state"]["prepared_data"]["cursor"]
    return dict(selection=pin(selection_path), frame_matches=exact,
                checks=dict(typed_inputs=all(exact), windows=windows == actual,
                            checkpoint_cursor=(len(clocks) == len(windows["windows"]) and clocks[-1] == cursor),
                            history=metrics["batch_identity_history"] == original["batch_identity_history"],
                            learning_rates=(len(original["step_learning_rates"]) == len(windows["windows"])
                                and floating(metrics["step_learning_rates"], "<d")
                                == floating(original["step_learning_rates"], "<d"))))


def lookup_equivalence(lookup_pin, root):
    lookup = read(verified(lookup_pin))
    reference = read(root / "LOOKUP.json")
    frozen = verified(reference["matrix"])
    storage = verified(lookup["matrix_storage"])
    view = lookup["BF16_weight_slice"]
    require(reference["captured_before_first_update"] and reference["dtype"] == "BF16"
            and view["row_major"] and [view["rows"], view["columns"]] == reference["shape"]
            and view["rows"] * view["columns"] * 2 == view["bytes"] == frozen.stat().st_size
            and 0 <= view["byte_offset"] <= storage.stat().st_size - view["bytes"], "frozen table layout")
    with storage.open("rb") as native, frozen.open("rb") as source:
        native.seek(view["byte_offset"])
        for pos in range(0, view["bytes"], 8 << 20):
            length = min(8 << 20, view["bytes"] - pos)
            data = native.read(length)
            if len(data) != length or data != source.read(length):
                return False
    return True


def ordinal_owners(program, contract, root, count):
    from tt_finetune.runtime.native_ordinal_inputs import (
        DIRECT_INPUTS, direct_ordinal_sites, ordinal_placeholders)
    observed = root / "ORDINAL_INPUTS.json"
    roles = {r[0] for r in contract.ports if r[0].startswith("ordinal_site_")}
    if not roles:
        require(not observed.exists(), "unverified Source ordinal owner")
        return set()
    # The transport ABI zero-fills auxiliary ports. Their data comes from
    # device producers, so verify controller identity and clocks as well.
    direct = read(verified(program["ordinal_inputs"]))
    require(direct["schema"] == DIRECT_INPUTS and direct["geometry"] == program["geometry"],
            "direct ordinal geometry")
    enabled = set(ordinal_placeholders(program, contract))
    sites = direct_ordinal_sites(direct["controller"], program["geometry"])
    require(roles == enabled == set(sites), "complete ordinal bindings")
    frames = read(observed)["frames"]
    require(len(frames) == count, "Source stochastic horizon")
    for idx, frame in enumerate(frames):
        require(frame["controller"] == direct["controller"]
                and frame["absolute_completed_microsteps"] == idx
                and frame["actual_B"] == contract.batch_size
                and frame["actual_S"] == contract.sequence_length
                and frame["update"] == idx + 1 and frame["micro"] == 0
                and len(frame["sites"]) == len(roles), "ordinal controller and clock")
        for index, original in enumerate(frame["sites"]):
            site = sites[f"ordinal_site_{index:06d}"]
            require(all(original[key] == value for key, value in site.items()),
                    f"ordinal site identity {index}")
    return roles


def resident_inputs(metrics_path, rows, root):
    from tt_finetune.runtime.native_prepared_data import NativeDataContract
    import torch
    run = metrics_path.parent.parent
    tapes = []
    for request in (run / "compile-cache/native/jobs").glob("*/request.json"):
        worker = read(request)
        if worker.get("output") == str(metrics_path.parent) and worker.get("inputs"):
            tapes.append(verified(worker["inputs"]))
    require(tapes and len(set(tapes)) == 1, "unique final numerical tape")
    tape = read(tapes[0])
    program = read(metrics_path.parent / "PROGRAM.json")
    contract = NativeDataContract.from_program(program, **tape["input_semantics"])
    require(tape["contract"] == contract.fingerprint and len(rows) == tape["steps"]
            and hasattr(contract, "ports"), "fixed physical frame contract")
    lookup = program.get("experimental_device_frozen_lookup")
    checks = {}
    if lookup:
        checks["lookup"] = lookup_equivalence(lookup["binding"], root)
    ordinal = ordinal_owners(program, contract, root, len(rows))
    encodings = {0: torch.int32, 2: torch.int16, 12: torch.int32, 14: torch.int64}
    frames = []
    with verified(tape["payload"]).open("rb") as data:
        for row in rows:
            frame = {}
            for role, code, width, shape, _, count in contract.ports:
                raw = data.read(count)
                require(len(raw) == count and code in encodings, f"port encoding {role}")
                if role == "token_lookup_rows":
                    frame[role] = bool(lookup) and not any(raw)
                elif role in ordinal:
                    frame[role] = raw == bytes(count)
                else:
                    expected = row[role]
                    frame[role] = (list(expected.shape) == list(shape) and expected.element_size() == width
                                   and raw == expected.contiguous().view(torch.uint8).numpy().tobytes())
            frames.append(frame)
        require(data.tell() == tape["payload"]["bytes"] and not data.read(1), "complete physical tape")
    checks["typed_inputs"] = all(row and all(row.values()) for row in frames)
    return dict(tape=pin(tapes[0]), frame_matches=frames, checks=checks,
                verified_ordinal_bindings=len(ordinal), device_RNG_values_observed_directly=False)


def compare(source, public):
    source, public = (p.resolve(strict=True) for p in (source, public))
    old, receipt = closed(source, source=True)
    new, fit = closed(public, source=False)
    for key in ("case", "manifest_sha256", "input_pins", "installed_version", "source_commit",
                "pip_provenance", "pip_report"):
        require(old[key] == new[key], "paired " + key)
    stage = read(verified(new["input_pins"]))
    require(receipt["status"] == "COLLECTED_NEEDS_INDEPENDENCE_AND_BYTES_REVIEW"
            and receipt["owner"] == "original_Source" and receipt["reference_only"] is True
            and receipt["public_fit_invoked"] is False and fit["public_train_called"] is True
            and fit["status"] == "returned" and fit["worker_modules"]
            and not any("source_worker" in module for module in fit["worker_modules"]),
            "separate original and production invocations")
    require(receipt["case"] == new["case"] == fit["case"]
            and receipt["staged_request_sha256"] == stage["request_sha256"] == fit["request_sha256"]
            and receipt["dataset_sha256"] == stage["dataset_sha256"] == fit["dataset_sha256"]
            and receipt["original_request_sha256"] == stage["baseline_request_sha256"]
            and receipt["commit"] == new["source_commit"] == fit["frozen_commit"], "paired inputs")
    root = source / "run/capture"
    capture = read(root / "NUMERICAL_REFERENCE.json")
    require(capture == receipt["capture"] and capture["numerical_reference_only"] is True
            and capture["eligible_for_compiler_preparation"] is False
            and capture["discarded_preparation_updates"] == capture["initial_optimizer_step"] == 0,
            "original Source trajectory")
    original = read(inside(root, verified(capture["source_result"])))
    supervision = read(root / "supervision.json")
    require(supervision["returncode"] == 0 and supervision["safety_event"] is None, "Source termination")
    req = read(root / "request.json")
    rows_path = root / "batches.pt"
    require(inside(root, req["batches"]) == rows_path
            and pin(rows_path)["sha256"] == req["inputs"][req["batches"]], "source tape")
    rows = load(rows_path)
    windows = read(inside(root, verified(req["update_windows"])))
    metrics_path = inside(public / "run/training", fit["metrics"])
    metrics = read(metrics_path)
    steps = fit["expected_updates"]
    require(type(steps) is int and steps > 0 and steps == receipt["horizon"] == req["steps"]
            == capture["numerical_reference_updates"] == capture["planned_optimizer_steps"]
            == original["global_steps"] == len(windows["windows"])
            == metrics.get("invocation_steps", metrics.get("global_steps")), "completed horizon")
    reference = inside(root, root / "train/checkpoints/final_model.pth")
    target = inside(metrics_path.parent, metrics["checkpoint"])
    state = compare_checkpoint_outputs(reference, metrics_path)
    layout = read(inside(root, verified(capture["state_layout"])))
    expected = load(reference)["optimizer_state_dict"]
    actual = load(target)["optimizer_state_dict"]
    require(expected["optimizer_step"] == actual["optimizer_step"] == steps and
            list(expected["optimizer_state"].shape) == layout["physical_optimizer_shape"], "state layout")
    if metrics["execution"].get("mode") == LAYERWISE:
        inputs = layerwise_inputs(metrics_path, metrics, rows, windows, original)
        values = metrics["step_losses"]
    else:
        inputs = resident_inputs(metrics_path, rows, root)
        values = metrics["train_losses"]
    words = floating(values, "<f")
    ref_words = floating(original["step_losses"], "<f")
    require(len(words) == len(ref_words) == steps, "complete finite losses")
    match = (words == ref_words and all(inputs["checks"].values()) and all(state["checks"].values())
             and actual.get("dense_dropout_state") == expected.get("dense_dropout_state"))
    return dict(status="EXACT_TRAJECTORY_AND_STATE" if match else "DIVERGENCE",
                public_receipt=pin(public / "run/PUBLIC_FIT_RESULT.json"),
                source_receipt=pin(source / "run/REFERENCE_RESULT.json"), source_checkpoint=pin(reference),
                case=old["case"], checkpoint=pin(target), manifest=old["manifest_sha256"],
                state=state, steps=steps, inputs=inputs, losses_f32le=words, original_losses_f32le=ref_words,
                source_dropout_state=expected.get("dense_dropout_state"),
                public_dropout_state=actual.get("dense_dropout_state"),
                source_first_gradient=capture.get("first_gradient_observation"),
                independent_owner_review_required=True, transient_gradient_verification=False,
                automatic_release_credit=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "public", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.source, args.public)
    write(args.out, report)
    print(report["status"])
    raise SystemExit(0 if report["status"] == "EXACT_TRAJECTORY_AND_STATE" else 1)
