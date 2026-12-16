"""External b7 qualification readers for the existing bounded and Layerwise routes.

Run in a Python environment containing torch and ijson after the public call
returns. These helpers do not import the training engine or touch a device.
They verify strategy-local evidence. The campaign separately checks the public
request, installation identity, inputs, export, physical card, peer timing and
absence of Source. Missing evidence leaves the relevant comparison open.
"""

import hashlib
import json
import math
import struct
from pathlib import Path
from statistics import mean, median


LAYERWISE = "original_layerwise"
BOUNDED = "native_bounded_resident_regions"
ALIASES = {"layerwise": LAYERWISE, "bounded_resident": BOUNDED,
           LAYERWISE: LAYERWISE, BOUNDED: BOUNDED}


def _read(path):
    return json.loads(Path(path).read_bytes())


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file(value):
    if isinstance(value, dict):
        value = value["path"]
    return Path(value).resolve(strict=True)


def _own_output(path, output):
    result = _file(path)
    if not result.is_relative_to(output):
        raise ValueError(f"Output is outside the invocation directory: {result}")
    return result


def _pinned(value):
    path = _file(value)
    if _sha(path) != value["sha256"]:
        raise ValueError(f"Changed authority: {path}")
    return path


def _words(values, encoding):
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Missing or non-finite trajectory")
    return b"".join(struct.pack(encoding, value) for value in values).hex()


def _supervision(directory, guards, observations):
    supervisor = _read(directory / "supervision.json")
    minimum = None
    with (directory / "host-memory.jsonl").open() as stream:
        for line in stream:
            value = json.loads(line)["available_bytes"]
            minimum = value if minimum is None else min(minimum, value)
    observations.update(minimum_host_available_bytes=minimum, device_node=supervisor["device"],
                        supervision=str(directory / "supervision.json"))
    guards.update(clean_worker=supervisor["returncode"] == 0 and supervisor["safety_event"] is None,
                  host_reserve=minimum is not None and minimum >= 10 << 30)


def _layerwise_selection(output, metrics_path):
    job = output.parent
    for name in ("FIT_RESULT.json", "RESULT.json"):
        receipt = job / name
        if not receipt.is_file():
            continue
        result = _read(receipt)
        if not result.get("metrics") or _file(result["metrics"]) != metrics_path:
            continue
        if result.get("artifacts", {}).get("execution_selection"):
            return _file(result["artifacts"]["execution_selection"])
        if result.get("preparation", {}).get("selection"):
            return _pinned(result["preparation"]["selection"])
    # Closed public invocations have case-private compilation roots. Multiple
    # candidates require a precise successful worker receipt rather than guessing.
    candidates = list(job.glob(
        f"compile-cache/native/layerwise-workspaces/*/blackhole_training/generated/{output.name}/original-layerwise-*/selection.json"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one attributable Layerwise worker selection, found {len(candidates)}")
    return candidates[0]


def _typed_tensor(tensor):
    import torch

    if not tensor.is_contiguous():
        raise ValueError("Unrecognized noncontiguous saved state encoding")
    words = tensor.detach().reshape(-1).view(torch.uint8)
    return dict(dtype=str(tensor.dtype), shape=list(tensor.shape), bytes=words.numel(),
                sha256=hashlib.sha256(memoryview(words.numpy())).hexdigest())


def _layerwise(path, metrics, result):
    import torch

    out = path.parent
    execution = metrics["execution"]
    count = metrics["global_steps"]
    guards = result["guards"]
    obs = result["observations"]
    guards.update(completed=metrics["status"] == "completed" and count > 0,
                  mode=execution["mode"] == LAYERWISE and execution["full_step_device_owned"] is False
                  and execution["actual_executor"] == "resident_exact" and execution["fallback"] is None,
                  resident_optimizer=execution["persistent_physical_state"] is True
                  and execution["exact_resume_state_saved"] is True)
    result["completed_updates"] = count
    result["loss_words"] = dict(encoding="IEEE754_BINARY32_LE", data=_words(metrics["step_losses"], "<f"))
    result["learning_rate_words"] = _words(metrics["step_learning_rates"], "<d")
    history = metrics["batch_identity_history"]
    guards["complete_input_trajectory"] = [row["step"] for row in history] == list(range(1, count + 1))
    result["training_inputs"] = dict(batches=history, physical_sequence_lengths=metrics["step_sequence_lengths"],
                                     useful_tokens=metrics["step_useful_tokens"])
    guards["complete_loss_trajectory"] = len(metrics["step_losses"]) == len(metrics["step_learning_rates"]) == count
    state = torch.load(_own_output(metrics["checkpoint"], out), mmap=True, weights_only=True, map_location="cpu")
    optimizer = dict(state["optimizer_state_dict"])
    packed = optimizer.pop("optimizer_state")
    # Original compare_state separately records the physical plan fingerprint;
    # a different plan may preserve every optimizer and adapter word.
    obs["physical_plan_fingerprint"] = optimizer.pop("physical_plan_fingerprint")
    result["terminal_state"] = dict(packed=_typed_tensor(packed), optimizer_metadata=optimizer,
                                    adapters={k: _typed_tensor(t) for k, t in state["model_state_dict"].items()})
    guards["optimizer_clock"] = state["step"] == optimizer["optimizer_step"] == optimizer["learning_rate_index"] == count
    guards["microstep_clock"] = optimizer["completed_micro_steps"] == count * metrics["gradient_accumulation_steps"]
    times = metrics["step_e2e_seconds"]
    measured = metrics["steady_measurement_steps"]
    if (count == 24 and len(times) == count and measured == list(range(5, 25))
            and metrics["profile_phases"] is False and all(math.isfinite(x) and x > 0 for x in times)):
        result["timing"] = dict(method="UNPROFILED_LAYERWISE_PUBLIC_STEP_E2E_4_PLUS_20",
                                warmup_updates=4, measured_updates=20, seconds_per_update=mean(times[4:]),
                                median_seconds=median(times[4:]), includes_required_host_work=True)
    selection = _layerwise_selection(out, path)
    plan = _read(selection)
    result["geometry"] = {k: plan["memory"]["initial_geometry"][k]
                          for k in ("logical_rank", "batch_size", "sequence_length")}
    guards["selection"] = (plan["execution_mode"] == LAYERWISE and plan["full_step_device_owned"] is False
                           and plan["initial_step"] == 0 and plan["horizon"] == count)
    obs.update(selection=str(selection), estimated_peak_bytes=plan["memory"].get("estimated_peak_bytes"),
               guarded_dram_bytes=plan["memory"].get("guarded_dram_bytes"))
    _supervision(selection.parent, guards, obs)


def _bounded_runtime(path):
    # Large SDK allocation ledgers are often hundreds of MB. Stream those rows
    # past the reader and retain only scalar measurements and small CQ receipts.
    import ijson

    fields = {"device_closed", "complete_original_forward_loss_backward_remat_clipping_AdamW_graph_executed",
              "no_HOST_numerical_submissions_inside_each_region",
              "all_numerical_tensor_roots_retained_until_terminal_completion", "all48_foreign_holders_preserved",
              "HOST_numerical_tensor_allocations_or_retirements_during_execution", "HOST_region_completions",
              "HOST_region_launches", "device_epoch_counter_after_execution", "peak_physical_command_bytes",
              "physical_workspace.peak_live_routed_workspace_bytes_NOT_total_device_peak",
              "private_L1_workspace.reserved_global_bytes"}
    fields.update({"boundary_checks.item.step", "boundary_checks.item.bytes", "boundary_checks.item.finite",
                   "input_window_transport.receipts.item.state_restore_or_reinitialization_between_windows"})
    result = {}
    with Path(path).open("rb") as stream:
        for prefix, event, value in ijson.parse(stream):
            if prefix in fields and event in ("number", "boolean", "null"):
                if ".item." in prefix:
                    result.setdefault(prefix, []).append(value)
                elif prefix in result:
                    raise ValueError(f"Duplicate runtime field {prefix}")
                else:
                    result[prefix] = value
    return result


def _bounded_publications(out, progress, count, result, warmup_receipt):
    if count != 24:
        return
    # The exact mtime pair measures HOST command reloads and I/O between
    # bounded regions. Per-device step markers alone omit these costs.
    witness_files = ([Path(warmup_receipt)] if warmup_receipt is not None else
                     [p for parent in (out, out.parent) for p in parent.glob("*4*PUBLICATION.json")])
    if len(witness_files) != 1:
        return
    witness = _read(witness_files[0])
    stat = progress.stat()
    if "progress_inode" in witness:
        bound = (witness["progress_inode"], witness["progress_device"]) == (stat.st_ino, stat.st_dev)
    else:
        request = _read(_pinned(witness["request"]))
        bound = Path(request["output"]).resolve() == out
    start = witness["existing_CQ_progress_publication_mtime_realtime_ns"]
    if (not bound or witness["genuine_completed_four"] is not True or witness["warmup_updates"] != 4
            or witness["no_extra_device_synchronization_or_profiling"] is not True
            or not 0 < start < stat.st_mtime_ns):
        raise ValueError("Bounded 4+20 observation is not attributable to this completed request")
    result["timing"] = dict(method="ELAPSED_WALL_EXACT_COMPLETED_UPDATE4_TO_UPDATE24_PROGRESS_PUBLICATIONS",
                            warmup_updates=4, measured_updates=20,
                            seconds_per_update=(stat.st_mtime_ns - start) / 1e9 / 20,
                            includes_required_host_work=True, warmup_receipt=str(witness_files[0]))


def _bounded(path, metrics, result, warmup_receipt):
    out = path.parent
    execution = metrics["execution"]
    count = metrics["invocation_steps"]
    guards, obs = result["guards"], result["observations"]
    guards.update(completed=metrics["status"] == "completed" and count > 0 and metrics["optimizer_step"] == count,
                  mode=execution.get("actual_executor") == BOUNDED and execution["fallback"] is None,
                  updates=execution["all_evolving_updates_complete"] is True)
    result["completed_updates"] = count
    runtime = _bounded_runtime(_own_output(metrics["native_runtime_report"], out))
    for field in ("complete_original_forward_loss_backward_remat_clipping_AdamW_graph_executed",
                  "all_numerical_tensor_roots_retained_until_terminal_completion",
                  "no_HOST_numerical_submissions_inside_each_region", "all48_foreign_holders_preserved"):
        guards[field] = runtime[field] is True
    regions = runtime["HOST_region_completions"]
    windows = runtime["input_window_transport.receipts.item.state_restore_or_reinitialization_between_windows"]
    guards.update(device_close=runtime["device_closed"] is True and metrics["device_closed"] is True,
                  region_completion=runtime["HOST_region_launches"] == regions and regions >= count,
                  optimizer_clock=runtime["device_epoch_counter_after_execution"] == count,
                  numerical_allocations=runtime["HOST_numerical_tensor_allocations_or_retirements_during_execution"] == 0,
                  carries_state_between_windows=bool(windows) and all(v is False for v in windows))
    obs.update(region_completions=regions, completed_input_windows=len(windows),
               peak_command_bytes=runtime["peak_physical_command_bytes"],
               peak_routed_workspace_bytes=runtime["physical_workspace.peak_live_routed_workspace_bytes_NOT_total_device_peak"],
               reserved_private_L1_bytes=runtime["private_L1_workspace.reserved_global_bytes"])
    state = metrics["physical_state"]
    receipt = state["receipt"]
    raw = _own_output(state["path"], out)
    digest = _sha(raw)
    guards["physical_state"] = (digest == state["sha256"] and raw.stat().st_size == receipt["bytes"]
        and count == receipt["steps"] and all(receipt[k] is True for k in
        ("includes_internal_rank_parameter_and_moment_padding", "all_physical_words_finite",
         "observed_after_real_terminal_CQ_completion")))
    result["terminal_state"] = dict(sha256=digest, bytes=raw.stat().st_size, shape=receipt["shape"],
                                    layout=receipt["layout"], element_type=receipt["data_type_enum"])
    width = runtime["boundary_checks.item.bytes"]
    if width != [2] * count or len(metrics["train_losses"]) != count:
        raise ValueError("Incomplete committed BF16 loss boundaries")
    with (out / "execution/NATIVE_STEP_WORDS.bin").open("rb") as stream:
        words = stream.read(count * 2)
    fp32 = bytes.fromhex(_words(metrics["train_losses"], "<f"))
    public = [fp32[i:i+4] for i in range(0, len(fp32), 4)]
    guards["committed_signed_losses"] = (
        runtime["boundary_checks.item.step"] == list(range(1, count + 1))
        and runtime["boundary_checks.item.finite"] == [True] * count
        and all(word[:2] == bytes(2) for word in public) and words == b"".join(word[2:] for word in public))
    result["loss_words"] = dict(encoding="BF16_LE", data=words.hex())
    progress = out / "NATIVE_PROGRESS.jsonl"
    rows = list(map(json.loads, progress.read_text().splitlines()))
    guards["progress"] = (len(rows) == count and all(
        row["local_step"] == row["optimizer_step"] == i
        and row["completion_proof"] == "EXISTING_CQ_FINISH_AND_EXACT_DEVICE_EPOCH_COUNTER"
        and row["observation_boundary"] == "COMPLETED_INPUT_WINDOW"
        and row["additional_device_reads_or_synchronizations"] == 0
        and len(row["loss_observations"]) == 1
        and row["loss_observations"][0]["data_type_enum"] == 2
        and row["loss_observations"][0]["itemsize"] == 2
        and row["loss_observations"][0]["word"].to_bytes(4, "little")[:2] == words[2*i-2:2*i]
        for i, row in enumerate(rows, 1)) and rows[-1]["completed_window_last_local_step"] == count)
    workers = list(out.parent.glob("compile-cache/native/jobs/*/request.json"))
    for witness in out.parent.glob("*4*PUBLICATION.json"):
        identity = _read(witness).get("request")
        if identity:
            workers.append(_pinned(identity))
    matched = []
    for request_path in sorted(set(workers)):
        request = _read(request_path)
        if Path(request.get("output", "")).resolve() != out or "inputs" not in request:
            continue
        terminal = request_path.with_name("supervision.json")
        if terminal.is_file() and _read(terminal)["returncode"] == 0:
            matched.append((request_path, request))
    if len(matched) != 1:
        raise ValueError(f"Expected one closed bounded worker for the requested output, found {len(matched)}")
    worker, request = matched[0]
    _supervision(worker.parent, guards, obs)
    tape = _read(_pinned(request["inputs"]))
    result["input_payload_authority"] = {key: tape["payload"][key] for key in ("sha256", "bytes")}
    obs["payload_available"] = Path(tape["payload"]["path"]).is_file()
    guards["input_horizon"] = tape["steps"] == count
    try:
        _bounded_publications(out, progress, count, result, warmup_receipt)
    except (OSError, ValueError, TypeError, KeyError) as error:
        result["timing_unverified"] = str(error)


def read_alternative(metrics_path, *, strategy, warmup_receipt=None):
    """Read observed execution and numerical evidence; keep missing fields OPEN."""
    mode = ALIASES[strategy]
    result = dict(strategy=mode, status="OPEN", metrics=str(metrics_path), observations={},
                  guards={}, whole_device_peak_measured=False, timing=None)
    try:
        path = Path(metrics_path).resolve(strict=True)
        result["metrics_sha256"] = _sha(path)
        metrics = _read(path)
        if mode == BOUNDED:
            _bounded(path, metrics, result, warmup_receipt)
        else:
            _layerwise(path, metrics, result)
    except (OSError, ImportError, KeyError, ValueError, TypeError, RuntimeError, EOFError) as failure:
        result["unverified"] = f"{type(failure).__name__}: {failure}"
        return result
    if all(result["guards"].values()) and result.get("loss_words") and result.get("terminal_state"):
        result["status"] = "VERIFIED_STRATEGY_EVIDENCE"
    return result


def compare_alternative(reference_metrics_path, current_metrics_path, *, strategy, current_warmup=None):
    """Compare closed runs. Card identity, peer activity and installed status are external gates."""
    reference = read_alternative(reference_metrics_path, strategy=strategy)
    current = read_alternative(current_metrics_path, strategy=strategy, warmup_receipt=current_warmup)
    checks = dict(distinct_runs=Path(reference_metrics_path).resolve() != Path(current_metrics_path).resolve(),
                  reference_guards=reference["status"] == "VERIFIED_STRATEGY_EVIDENCE",
                  current_guards=current["status"] == "VERIFIED_STRATEGY_EVIDENCE")
    keys = ["completed_updates", "loss_words", "terminal_state"]
    if ALIASES[strategy] == LAYERWISE:
        keys.extend(["training_inputs", "learning_rate_words", "geometry"])
    else:
        keys.append("input_payload_authority")
    checks.update({key: key in current and key in reference and current[key] == reference[key] for key in keys})
    old, new = reference.get("timing"), current.get("timing")
    protocol = ("method", "warmup_updates", "measured_updates", "includes_required_host_work")
    matched = bool(old and new and all(old[key] == new[key] for key in protocol))
    from compare_resident import within_release_budget
    within = within_release_budget(new["seconds_per_update"], old["seconds_per_update"]) if matched else None
    return dict(strategy=current["strategy"], checks=checks, strategy_numerical_exact=all(checks.values()),
                reference=reference, current=current, matched_timing_protocol=matched,
                performance_within_1_percent=within,
                observed_delta_percent=100 * (new["seconds_per_update"] / old["seconds_per_update"] - 1) if matched else None,
                scope="Strategy-local evidence; qualification also requires the campaign's independent public, input, release, hardware, optimal-reference and timing-scope checks.")
