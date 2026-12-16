"""Verify a closed installed Bounded Resident or Layerwise public invocation on HOST."""

import argparse
import json
import math
from pathlib import Path

from compare_resident import installed_identity, compare_outputs, input_tape, read, roster_case, sha, verified, within_release_budget
from strategy_evidence import BOUNDED, LAYERWISE, compare_alternative

SEMANTIC = ("learning_rate", "weight_decay", "max_grad_norm", "lr_scheduler_type", "seed",
            "per_device_train_batch_size", "max_seq_length", "gradient_accumulation_steps")


def layerwise_inputs(old_selection, new_selection):
    old, new = read(old_selection), read(new_selection)
    # The last accepted schema added epoch_boundaries, retaining identical ordered window rows.
    a = read(verified(old["update_windows"]))
    b = read(verified(new["update_windows"]))
    frames = new["staged_batches"]
    verified(frames)
    verified(old["staged_batches"])
    checks = dict(frame_bytes=old["staged_batches"]["sha256"] == frames["sha256"],
                  window_rows=a["windows"] == b["windows"],
                  accumulation=a["gradient_accumulation_steps"] == b["gradient_accumulation_steps"],
                  schema=a["schema"] == b["schema"])
    return dict(exact=all(checks.values()), checks=checks, raw_frame_sha256=frames["sha256"],
                windows=len(b["windows"]), original_window_pin=old["update_windows"],
                current_window_pin=new["update_windows"])


def bounded_inputs(row, metrics, result):
    keys = ("steps", "input_semantics", "token_counts", "optimizer_update_epochs", "checkpoint_updates", "checkpoint_policy")

    def closed_worker_tape(side):
        supervisor = Path(result[side]["observations"]["supervision"])
        request = read(supervisor.with_name("request.json"))
        return read(verified(request["inputs"]))

    old, new = closed_worker_tape("reference"), closed_worker_tape("current")
    expected = {k:old[k] for k in keys if k in old}
    expected["payload"] = result["reference"]["input_payload_authority"]
    actual = input_tape(metrics, verify_payload=True)
    comparison = dict(exact=bool(actual and actual == expected), historical=expected, actual=actual)
    if comparison["exact"] or not actual:
        return comparison
    # Previously qualified input-envelope specialization is reusable only on the
    # same entire byte stream, contract fingerprints and exact committed trajectory.
    proof = row["prior_source_free_development"]["evidence"]
    authority = read(verified(proof))
    if not authority.get("comparison"):
        return comparison
    accepted = read(verified(authority["comparison"]))
    specialization = accepted.get("input_specialization") or {}
    approved_tape = read(verified(specialization["actual_tape"]))
    accepted_fields = {k: approved_tape[k] for k in keys if k in approved_tape}
    accepted_fields["payload"] = accepted["actual_input_payload"]
    reference_state = result["reference"]["terminal_state"]
    required = ("exact_actual_input_tape","exact_evolving_bf16_losses","exact_complete_terminal_state","exact_data_cursor")
    comparison.update(accepted_specialization=authority["comparison"], specialization_status=specialization["status"])
    comparison["exact"] = (
        authority["status"] == "PASS" and authority["case"] == row["case"] == accepted["case"]
        and all(accepted["checks"].get(k) is True for k in required)
        and specialization["status"] == "EXACT_FIXED_FRAME_ABI_AND_ADMITTED_INPUT_SPECIALIZATION"
        and specialization["projected_envelope_matches"] is True
        and specialization["exact_frames_checked"] == old["steps"] == new["steps"]
        and specialization["actual_fingerprint"] == new["contract"] == approved_tape["contract"]
        and specialization["historical_fingerprint"] == old["contract"]
        and specialization["original_mask_contract"] == expected["input_semantics"]["attention_mask"]
        and specialization["actual_mask_contract"] == actual["input_semantics"]["attention_mask"]
        and actual == accepted_fields and actual["payload"] == expected["payload"] == specialization["matching_payload"]
        and all(expected[k] == actual[k] for k in expected if k != "input_semantics")
        and accepted["terminal_state"]["sha256"] == reference_state["sha256"]
        and result["checks"]["loss_words"] and result["checks"]["terminal_state"])
    return comparison


def timing(row, components, card):
    prior = row["prior_source_free_development"]
    verified(prior["evidence"])
    current = components["current"].get("timing")
    comparable = (components["matched_timing_protocol"] and prior["case"] == row["case"]
                  and prior["model"] == row["checkpoint"] and prior["geometry"] == row["geometry"]
                  and prior["committed_updates"] == 24 and prior["execution_mode"] == components["strategy"]
                  and prior["status"] == "PASS" and card == row["performance_card"])
    if not comparable:
        return dict(status="OPEN", measured=current, card=card, reference_card=row["performance_card"],
                    original_protocol=components["reference"].get("timing"),
                    reason="Matched protocol, card, horizon, mode and signed reference are required",
                    timing_unverified=components["current"].get("timing_unverified"))
    rates = [prior["current_ms_per_update"], prior["historical_reference_ms_per_update"],
             components["reference"]["timing"]["seconds_per_update"] * 1000]
    measured = current["seconds_per_update"] * 1000
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in [measured, *rates]):
        raise ValueError("Invalid qualified or measured timing")
    best = min(rates)
    return dict(status="WITHIN_1_PERCENT" if within_release_budget(measured, best) else "OPEN_PERFORMANCE",
                measured_ms=measured, best_qualified_ms=best, delta_percent=100 * (measured / best - 1),
                reference_ms=rates, authority=prior["evidence"], protocol=current,
                peer_isolation="Requires independent matched peer observations")


def bound_configuration(mode, cfg_pin, row, original, components, metrics):
    if mode == LAYERWISE:
        import yaml
        select = read(components["current"]["observations"]["selection"])
        physical = yaml.safe_load(verified(dict(path=select["config"], sha256=select["config_sha256"])).read_bytes())
        model_path = Path(physical["model_name"])
        names = {"per_device_train_batch_size": "batch_size", "max_seq_length": "max_length"}
        semantics = all(physical[names.get(key, key)] == original["args"][key] for key in SEMANTIC)
        options = original["adapter_config"]
        adapter = (physical["lora_r"] == options["r"] and physical["lora_alpha"] == options["lora_alpha"]
                   and physical["lora_dropout"] == options["lora_dropout"] and physical["lora_bias"] == options["bias"])
        model = (physical["model_revision"] == row["revision"] and physical["dtype"] == "torch.bfloat16")
        source = read(metrics)["execution"].get("source_optimizer_updates")
    else:
        bound = read(metrics.parent / "NATIVE_BINDING.json")
        fit = read(metrics.parent / "FIT_PREPARATION.json")
        request = bound["request"]
        model_path = Path(bound["resolved_model"])
        semantics = all(request["training"][key] == original["args"][key] for key in SEMANTIC)
        adapter = all(request["adapter"][k] == v for k, v in original["adapter_config"].items())
        model = (request["model"]["revision"] == row["revision"] and request["model"]["name_or_path"] == row["checkpoint"]
                 and request["model"]["dtype"] == "bfloat16" and request["training"]["backend"] == "auto")
        source = fit["source_optimizer_updates"]
    return dict(semantics=semantics, adapter=adapter,
                model=model and model_path.name == row["revision"] and sha(model_path / "config.json") == cfg_pin["sha256"],
                resolved_model=str(model_path), source_updates=source)


def installed(args, report):
    evidence = args.trial.resolve(strict=True)
    protocol = read(evidence / "RUN_PROTOCOL.json")
    case = protocol["case"]
    row = roster_case(case, args.inventory)
    mode, = row["reference_strategies"]
    if mode not in (LAYERWISE, BOUNDED):
        raise ValueError("Expected a single alternate strategy in the pinned original roster")
    run = Path(protocol["run_directory"]).resolve(strict=True)
    metrics = run / "training/training_metrics.json"
    provenance = installed_identity(protocol, row, metrics, args.manifest)
    closure = read(evidence / "DEVICE_CLOSE.json")
    if (verified(closure["terminal"]).resolve() != evidence / "TERMINAL.json"
            or verified(closure["result"]).resolve() != run / "PUBLIC_FIT_RESULT.json"
            or run != evidence / "run" or closure["card"] != protocol["stable_card"]):
        raise ValueError("Terminal receipt is from a different public call")
    terminal = read(evidence / "TERMINAL.json")
    public = read(run / "PUBLIC_FIT_RESULT.json")
    pins = verified(protocol["input_pins"])
    inputs = read(pins)
    request_path = verified(dict(path=str(pins.parent / "REQUEST.json"), sha256=inputs["request_sha256"]))
    request = read(request_path)
    raw = verified(dict(path=str(pins.parent / request["dataset"]), sha256=inputs["dataset_sha256"]))
    cfg = dict(path=str(pins.parent / inputs["snapshot"] / "config.json"), **inputs["model_files"]["config.json"])
    verified(cfg)
    if (inputs["baseline_request_sha256"] != row["original_request"]["sha256"]
            or inputs["historical_references_available_to_training"] is not False
            or inputs["runner_sha256"] != sha(pins.parent / "run_public_case.py")):
        raise ValueError("Wrong reference or launcher identity")
    launch = evidence / "RUN_PROTOCOL.json"
    report.update(case=case, metrics_sha256=sha(metrics), manifest_sha256=sha(args.manifest),
                  campaign_protocol=dict(path=str(launch), sha256=sha(launch), bytes=launch.stat().st_size),
                  first_attempt_only=protocol.get("first_attempt_only"), device_close=closure)
    original = read(verified(row["original_request"]))
    old_metrics = verified(row["original_metrics"])
    warmup = evidence / "BOUNDED_UPDATE4_PUBLICATION.json"
    report["strategy"] = mode
    result = compare_alternative(old_metrics, metrics, strategy=mode,
                                 current_warmup=warmup if mode == BOUNDED else None)
    report["components"] = result
    for side in ("reference", "current"):
        if result[side]["status"] != "VERIFIED_STRATEGY_EVIDENCE":
            raise ValueError(f"Missing {side} strategy verification: {result[side].get('unverified', result[side]['guards'])}")
    config = bound_configuration(mode, cfg, row, original, result, metrics)
    pack = compare_outputs(old_metrics, metrics)
    old_export = read(old_metrics.parent / "peft_adapter/adapter_config.json")
    export = Path(public["export"]).resolve(strict=True)
    if not export.is_relative_to(run):
        raise ValueError("Public PEFT directory escaped the actual invocation")
    exported = read(export / "adapter_config.json")
    peft_checks = {k: old_export[k] == exported[k] for k in
                   ("bias", "lora_dropout", "r", "lora_alpha", "peft_type", "revision", "task_type")}
    peft_checks["targets"] = sorted(old_export["target_modules"]) == sorted(exported["target_modules"])
    if mode == LAYERWISE:
        from verify_layerwise_receipts import audit
        report["layerwise_placement"] = audit(evidence)
        ordered = layerwise_inputs(result["reference"]["observations"]["selection"],
                                   result["current"]["observations"]["selection"])
    else:
        ordered = bounded_inputs(row, metrics, result)
        old_cursor = read(old_metrics)["prepared_data_state"]["cursor"]
        new_cursor = read(metrics)["prepared_data_state"]["cursor"]
        cursor_fields = ("version", "epoch", "batch_cursor", "optimizer_step", "accumulation_index",
                         "sample_order_prefix", "prefix_sha256")
        report["cursor_field_comparison"] = {k: new_cursor.get(k) == old_cursor[k] for k in cursor_fields}
        ordered["cursor_counters"] = all(report["cursor_field_comparison"][k] for k in cursor_fields[:5])
        ordered["exact"] = ordered["exact"] and ordered["cursor_counters"]
    receipts = public["execution"]
    origins = public["installed_imports"]
    venv = Path(provenance["venv"]).resolve(strict=True)
    terminal_clean = (terminal["returncode"] == 0 and closure["idle_after_exit"] is True
                      and closure["observed_ns"] >= terminal["ended_ns"] > protocol["started_ns"])
    launched = (public["public_train_called"] is True and public["status"] == "returned"
                and Path(public["metrics"]).resolve() == metrics.resolve()
                and protocol["fresh_compile_cache"] is True and protocol["baseline_reference_visible_in_train"] is False
                and public["frozen_commit"] == protocol["source_commit"] == provenance["canonical_commit"] == request["frozen_commit"]
                and public["distribution_version"] == protocol["installed_version"] == request["distribution_version"] == "0.3.1"
                and provenance["status"] == "CLEAN_OFFLINE_PIP_PROVENANCE_PASS"
                and set(origins) == {"tt_finetune", "native_engine"} and
                all(Path(v).resolve(strict=True).is_relative_to(venv) for v in origins.values()))
    request_exact = (request["case"] == public["case"] == protocol["case"] == case
                     and request["revision"] == public["revision"] == row["revision"]
                     and request["checkpoint"] == public["checkpoint"] == row["checkpoint"]
                     and public["request_sha256"] == sha(request_path)
                     and public["dataset_sha256"] == row["dataset"]["sha256"] == sha(raw)
                     and request["adapter_config"] == original["adapter_config"]
                     and request["data_config"] == original["data_config"]
                     and request["args"] == {k:v for k,v in original["args"].items() if k not in {"output_dir","compile_cache_dir"}})
    numerical = result["checks"]
    public_workers = public["worker_modules"]
    devices = result["current"]["observations"]
    checks = dict(
        complete_numerical_state=numerical["distinct_runs"] and numerical["loss_words"] and numerical["terminal_state"]
            and numerical.get("learning_rate_words", True) and pack["checks"]["packed_parameters_and_both_AdamW_moments_exact"],
        physical_execution=terminal_clean and numerical["reference_guards"] and numerical["current_guards"]
            and Path(devices["device_node"]).resolve() == Path(closure["device"]).resolve(),
        input_progression=ordered["exact"] and numerical.get("training_inputs", numerical.get("input_payload_authority", False)),
        checkpoint_export=all(pack["checks"].values()) and all(peft_checks.values())
            and pack["export_rank"] == row["geometry"]["R"] and pack["export_alpha"] == row["geometry"]["alpha"],
        zero_Source=type(config["source_updates"]) is int and config["source_updates"] == 0
            and bool(public_workers) and all("source_worker" not in worker for worker in public_workers),
        model_config_and_data=launched and request_exact and config["model"] and config["semantics"] and config["adapter"]
            and numerical.get("geometry", True),
        correct_automatic_strategy=receipts["requested"] == "auto" and receipts["selected_path"] == mode
            and receipts["status"] == "reported" and result["current"]["guards"]["mode"],
        actual_update_horizon=numerical["completed_updates"] and result["current"]["completed_updates"]
            == public["expected_updates"] == request["args"]["max_steps"] == original["args"]["max_steps"] == 24)
    report.update(checkpoint=pack, export_config_checks=peft_checks, bound_configuration=config,
                  decision_checks=checks, matching_numerical_evidence=all(checks.values()),
                  ordered_input_frames=ordered, timing_comparison=timing(row, result, protocol["stable_card"]),
                  peer_context=protocol.get("concurrent_peer"), worker_modules=public_workers)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inventory", "manifest", "trial"):
        parser.add_argument(key, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = dict(case=args.trial.name, scope="INSTALLED_HARDWARE_COMPONENT_COMPARISON", matching_numerical_evidence=False,
                  metrics_sha256=None, decision_checks={}, timing_comparison=dict(status="OPEN"))
    try:
        installed(args, report)
    except (KeyError, ValueError, TypeError, OSError, ImportError, RuntimeError) as error:
        report["unverified"] = f"{type(error).__name__}: {error}"
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(case=args.trial.name, checks=report["decision_checks"], time=report["timing_comparison"]["status"],
                          unverified=report.get("unverified"))))
    return 0 if report["matching_numerical_evidence"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
