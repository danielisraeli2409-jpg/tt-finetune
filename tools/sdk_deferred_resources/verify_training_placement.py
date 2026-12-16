"""Audit the sealed device accounting and byte-level matched control after real execution."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit_execution(source, trial, request):
    exe = trial / "execution"
    results = read(exe / "native_program_metrics.json")
    approved = source / "APPROVED.json"
    plan = read(approved)
    identity = read(source / "INPUT.json")
    public = source == trial / "recording/bound"
    status = read((request.parent if public else trial) / "supervision.json")
    if public:
        execution = read(trial / "training_metrics.json")["execution"]
        report = read(trial / "FIT_PREPARATION.json")
        decision = read(trial / "recording/DECISION.json")
        loaded = read(request.parent / "loaded-runtime.json")["resolved_selected_files"]
        runtime = execution["runtime"]
        actual = execution["approved_recording"]
        profile = read(request)["launch_profile"]
        check(digest(Path(profile["path"])) == profile["sha256"]
              and read(Path(profile["path"]))["deferred_recording_builds"] == decision["builds"]
              and loaded["controller.so"] == runtime["path"]
              and digest(Path(runtime["path"])) == runtime["sha256"] == actual["controller_sha256"]
              == decision["builds"]["physical"]["controller_sha256"]
              and actual["sha256"] == digest(approved) and Path(actual["path"]) == approved
              and decision["recording"] == actual and decision["request_sha256"] == digest(request)
              and decision["program"] == identity["program"] == execution["program"]
              and identity["inputs"] == read(request)["inputs"]
              and actual["inputs_sha256"] == identity["inputs"]["sha256"] == plan["inputs_sha256"]
              and execution["recording_placement"] == read(exe / "NATIVE_STEP_WORDS.bin.placement.json")
              and report["source_optimizer_updates"] == 0 and not execution["fallback"], "Missing public execution proof")
    else:
        receipt = read(trial / "CHECK.json")
        check(receipt["verified"] and receipt["mode"] == "train"
              and receipt["approval_sha256"] == digest(approved), "Missing controller receipt")
    bound = read(request)["binding"]
    check(digest(request) == identity["request"] and digest(Path(bound["path"])) == bound["sha256"]
          and read(Path(bound["path"]))["source_optimizer_updates"] == 0, "Wrong request or Source binding")
    check(status["returncode"] == 0 and status["safety_event"] is None and results["device_closed"]
          and read(exe / "NATIVE_STEP_WORDS.bin.approved.json") == plan, "Missing execution proof")
    check(results["complete_original_forward_loss_backward_remat_clipping_AdamW_graph_executed"]
          and results["no_HOST_numerical_submissions_inside_each_region"]
          and not any(results[k] for k in ("HOST_allocations_or_retirements_during_execution",
                       "HOST_hardware_workload_submissions_during_execution", "source_scope_HOST_recurrent_execution"))
          and results["model_training_steps"] == results["device_epoch_counter_after_execution"]
          == plan["steps"] > 0, "Wrong update count")
    check(any(r["updated_sample_16bit_words"] for r in results["physical_optimizer_samples"]), "No state change")
    state = read(exe / "NATIVE_STEP_WORDS.bin.TERMINAL_STATE.json")
    check(state["all_physical_words_finite"] and state["observed_after_real_terminal_CQ_completion"]
          and state["includes_internal_rank_parameter_and_moment_padding"] and state["steps"] == plan["steps"]
          and state["bytes"] == (exe / "NATIVE_STEP_WORDS.bin.TERMINAL_STATE.bin").stat().st_size, "Incomplete state")
    physical = read(exe / "NATIVE_STEP_WORDS.bin.placement.json")
    seal, close, child = (physical[k] for k in ("sealed", "before_close", "child"))
    passive = results["passive_allocator_observation"]
    check(physical["commands"] == plan["commands"] and physical["domains"] == plan["domains"]
          and not (child["allocated"] or child["unexpected"] or seal["unexpected"] or close["unexpected"])
          and seal["allocated"] == close["allocated"] == len(plan["roots"]) == passive["original_allocation_samples"]
          and seal["retired"] == plan["recording_retirements"]
          and close["retired"] + close["remaining_at_close"] == close["allocated"]
          and seal["peak_per_bank"] == close["peak_per_bank"] == plan["peak_per_bank"]
          and not (passive["original_failed_allocations"] or passive["query_failures"]
                   or passive["unclassified_allocator_observed"]), "Unplanned physical storage")
    banks = plan["domains"]["dram"]["banks"]
    peak = plan["peak_per_bank"][0] * banks
    observed = passive["maximum_observed_registered_mesh_DRAM_allocated_bytes"]
    stats, = (row["maximum_observed"] for row in passive["domains"]
              if "leased_mesh_allocator" in row["roles"] and row["pool"] == "DRAM")
    check(observed == peak == stats["allocated_bytes_per_bank"] * banks, "Physical peak mismatch")
    w = results["physical_workspace"]
    check(w["allocation_receipts"] == plan["receipts"]
          and w["SDK_allocations_routed"] == w["fixed_offset_matched_requests"] == physical["workspace_requests"],
          "Workspace mismatch")
    clocks = results["direct_preparation_monotonic_ns"]
    proof = dict(updates=plan["steps"], source_updates=0, complete_tiled_state_bytes=state["bytes"],
                 device_closed=True, command_regions=plan["commands"],
                planning_seconds=plan["verification_seconds"], controller_seconds=status["elapsed_seconds"],
                runtime_entry_to_commands_seconds=(clocks["runtime_commands_recorded"]-clocks["runtime_entered"])/1e9,
                public_request=public, preparation=report if public else None,
                numerical_compilation="public_fit" if public else "reused", sealed=seal, before_device_close=close,
                planned_mesh_DRAM_bytes=peak, measured_mesh_DRAM_bytes=observed,
                free_outside_largest_block_at_peak_bytes=banks*(stats["free_bytes_per_bank"]-stats["largest_free_bytes_per_bank"]),
                bank_padding_at_peak_bytes=plan["peak_bank_padding_bytes"], workspace_requests=w["SDK_allocations_routed"],
                workspace_reserved=w["reserved_global_bytes"], workspace_peak=w["peak_live_routed_workspace_bytes_NOT_total_device_peak"])
    return proof, results


def compare(source, trial, reference, request):
    proof, results = audit_execution(source, trial, request)
    exe = trial / "execution"
    original = read(reference / "native_program_metrics.json")
    if proof["public_request"]:
        adapter = "adapter_model.safetensors"
        check(digest(trial / "peft_adapter" / adapter) == digest(reference.parent / "peft_adapter" / adapter),
              "Exported adapter changed")
    check(proof["updates"] == original["model_training_steps"] == 24
          and results["prepared_data_state"] == original["prepared_data_state"], "Wrong training or input scope")
    artifacts = {}
    for suffix in ("", ".FORWARD_SNAPSHOT.bin", ".TERMINAL_STATE.bin"):
        name = "NATIVE_STEP_WORDS.bin" + suffix
        artifacts[name] = digest(exe / name)
        check(artifacts[name] == digest(reference / name) and (exe / name).stat().st_size > 0, name)
    timings = []
    for result in (original, results):
        window = result["matched_HOST_wall4plus20_timing"]
        check(window["warmup_steps"] == 4 and window["measured_steps"] == 20 and
              window["HOST_cpu"] == original["matched_HOST_wall4plus20_timing"]["HOST_cpu"]
              and not window["HOST_coordination_between_measured_updates"], "Different measurement")
        timings.append(window["mean_full_step_wall_ms"])
    check(0 < timings[1] <= timings[0] * 1.003, "Unmatched performance")
    return dict(**proof, contract="PREPARED_TRAINING_CONTROL_WITH_SEALED_INTERLEAVED_DRAM_V1",
                reference=str(reference), trial=str(trial), reference_and_actual_sha256=artifacts,
                exact_prepared_data_state=True, reference_and_actual_ms=timings,
                percent_change=100*(timings[1]/timings[0]-1),
                limitations=["Mesh DRAM peak includes reserved workspace, excludes firmware and HOST",
                             "Original control has no independent full gradient dump",
                             "Prepared kernel cache may be reused, no cold SDK build claim"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "trial", "reference", "request"):
        parser.add_argument(key, type=lambda path: Path(path).resolve(strict=True))
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
