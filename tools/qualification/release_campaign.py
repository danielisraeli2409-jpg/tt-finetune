"""Freeze an installed candidate and retain every attempt in the 105-row release ledger.

The inventory is immutable. The campaign document is the only live ledger after
freeze. Collecting a public result cannot grant independent numerical credit.
"""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import tempfile
from time import time_ns

from compare_control import pin
from compare_reference import closed, require
from compare_resident import installed_identity, read, sha, verified, within_release_budget


def wheel_identity(manifest, installed):
    build = read(manifest)
    version = build["version"]
    revision = build["canonical_commit"]
    require(build["status"] == "LOCAL_ASSEMBLY_COMPLETE" and version == "0.3.1"
            and build["published"] is False, "local release build")
    dist = build["wheels"]
    require("tt-finetune" in dist and len(dist) == build["wheel_count"], "wheel inventory")
    evidence = {key: pin(installed / name) for key, name in (
        ("pip_provenance", "install/pip-provenance.json"),
        ("pip_report", "install/pip-install-report.json"),
        ("resources", "host-verify.log"), ("elf", "elf.json"), ("inventory", "COMPLETE.json"))}
    provenance, report, host, elf, inventory = (read(i["path"]) for i in evidence.values())
    require(provenance["status"] == "CLEAN_OFFLINE_PIP_PROVENANCE_PASS"
            and provenance["canonical_commit"] == revision == host["release_candidate_commit"]
            and Path(provenance["venv"]) == installed / "venv"
            and provenance["requested"] == f"tt-finetune=={version}"
            and provenance["project_wheels"] == len(dist), "isolated installation")
    require(host["status"] == "INSTALLED_HOST_RESOURCE_CLOSURE_PASS"
            and host["host_components_rebuilt"] is False and elf["count"] == elf["passed"] > 0
            and not any(elf[k] for k in ("failures", "nonbaseline_ISA_notes",
                                         "absolute_paths", "soname_conflicts")), "host checks")
    resolved = {item["metadata"]["name"].lower().replace("_", "-"): item for item in report["install"]}
    require(len(resolved) == len(report["install"]), "unambiguous pip resolution")
    hashes = {}
    for name, w in dist.items():
        file = manifest.parent / "wheelhouse" / w["filename"]
        check = resolved[name]
        require(file.resolve(strict=True).parent == manifest.parent / "wheelhouse"
                and file.stat().st_size == w["bytes"] and name == w["name"]
                and version == w["version"] == host["distributions"][name] == check["metadata"]["version"]
                and sha(file) == check["download_info"]["archive_info"]["hashes"]["sha256"] == w["sha256"],
                f"installed artifact {name}")
        hashes[name] = w["sha256"]
    require(inventory["manifest_sha256"] == sha(manifest) and inventory["frozen_commit"] == revision
            and inventory["distribution_version"] == version, "projected launch inventory")
    return dict(manifest=pin(manifest), engine=revision, wheels=hashes,
                primary_sdk=build["sdk_bundle_id"], supplemental_sdk=build["deferred_runtime"]["deferred"],
                **evidence)


def candidate(ledger, manifest, installed):
    require(ledger["frozen_candidate"] is None and not ledger["controls"] and
            all(not r["attempts"] and set(r["status"].values()) == {"OPEN"} for r in ledger["rows"]),
            "no verdicts carried across candidates")
    identity = wheel_identity(manifest, installed)
    inventory = read(identity["inventory"]["path"])
    require(ledger["inventories"] == inventory["inventories"], "inventory witnesses")
    for item in ledger["inventories"]:
        verified(item)
    cases = {r["case"]: r for r in inventory["rows"]}
    require(Counter(r["population"] for r in ledger["rows"]) == {"qualification": 75, "functional": 30}
            and len(inventory["rows"]) == len(cases) == len({r["case"] for r in ledger["rows"]}) == 105,
            "complete unique requests")
    for row in ledger["rows"]:
        projected = cases[row["case"]]
        require(all(projected[k] == row[k] for k in
                    ("revision", "checkpoint", "dataset", "request", "geometry", "expected_updates"))
                and row["expected_updates"] == (24 if row["population"] == "qualification" else 5),
                row["case"] + " original request")
        for key in ("request", "dataset"):
            verified(row[key])
    return identity


def identify(row, frozen, trial):
    protocol = read(trial / "RUN_PROTOCOL.json")
    require(protocol["case"] == row["case"] and protocol["purpose"] == "installed_public"
            and Path(protocol["run_directory"]) == trial / "run"
            and protocol["source_commit"] == frozen["engine"]
            and protocol["manifest_sha256"] == frozen["manifest"]["sha256"]
            and protocol["started_ns"] >= frozen["sealed_ns"]
            and all(protocol[k] == frozen[k] for k in ("pip_provenance", "pip_report", "inventory")),
            "frozen commit, wheels, installation and launch boundary")
    require(protocol["fresh_compile_cache"] is True
            and protocol["baseline_reference_visible_in_train"] is False, "no prepared plans")
    verified(frozen["manifest"])
    for key in ("pip_provenance", "pip_report", "inventory", "runner"):
        verified(protocol[key])
    stage = verified(protocol["input_pins"])
    inputs = read(stage)
    request = read(stage.parent / "REQUEST.json")
    require(inputs["request_sha256"] == sha(stage.parent / "REQUEST.json")
            and inputs["baseline_request_sha256"] == row["request"]["sha256"]
            and inputs["dataset_sha256"] == row["dataset"]["sha256"]
            and inputs["historical_references_available_to_training"] is False
            and inputs["runner_sha256"] == protocol["runner"]["sha256"]
            and request["case"] == row["case"] and request["checkpoint"] == row["checkpoint"]
            and request["revision"] == row["revision"]
            and request["args"]["max_steps"] == row["expected_updates"], "frozen inputs")
    return protocol, inputs


def intake(row, frozen, trial):
    protocol, inputs = identify(row, frozen, trial)
    terminal = trial / "TERMINAL.json"
    close = trial / "DEVICE_CLOSE.json"
    result = trial / "run/PUBLIC_FIT_RESULT.json"
    attempt = dict(protocol=pin(trial / "RUN_PROTOCOL.json"), started_ns=protocol["started_ns"],
                   card=protocol["stable_card"], gates=dict.fromkeys(row["status"], "OPEN"))
    if not terminal.exists():
        attempt["result"] = "NO_TERMINAL_RECEIPT"
        return attempt
    status = read(terminal)
    attempt.update(terminal=pin(terminal), ended_ns=status["ended_ns"], returncode=status["returncode"])
    if result.exists():
        attempt["public_result"] = pin(result)
    if close.exists():
        attempt["closure"] = pin(close)
    if status["returncode"] != 0:
        attempt["result"] = "LAUNCH_FAILED"
        attempt["gates"]["functional"] = "FAILED"
        return attempt
    if not close.exists() or not result.exists():
        attempt["result"] = "MISSING_CLOSURE_OR_RESULT"
        return attempt
    _, fit = closed(trial, source=False)
    metrics = trial / "run/training/training_metrics.json"
    installed_identity(protocol, row, metrics, verified(frozen["manifest"]))
    require(fit["status"] == "returned" and fit["public_train_called"] is True
            and fit["request_sha256"] == inputs["request_sha256"]
            and fit["dataset_sha256"] == row["dataset"]["sha256"]
            and fit["frozen_commit"] == frozen["engine"] and fit["execution"]["requested"] == "auto"
            and fit["worker_modules"] and not any("source_worker" in k for k in fit["worker_modules"])
            and Path(fit["metrics"]).resolve(strict=True) == metrics
            and all(fit[k] == row[k] for k in ("case", "checkpoint", "revision", "expected_updates")),
            "closed ordinary public training")
    attempt.update(metrics=pin(metrics), strategy=fit["execution"]["selected_path"],
                   elapsed_seconds=fit["fit_elapsed_seconds"], result="CLOSED_REQUIRES_COMPARISON")
    return attempt


def compare_functional(row, attempt, evidence):
    """The five-update campaign has its own trajectory and timing contracts."""
    r = read(evidence)
    protocol = read(verified(attempt["protocol"]))
    require(row["expected_updates"] == 5 and row["population"] == "functional"
            and r["case"] == row["case"] and attempt["result"] == "CLOSED_REQUIRES_COMPARISON"
            and r["public"] == attempt["public_result"] and r["manifest"] == protocol["manifest_sha256"]
            and r["independent_numerical_qualification"] is False, "five-update evidence binding")
    checks = r["checks"]
    if attempt["strategy"] == "original_layerwise":
        require(r["campaign_protocol"] == attempt["protocol"] and r["metrics"] == attempt["metrics"]
                and r["strategy"] == attempt["strategy"] and len(r["losses_f32le"]) == 5,
                "layerwise worker identity")
        proof = r["physical"]
        measured = proof["placement"]
        require(measured["unexpected"] == 0 and measured["hardware_run"] and
                measured["allocated"] == measured["retired"] + measured["live_until_close"]
                and measured["peak_per_bank"][0] <= proof["planned_DRAM_per_bank"]
                and measured["peak_per_bank"][1] <= proof["planned_L1_per_bank"],
                "verified PJRT placement")
        for item in [proof["plan"], proof["actual"], *proof["workers"]]:
            verified(item)
        require(verified(proof["actual"]).parent == verified(r["current_selection"]).parent,
                "actual placement belongs to current selection")
        mandatory = {"losses", "state", "optimizer_options", "no_source", "native", "frames", "tokens", "cursor"}
        timing = dict(status=r["timing"], step_e2e_seconds=r["step_e2e_seconds"])
    else:
        require(attempt["strategy"] == "native_device_owned" and r["current_time"]["metrics"] == attempt["metrics"]
                and len(r["current_time"]["ms"]) == len(r["previous_time"]["ms"]) == 5,
                "installed recording measurement")
        proof = r["observation"]
        require(proof["updates"] == 5 and proof["device_closed"] and
                proof["sealed"]["unexpected"] == proof["before_device_close"]["unexpected"] == 0
                and proof["planned_mesh_DRAM_bytes"] == proof["measured_mesh_DRAM_bytes"],
                "five-update recording conformance")
        mandatory = {"all_artifacts", "cursor", "frames", "horizon", "losses", "no_source", "safety", "state", "tokens"}
        timing = dict(status=r["timing"], measured_ms=r["current_time"]["recurring_ms"],
                      previous_ms=r["previous_time"]["recurring_ms"])
        require(0 < timing["measured_ms"] and 0 < timing["previous_ms"], "positive observed intervals")
        # A development performance observation is separate from matched card qualification.
    require(mandatory <= checks.keys(), "five-update comparison coverage")
    exact = r["status"] == "EXACT_INSTALLED_REGRESSION" and all(v is True for v in checks.values())
    attempt.update(comparison=pin(evidence), timing=timing,
                   result="EXACT_REGRESSION" if exact else "REGRESSION_REVIEW")
    if exact:
        attempt["gates"].update(functional="PASS", physical="PASS", lifecycle="PASS",
                                same_engine_regression="PASS")
    if timing["status"] == "OPEN_PERFORMANCE":
        attempt["gates"]["performance"] = "FAILED"


def compare_qualified(row, attempt, evidence):
    """Only award the tested properties of the existing 24-update comparators."""
    r = read(evidence)
    require(row["expected_updates"] == 24 and r["case"] == row["case"]
            and attempt["result"] == "CLOSED_REQUIRES_COMPARISON", "closed 24-update comparison")
    protocol = read(verified(attempt["protocol"]))
    require(r["manifest_sha256"] == protocol["manifest_sha256"], "comparison release identity")
    if "installed_recording" in r:
        binding = r["installed_recording"]
        require(r["scope"] == "INSTALLED_HARDWARE_COMPONENT_COMPARISON"
                and binding["selected"] == attempt["strategy"] == "native_device_owned"
                and all(attempt[k] in binding["artifacts"] for k in
                        ("protocol", "terminal", "closure", "public_result", "metrics")), "recording identity")
        for item in binding["artifacts"]:
            verified(item)
        proof = binding["physical"]
        require(proof["source_updates"] == proof["sealed"]["unexpected"]
                == proof["before_device_close"]["unexpected"] == 0
                and proof["updates"] == 24 and proof["device_closed"] is True
                and proof["planned_mesh_DRAM_bytes"] == proof["measured_mesh_DRAM_bytes"], "physical receipt")
        checks = r["checks"]
        mandatory = ("full_original_horizon", "raw_terminal_verified", "complete_terminal_state",
                     "every_raw_loss_word", "packed_parameters_and_both_AdamW_moments_exact",
                     "exported_PEFT_matches_checkpoint_words", "checkpoint_clocks_exact",
                     "raw_dataset_exact", "loaded_checkpoint_and_revision", "automatic_execution_request",
                     "bound_training_options", "bound_adapter_options", "zero_Source_updates")
    else:
        require(r["metrics_sha256"] == attempt["metrics"]["sha256"]
                and r["strategy"] == attempt["strategy"] and r["campaign_protocol"] == attempt["protocol"],
                "alternative strategy identity")
        checks = r["decision_checks"]
        mandatory = ("actual_update_horizon", "complete_numerical_state", "physical_execution",
                     "input_progression", "checkpoint_export", "zero_Source", "model_config_and_data",
                     "correct_automatic_strategy")
    if attempt["strategy"] == "original_layerwise":
        physical = r["layerwise_placement"]
        require(verified(physical["actual"]).parent ==
                Path(r["components"]["current"]["observations"]["selection"]).parent
                and physical["placement"]["unexpected"] == 0
                and physical["placement"]["hardware_run"] is True, "Layerwise placement belongs to worker")
    require(set(mandatory) <= checks.keys(), "comparison completeness")
    attempt["comparison"] = pin(evidence)
    exact = (r["matching_numerical_evidence"] is True and all(v is True for v in checks.values())
             and r["ordered_input_frames"]["exact"] is True)
    attempt["result"] = "EXACT_REGRESSION" if exact else "REGRESSION_REVIEW"
    if exact:
        attempt["gates"].update(functional="PASS", physical="PASS", lifecycle="PASS",
                                same_engine_regression="PASS")
    timing = r["timing_comparison"]
    attempt["timing"] = timing
    if exact and timing["status"] == "WITHIN_1_PERCENT":
        require(within_release_budget(timing["measured_ms"], timing["best_qualified_ms"]), "timing arithmetic")
        attempt["gates"]["performance"] = "PASS"
    elif timing["status"] == "OPEN_PERFORMANCE":
        attempt["gates"]["performance"] = "FAILED"


def save(path, document):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for name in ("preflight", "freeze"):
        p = sub.add_parser(name)
        p.add_argument("manifest", type=Path)
        p.add_argument("installation", type=Path)
    p = sub.add_parser("collect")
    p.add_argument("trial", type=Path)
    p.add_argument("--comparison", type=Path)
    ap.add_argument("ledger", type=Path)
    a = ap.parse_args()
    path = a.ledger.resolve(strict=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = read(path)
        if a.action in ("preflight", "freeze"):
            root = a.installation.resolve(strict=True)
            identity = candidate(ledger, a.manifest.resolve(strict=True), root)
            if a.action == "preflight":
                print(identity["engine"], len(identity["wheels"]), "dry-run only")
                return
            require(not list(root.glob("*/RUN_PROTOCOL.json")), "separate untested installation")
            ledger["frozen_candidate"] = dict(identity, sealed_ns=time_ns())
        else:
            trial = a.trial.resolve(strict=True)
            frozen = ledger["frozen_candidate"]
            require(frozen and trial.parent == Path(frozen["inventory"]["path"]).parent, "approved installation")
            case = read(trial / "RUN_PROTOCOL.json")["case"]
            row, = (r for r in ledger["rows"] if r["case"] == case)
            attempt = intake(row, frozen, trial)
            # Include any interrupted or unscored first launch before attaching a later result.
            history = row["attempts"]
            for p in trial.parent.glob("*/RUN_PROTOCOL.json"):
                item = read(p)
                if (item["case"] == case and item["purpose"] == "installed_public"
                        and item["started_ns"] < attempt["started_ns"]
                        and not any(old["protocol"] == pin(p) for old in history)):
                    raise ValueError("Earlier attempt must be preserved first: " + str(p))
            existing = next((old for old in history if old["protocol"]["path"] == attempt["protocol"]["path"]), None)
            if existing:
                require(existing is history[-1] and "comparison" not in existing and
                        all(existing[k] == attempt.get(k) for k in existing if k not in ("gates", "result")),
                        "immutable first and scored attempts")
                history.pop()
            if a.comparison:
                verifier = compare_qualified if row["population"] == "qualification" else compare_functional
                verifier(row, attempt, a.comparison.resolve(strict=True))
            history.append(attempt)
            row["status"] = attempt["gates"].copy()
        save(path, ledger)


if __name__ == "__main__":
    main()
