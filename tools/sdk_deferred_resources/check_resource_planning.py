"""Connect actual SDK construction evidence to the original interval planner."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path

from native_engine.deferred_resource_planning import (
    StorageDomain,
    plan_storage_intervals,
    storage_intervals,
)
from native_engine.segmented_workspace import verify_segmented_plan
from native_engine.structural import pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.evidence.resolve(strict=True)
    output = args.output.absolute()
    output.mkdir()
    domain_path = source / "RESOURCE_DOMAIN.json"
    events_path = source / "BUFFER_RESOURCE_EVENTS.json"
    small_path = source / "PLANNABLE_BUFFER_RESOURCE_EVENTS.json"
    domain = StorageDomain(**json.loads(domain_path.read_bytes()))
    events = json.loads(events_path.read_bytes())
    small = json.loads(small_path.read_bytes())
    bundle = Path(__file__).resolve().parents[2] / "native_engine/resources/original-optimization"
    packer = bundle / "originals/pack_interval_offsets10064"
    checks = 0

    def check(value, why):
        nonlocal checks
        checks += 1
        if not value:
            raise AssertionError(why)

    over = plan_storage_intervals(events, domain=domain, directory=output / "oversized", packer=packer)
    check(over["status"] == "VERIFIED_LIVE_BYTES_EXCEED_DOMAIN", "oversized graph admitted")
    check(over["root_count"] == 42 and over["alias_count"] == 41,
          "borrowed mirrors or aliases were counted as physical allocations")
    check(over["peak_per_bank"] == 5368709120 and over["live_at_boundary"] == [],
          "actual oversized lifetimes changed")
    check(over["deficit_per_bank"] == over["peak_per_bank"] - domain.capacity_per_bank,
          "exact owner deficit was not reported")
    result = plan_storage_intervals(small, domain=domain, directory=output / "fitting", packer=packer)
    check(result["status"] == "RECORDED_DOMAIN_PLACEMENT_VERIFIED", "original planner did not fit control")
    check(result["root_count"] == 3 and result["alias_count"] == 1, "storage identity mismatch")
    check(result["peak_per_bank"] == 8192 and result["independent_overlap_check"]["requests"] == 3,
          "complete trace gained a fabricated terminal request")
    check(result["complete_training_program"] is False and result["retirements_inferred"] is False,
          "component result overstated coverage or invented retirement")

    # Preserve the pre-existing failed-prefix verifier contract, using this
    # same actual trace's last allocation as the previously failed request.
    prefix = copy.deepcopy(result["snapshot"])
    prefix["allocation_receipts"] = prefix["allocation_receipts"][:-2]
    failed = {key: result["intervals"][-1][key] for key in ("bytes_per_bank", "alignment")}
    legacy = bundle / "originals/check_workspace_intervals10050.py"
    authority = json.loads((bundle / "ARTIFACTS.json").read_bytes())
    check(pin(legacy)["sha256"] == authority["assets"][legacy.name], "original checker changed")
    spec = importlib.util.spec_from_file_location("deferred_original_interval_check", legacy)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    old_checked = original.check(prefix, result["placement"], failed)
    checked = verify_segmented_plan(prefix, result["placement"], failed)
    check(checked["requests"] == old_checked["requests"] == 3
          and checked["peak_per_bank"] == old_checked["peak_per_bank"],
          "existing failed-prefix verification contract changed")

    corruptions = []
    changed = copy.deepcopy(small); del changed[0]["owner"]; corruptions.append(changed)
    changed = copy.deepcopy(small); changed[1]["owner"] = -1; corruptions.append(changed)
    changed = copy.deepcopy(small); changed[0]["pool"] = 1; corruptions.append(changed)
    changed = copy.deepcopy(small); changed[0]["bytes_per_bank"] = 64; corruptions.append(changed)
    changed = copy.deepcopy(small); changed.append(changed[-1]); corruptions.append(changed)
    changed = copy.deepcopy(small); changed.insert(1, changed[0]); corruptions.append(changed)
    changed = copy.deepcopy(small); changed[1]["event"] = "cb_allocate"; corruptions.append(changed)
    changed = copy.deepcopy(small); changed[0]["allocator_identity"] += 1; corruptions.append(changed)
    for changed in corruptions:
        rejected = False
        try:
            storage_intervals(changed, domain=domain)
        except ValueError:
            rejected = True
        check(rejected, "incomplete/invalid ownership or physical contract was admitted")
    receipt = dict(
        status="PASS", checks=checks,
        scope="ACTUAL_SDK_BUFFER_EVENTS_TO_ORIGINAL_INTERVAL_PLANNER;NOT_COMPLETE_RECORDING",
        sources=[pin(path) for path in (domain_path, events_path, small_path)],
        construction_build=pin(source / "BUILD.json"),
        producer=pin(Path(__file__).resolve()),
        engine_bridge=pin(bundle.parents[1] / "deferred_resource_planning.py"),
        existing_verifier=pin(bundle.parents[1] / "segmented_workspace.py"),
        oversized=over, fitting=result,
        physical_devices_opened=0, training_updates=0,
        existing_failed_prefix_verifier_preserved=True,
    )
    (output / "RESULT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(status="PASS", checks=checks, scope=receipt["scope"],
                          physical_devices_opened=0, training_updates=0)))


if __name__ == "__main__":
    main()
