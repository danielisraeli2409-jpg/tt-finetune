"""Check actual SDK resource composition and reuse the original interval planner."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

from native_engine.deferred_resource_planning import (
    StorageDomain, collected_storage_events, plan_collected_storage,
)
from native_engine.structural import pin
from native_engine import deferred_resource_planning, segmented_workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operations", type=Path, required=True)
    parser.add_argument("--oversized", type=Path, required=True)
    parser.add_argument("--matmul", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    inputs = args.output / "inputs"
    inputs.mkdir()
    implementation = []
    for source in (Path(__file__), Path(deferred_resource_planning.__file__), Path(segmented_workspace.__file__)):
        preserved = inputs / source.name
        shutil.copy2(source, preserved)
        expected, archived = pin(source), pin(preserved)
        if expected["sha256"] != archived["sha256"]:
            raise ValueError("Resource-check implementation changed during preservation")
        implementation.append(dict(original=expected, preserved=archived))
    original = Path(__file__).resolve().parents[2] / "native_engine/resources/original-optimization"
    packer = original / "originals/pack_interval_offsets10064"
    results, sources = {}, []
    cases = [("operations", args.operations), ("oversized", args.oversized)]
    if args.matmul is not None:
        cases.append(("matmul", args.matmul))
    for name, directory in cases:
        graph_path, domain_path = directory / "RESOURCE_GRAPH.json", directory / "RESOURCE_DOMAIN.json"
        receipt = directory / "RESULT.json"
        if receipt.exists():
            native = json.loads(receipt.read_bytes())
            if (native["overlay_used"] or native["overlay_loaded"] or not native["native_origins_valid"]
                    or native["compile_returncode"] != 0 or native["run_returncode"] != 0
                    or native["control_result"]["status"] != "PASS"):
                raise ValueError("Unverified native SDK control")
        else:
            receipt = directory / "BUILD.json"
        graph = json.loads(graph_path.read_bytes())
        domain = StorageDomain(**json.loads(domain_path.read_bytes()))
        results[name] = plan_collected_storage(
            graph, domain=domain, directory=args.output / name, packer=packer,
        )
        sources += [pin(path) for path in (graph_path, domain_path, receipt)]
    checks = 0

    def check(value, reason):
        nonlocal checks
        checks += 1
        if not value:
            raise AssertionError(reason)

    check(results["operations"]["status"] == "RECORDED_DOMAIN_PLACEMENT_VERIFIED",
          "Actual factory/cache resources did not fit the original interval planner")
    check(results["operations"]["actual_sdk_programs_checked"] == 4
          and results["operations"]["actual_sdk_uploads_checked"] == 1,
          "Actual operation/cache/initializer effects were omitted")
    check(results["operations"]["actual_sdk_compiled_programs_recorded"] == 4,
          "Actual cache invocation omitted its original compiled resource metadata")
    check(results["operations"]["actual_sdk_binary_dependencies_checked"] == 4,
          "Actual cache invocation omitted its retained kernel binary owner")
    check(results["operations"]["live_at_boundary"] == []
          and not results["operations"]["complete_training_program"],
          "Collector leaked ownership or overstated full-program scope")
    check(results["oversized"]["status"] == "VERIFIED_LIVE_BYTES_EXCEED_DOMAIN",
          "Over-capacity real SDK descriptions were admitted")
    check(results["oversized"]["root_count"] == 41
          and results["oversized"]["alias_count"] == 1,
          "Actual physical alias was charged as another allocation")
    check(results["oversized"]["controller_boundaries"] == ["startup-to-recurrent", "terminal"],
          "Cross-region lifetime boundaries were lost")

    graph = json.loads((args.operations / "RESOURCE_GRAPH.json").read_bytes())
    corruptions = []
    if args.matmul:
        plan = results["matmul"]
        check(plan["status"] == "RECORDED_DOMAIN_PLACEMENT_VERIFIED"
              and plan["actual_sdk_programs_checked"] == plan["actual_sdk_compiled_programs_recorded"]
              == plan["actual_sdk_binary_dependencies_checked"] == 4,
              "Missing 1D/2D compiled matmul dependencies")
        check(plan["root_count"] == 10 and plan["alias_count"] == 10
              and plan["controller_boundaries"] == ["startup-to-recurrent", "terminal"] * 2
              and not plan["live_at_boundary"] and not plan["complete_training_program"],
              "Matmul retirement or domain scope changed")
        capture = json.loads((args.matmul / "RESOURCE_GRAPH.json").read_bytes())
        programs = capture["programs"]
        check(len(programs) == 4 and len({p["cache_hash"] for p in programs}) == 2,
              "Matmul factory coverage changed")
        for miss, hit in zip(programs[::2], programs[1::2]):
            check(not miss["cache_hit"] and hit["cache_hit"]
                  and miss["canonical_key_encoding"] == hit["canonical_key_encoding"] == "hex"
                  and miss["canonical_key"] == hit["canonical_key"] and miss["cache_hash"] == hit["cache_hash"]
                  and miss["compiled_resources"]["kernel_binary_owner"]
                  == hit["compiled_resources"]["kernel_binary_owner"], "Cache identity changed across invocations")
        for field, value in (("canonical_key_encoding", "unknown"), ("canonical_key", "0x00"),
                             ("canonical_key", "616263")):
            changed = copy.deepcopy(capture)
            changed["programs"][0][field] = value
            corruptions.append(changed)
    changed = copy.deepcopy(graph)
    changed["events"][0]["ordinal"] = 100
    corruptions.append(changed)
    changed = copy.deepcopy(graph)
    changed["programs"][0]["resources"][0]["owner"] = -1
    corruptions.append(changed)
    changed = copy.deepcopy(graph)
    changed["programs"][0]["typed_slots"][0]["resource"] = -1
    corruptions.append(changed)
    changed = copy.deepcopy(graph)
    changed["events"].append({"ordinal": len(changed["events"]), "kind": "sdk_internal_unknown"})
    corruptions.append(changed)
    changed = copy.deepcopy(graph)
    changed["live_roots"] = [-1]
    corruptions.append(changed)
    changed = copy.deepcopy(graph)
    changed["programs"][0]["canonical_key"] = ""
    corruptions.append(changed)
    changed = copy.deepcopy(graph)
    changed["programs"][0]["resources"][0]["bottom_up"] = not changed["programs"][0]["resources"][0]["bottom_up"]
    corruptions.append(changed)
    changed = copy.deepcopy(graph)
    changed["programs"][0]["compiled_resources"]["kernel_binary_owner"] = -1
    corruptions.append(changed)
    # Keep event indices consistent while moving a real program after terminal
    # retirement: the rejection must come from ownership, not ordinal validation.
    changed = copy.deepcopy(graph)
    item = next(event for event in changed["events"] if event["kind"] == "program")
    changed["events"].remove(item)
    changed["events"].append(item)
    program_number = 0
    for ordinal, event in enumerate(changed["events"]):
        event["ordinal"] = ordinal
        if event["kind"] == "program":
            event["program"] = program_number
            program_number += 1
    # A single-program projection makes the real retired-generation failure
    # independent of the other cached invocations' original ordering.
    changed["programs"] = [changed["programs"][0]]
    changed["events"] = [event for event in changed["events"]
                         if event["kind"] != "program" or event is item]
    for ordinal, event in enumerate(changed["events"]):
        event["ordinal"] = ordinal
    item["program"] = 0
    changed["programs"][0]["ordinal"] = item["ordinal"]
    corruptions.append(changed)
    reasons = []
    for changed in corruptions:
        try:
            collected_storage_events(changed)
        except ValueError as error:
            reasons.append(str(error))
        else:
            raise AssertionError("Incomplete/inconsistent SDK resource composition was accepted")
        checks += 1
    check("retired physical owner" in reasons[-1], "Use after retirement failed for the wrong reason")
    receipt = dict(status="PASS", checks=checks, sources=sources, results=results, implementation=implementation,
                   rejected_contracts=reasons, producer=pin(__file__),
                   scope="ACTUAL_SDK_EFFECTS_TO_EXISTING_PLANNER;NOT_FULL_TRAINING_ADMISSION",
                   physical_devices_opened=0, training_updates=0)
    (args.output / "RESULT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(status="PASS", checks=checks, physical_devices_opened=0, training_updates=0)))


if __name__ == "__main__":
    main()
