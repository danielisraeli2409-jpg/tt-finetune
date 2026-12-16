"""Prove a recorded interleaved control is stable under its own planned L1 occupancy."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from native_engine import deferred_resource_planning as planning
from native_engine.structural import pin


def read(directory, file, evidence):
    path = directory / file
    evidence.append(pin(path))
    return json.loads(path.read_bytes())


def capture(folder, evidence):
    receipt = read(folder, "RESULT.json", evidence)
    if (not receipt["native_origins_valid"] or receipt["overlay_used"] or receipt["overlay_loaded"]
            or receipt["compile_returncode"] or receipt["run_returncode"]
            or receipt["control_result"]["status"] != "PASS"
            or receipt["control_result"]["physical_devices_opened"] != 0):
        raise ValueError("Failed or incompatible SDK-mock control")
    return (receipt, read(folder, "MIXED_GRAPH.json", evidence),
            planning.StorageDomain(**read(folder, "RESOURCE_DOMAIN.json", evidence)),
            read(folder, "L1_DOMAIN.json", evidence), read(folder, "L1_BINDINGS.json", evidence))


def normalized(graph, allocator):
    # Only the process-local allocator pointers are free to move. Keep the
    # distinct identities of the mesh root allocator and device mirrors.
    result = copy.deepcopy(graph)
    labels = {allocator: 0}
    for event in result["buffer_events"]:
        if "allocator_identity" in event:
            event["allocator_identity"] = labels.setdefault(event["allocator_identity"], len(labels))
    return result


def verify_bound_samples(graph, domain, plan, bindings):
    roots = {e["id"]: e for e in graph["buffer_events"] if e["event"] == "describe" and e["owner"] is None}
    hits = [i for i,p in enumerate(graph["programs"]) if p["cache_hit"]]
    if not hits or hits != [entry["program"] for entry in bindings]:
        raise ValueError("Missing actual materialized cache hits")
    for sample in bindings:
        prog = graph["programs"][sample["program"]]
        required = {x["owner"] for x in prog["resources"] if x["pool"] == 1}
        ranges = []
        for owner in sample["owners"]:
            if owner["id"] not in required:
                raise ValueError("Extra or duplicated physical L1 owner")
            required.remove(owner["id"])
            root = roots[owner["id"]]
            start = owner["address"]
            end = start + root["bytes_per_bank"]
            if (start % root["alignment"] or start < plan["static_l1_end_per_bank"]
                    or end > domain["base_per_bank"] + domain["capacity_per_bank"]
                    or any(u < end and start < v for u,v in ranges)):
                raise ValueError("Actual allocator and compiled L1 ranges conflict")
            ranges.append((start,end))
        if (required or not ranges or sum(v-u for u,v in ranges) != sample["observed_per_bank"]
                or min(ranges)[0] - domain["base_per_bank"] != sample["available_bound"]):
            raise ValueError("L1 allocator or selector did not see the materialized owners")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = [pin(__file__), pin(planning.__file__)]
    receipt, graph, dram, l1, bindings = capture(args.capture, evidence)
    packer = Path(planning.__file__).parent / "resources/original-optimization/originals/pack_interval_offsets10064"
    args.output.mkdir()

    def place(trace, domain, subdir):
        return planning.plan_interleaved_storage(trace, dram=dram, l1_receipt=domain,
                    directory=args.output / subdir, packer=packer)

    plan = place(graph, l1, "plan")
    if (plan["status"] != "INTERLEAVED_STORAGE_VERIFIED_PENDING_SELECTION" or plan["complete_training_program"]
            or any(plan[pool]["live_at_boundary"] for pool in ("dram","l1"))):
        raise ValueError("Incomplete or inconclusive physical storage control")
    verify_bound_samples(graph, l1, plan, bindings)
    (args.output / "PLAN.json").write_text(json.dumps(plan, indent=2)+"\n")
    rejected = []
    for issue in ("occupied", "fragmented", "regions", "foreign", "alias", "alignment"):
        broken = copy.deepcopy(graph)
        domain = l1.copy()
        if issue == "occupied":
            domain["allocated_per_bank"] = 64
        elif issue == "fragmented":
            domain["largest_free_per_bank"] -= 64
        elif issue == "regions":
            broken["programs"][0]["compiled_resources"]["static_l1_regions"].pop()
        elif issue == "foreign":
            broken["buffer_events"][0]["allocator_identity"] += 1
        elif issue == "alias":
            broken["buffer_events"][1]["pool"] = 0
        else:
            broken["buffer_events"][0]["bytes_per_bank"] += 1
        try:
            place(broken, domain, "invalid-"+issue)
        except ValueError as error:
            rejected.append([issue, str(error)])
        else:
            raise AssertionError(f"Accepted invalid {issue} control")
    result = dict(status="PLACEMENT_ONLY", scope="SDK_MOCK_INTERLEAVED_MATMUL", training_updates=0,
                  complete_training_program=False, evidence=evidence, rejected=rejected)
    if args.feedback:
        repeat, new, new_dram, new_l1, actual = capture(args.feedback, evidence)
        if (any(receipt[key] != repeat[key] for key in ("native_manifest_sha256", "sdk_source_commit",
                                                       "patch_sha256", "source_sha256"))
                or dict(vars(new_dram), allocator_identity=dram.allocator_identity) != vars(dram)
                or dict(new_l1, allocator_identity=l1["allocator_identity"]) != l1
                or normalized(graph, dram.allocator_identity) != normalized(new, new_dram.allocator_identity)):
            raise ValueError("SDK, compiled selection, cache identity, descriptor or lifetime changed")
        planning.collected_storage_events(new)
        verify_bound_samples(new, new_l1, plan, actual)
        measured = read(args.feedback, "FEEDBACK.json", evidence)
        if measured != [{"program":s["program"],"observed_l1":s["available_l1"]}
                         for s in plan["l1_selection_inputs"]]:
            raise ValueError("Observed selection inputs differ from the actual planned L1 lifetimes")
        result.update(status="PASS", measured=measured, graph_equal_except_allocator_pointers=True)
    (args.output / "RESULT.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result["status"], "L1 peak", plan["l1"]["peak_per_bank"], "negative controls", len(rejected))


if __name__ == "__main__":
    main()
