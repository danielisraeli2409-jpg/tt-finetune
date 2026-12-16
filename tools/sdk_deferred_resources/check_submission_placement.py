"""Project real compiled TTMLIR submissions into the engine's interleaved interval planner."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from native_engine.deferred_resource_planning import (
    StorageDomain, collected_storage_events, plan_interleaved_storage,
)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(paths, target, packer):
    target.mkdir()
    results = []
    invalid_checked = False
    contracts = set()
    for path in paths:
        receipt = read(path/"VERIFIED_MODULE.json")
        identity = read(path/"INPUT.json")
        image = identity["image"]
        contracts.add((identity["verified_build"], identity["request"]))
        source = path/"RESOURCE_GRAPH.json"
        if (len(contracts)!=1 or receipt["collector"]!=digest(source)
                or receipt["result"]["status"]!="PASS" or not receipt["origins_verified"]
                or receipt["result"]["physical_devices_opened"] or not receipt["result"]["device_closed"]
                or digest(Path(image["path"]))!=image["sha256"]):
            raise ValueError("Unverified executable or mixed resource collection")
        graph = read(source)
        owner = StorageDomain(**read(path/"RESOURCE_DOMAIN.json"))
        l1 = read(path/"L1_DOMAIN.json")
        name = str(image["binary_id"])+"-"+str(identity["program"])
        plan = plan_interleaved_storage(graph,dram=owner,l1_receipt=l1,directory=target/name,packer=packer)
        if (plan["status"]!="INTERLEAVED_STORAGE_VERIFIED_PENDING_SELECTION" or
                plan["dram"]["live_at_boundary"] or plan["l1"]["live_at_boundary"] or graph["live_roots"]):
            raise RuntimeError(f"Storage verification incomplete for {path}")
        if not invalid_checked and any(s["kind"]==0 for p in graph["programs"] for s in p["typed_slots"]):
            invalid_checked = True
            invalid=copy.deepcopy(graph)
            slot=next(s for p in invalid["programs"] for s in p["typed_slots"] if s["kind"]==0)
            for offset in (-1,1,2**32):
                slot["offset"]=offset
                try:
                    collected_storage_events(invalid)
                except ValueError as exc:
                    if "displacement" not in str(exc):
                        raise
                else:
                    raise ValueError("Invalid typed offset accepted")
        proof=target/name/"STORAGE.json"
        proof.write_text(json.dumps(plan,indent=2)+"\n")
        results.append(dict(submission=name, programs=len(graph["programs"]),events=len(graph["events"]),
                            source=str(path),resource_sha256=digest(source),proof_sha256=digest(proof),
                            roots=plan["dram"]["root_count"]+plan["l1"]["root_count"],
                            dram_peak_per_bank=plan["dram"]["peak_per_bank"],
                            dynamic_l1_peak_per_bank=plan["l1"]["peak_per_bank"],
                            static_l1_end_per_bank=plan["static_l1_end_per_bank"]))
    if not invalid_checked:
        raise ValueError("No typed per-core slot exercised")
    report=dict(scope="INDIVIDUAL_TTMLIR_SUBMISSIONS",complete_training_program=False,physical_admission=False,
                submissions=results, common_identity=list(contracts), rejected_invalid_offsets=3)
    (target/"RESULT.json").write_text(json.dumps(report,indent=2)+"\n")
    print(len(results), "submissions,", sum(row["programs"] for row in results), "programs")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",nargs="+",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--packer",type=Path)
    opts=parser.parse_args()
    check(opts.inputs,opts.output,opts.packer)
