"""Plan pending resources using the production interval packer, then verify actual SDK allocations."""
import argparse
import json
from pathlib import Path
import resource
import shutil
import threading
import traceback

import check_matmul_schedule as control
from native_engine import deferred_resource_planning as planning


def run_and_plan(opts, binary, lease=None):
    name = "rebuilt-hardware" if lease else "rebuilt-mock"
    folder = opts.output / name
    stop = threading.Event()
    errors = []
    bound = {}

    def place():
        try:
            while not (folder / "COLLECT.json").exists():
                if stop.wait(0.01):
                    return
            doc = json.loads((folder / "COLLECT.json").read_text())
            plan = planning.plan_interleaved_storage(
                doc["graph"], dram=planning.StorageDomain(**doc["dram"]), l1_receipt=doc["l1"],
                directory=folder / "placement", packer=Path(planning.__file__).parent /
                "resources/original-optimization/originals/pack_interval_offsets10064")
            (folder / "PLAN.json").write_text(json.dumps(plan, indent=2)+"\n")
            bound.update(planning.fenced_binding_contract(doc["graph"], plan))
            tmp = folder / "BIND.tmp"
            tmp.write_text(json.dumps(bound, indent=2)+"\n")
            tmp.rename(folder / "BIND.json")
        except Exception as error:
            errors.append(error)
            (folder / "DECLINE").write_text(traceback.format_exc())

    worker = threading.Thread(target=place)
    worker.start()
    try:
        rows = control.run(opts, binary, name, lease, closed="PLACEMENT_CONTROL_CLOSED")
    finally:
        stop.set()
        worker.join()
        if errors:
            raise errors[0]
    actual, = rows
    if (actual["physical"] != bool(lease) or actual["words_compared"] != (310*1024 if lease else 0)
            or actual["epochs"] != 5 or actual["allocated"] != actual["retired"]
            or actual["allocated"] != 21 or len(actual["commands"]) != 5 or actual["unexpected"] or actual["training_updates"]):
        raise RuntimeError("Incomplete allocator validation")
    return dict(actual=actual, predicted=bound["per_bank"], cached_owners=len(bound["cached_generations"]),
                predicted_commands=json.loads((opts.output / "rebuilt-mock" / "COMMANDS.json").read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("build", "bundle", "manifest", "output"):
        parser.add_argument("--"+arg, type=lambda v:Path(v).resolve(), required=True)
    parser.add_argument("--physical", action="store_true")
    opts = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    if shutil.disk_usage(opts.output.parent).free < 12*1024**3:
        raise RuntimeError("Disk reserve")
    opts.output.mkdir()
    source = Path(__file__).resolve().with_name("pending_placement.cpp")
    binary = control.prepare(opts, "rebuilt", source=source)
    result = dict(mock=run_and_plan(opts, binary), training_updates=0)
    if opts.physical:
        from native_engine import launch
        profile = control.control_profile()
        with launch.card_lease(profile, retire_persistent=False) as (lane, fds, paths):
            result.update(device=lane["stable_id"], bdf=lane["bdf"], lease_paths=paths)
            result["hardware"] = run_and_plan(opts, binary, (profile,lane,fds))
    result["status"] = "PASS"
    (opts.output / "RESULT.json").write_text(json.dumps(result, indent=2)+"\n")
    print("PASS", "physical" if opts.physical else "SDK mock", flush=True)


if __name__ == "__main__":
    main()
