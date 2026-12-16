"""Verify typed displaced addresses on the original and candidate SDKs under the existing lease."""
import argparse
import json
from pathlib import Path
import resource
import shutil

import check_matmul_schedule as control


def compare(opts, binaries, lease=None):
    results = {}
    suffix = "-hardware" if lease else "-mock"
    for name, binary in binaries.items():
        rows = control.run(opts, binary, name+suffix, lease, closed="SLICE_CONTROL_CLOSED")
        if [(r["l1"], r["start"], r["physical"]) for r in rows] != [
                (local, start, bool(lease)) for local in (False, True) for start in (1, 33, 65)]:
            raise ValueError("Missing slice cases")
        if name == "rebuilt" and any(r["offset"] != (r["start"]-1)*2 for r in rows):
            raise ValueError("Expected aligned displacements")
        results[name] = rows
    if lease:
        files = {}
        for local in (0,1):
            for start in (1,33,65):
                for generation in (0,1):
                    key = f"output-{local}-{start}-{generation}.bf16"
                    outputs = [opts.output / (name+suffix) / key for name in binaries]
                    if any(p.stat().st_size != 8192 for p in outputs) or outputs[0].read_bytes()!=outputs[1].read_bytes():
                        raise ValueError("Slice content mismatch for " + key)
                    files[key] = control.digest(outputs[0])
        results["matching_bf16_outputs"] = files
        grids = {}
        for index, tiles in enumerate((96, 4, 110, 4, 96)):
            key = f"grid-{index}.bf16"
            outputs = [opts.output / (name+suffix) / key for name in binaries]
            if any(p.stat().st_size != tiles*2048 for p in outputs) or outputs[0].read_bytes()!=outputs[1].read_bytes():
                raise ValueError("Worker transition changed output for " + key)
            grids[key] = control.digest(outputs[0])
        results["matching_grid_outputs"] = grids
    return results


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
    source = Path(__file__).resolve().with_name("pending_slice.cpp")
    binaries = {name:control.prepare(opts, name, source=source, defines=defs)
                for name,defs in (("original",()),("rebuilt",("-DCONSTRUCT_FIRST",)))}
    result = dict(mock=compare(opts,binaries), training_updates=0)
    if opts.physical:
        from native_engine import launch
        profile = control.control_profile()
        with launch.card_lease(profile, retire_persistent=False) as (lane, fds, paths):
            result.update(device=lane["stable_id"], bdf=lane["bdf"], lease_paths=paths)
            result["hardware"] = compare(opts, binaries, (profile,lane,fds))
    result["status"]="PASS"
    (opts.output / "RESULT.json").write_text(json.dumps(result, indent=2)+"\n")
    print("PASS", "physical" if opts.physical else "SDK mock", flush=True)


if __name__=="__main__":
    main()
