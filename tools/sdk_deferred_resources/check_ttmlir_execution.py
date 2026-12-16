"""Run the original TTMLIR handlers and their unrenamed replacements with actual TTNN and L1 tensors."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from tools.sdk_deferred_resources import check_matmul_schedule as control

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "ttmlir_matmul_execution.cpp"


def build(opts, name, recipe):
    receipt = json.loads(recipe.read_bytes())
    rebuilt = name == "rebuilt"
    if (receipt["status"] != "PASS" or not receipt["sdk_origins_verified"]
            or receipt["native_mode"] != rebuilt or receipt["result"]["cases"] != 32):
        raise ValueError("Expected qualified argument boundary checks")
    for dep in [receipt["original_runtime"], receipt["selector_sdk"], *receipt["headers"]]:
        if control.digest(Path(dep["path"])) != dep["sha256"]:
            raise ValueError(f"Changed TTMLIR control dependency {dep['path']}")
    folder = opts.output / name
    folder.mkdir()
    command = receipt["command"]
    command = [arg for arg in command if not arg.startswith("-DTTMLIR_RESTORED_")]
    command[command.index("-MF")+1] = str(folder/"headers.d")
    command[command.index("-o")+1] = str(folder/"control")
    command[next(i for i, a in enumerate(command) if a.endswith("/ttmlir_matmul_bindings.cpp"))] = str(SOURCE)
    record = {"recipe": control.digest(recipe), "source": control.digest(SOURCE)}
    if rebuilt:
        contract = json.loads((HERE/"ttmlir-matmul-source-contract.json").read_bytes())
        change, = (c for c in contract["changes"] if c["path"].endswith("/matmul.cpp"))
        source = recipe.parent / "inputs/source" / change["path"]
        record["handler"] = control.digest(source)
        if record["handler"] != change["patched_sha256"]:
            raise ValueError("TTMLIR source changed")
        # Compile an ordinary reusable runtime object, independent of this
        # control's main(), test headers and original symbol lookup.
        object_file = folder / "ttmlir_matmul.o"
        prefix = [arg for arg in command[:command.index("-MD")]
                  if not arg.startswith("-DTTMLIR_ORIGINAL_") and arg != "-rdynamic"]
        compile_cmd = [*prefix, "-MD", "-MF", str(folder/"component.d"),
                       "-fPIC", "-c", str(source), "-o", str(object_file)]
        with (folder/"component.log").open("w") as log:
            subprocess.run(compile_cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        record.update(component_command=compile_cmd, component_sha256=control.digest(object_file))
        command.insert(1, "-DTTMLIR_REBUILT_COMPONENT")
        command.insert(command.index(str(SOURCE))+1, str(object_file))
    record["command"] = command
    (folder / "build.json").write_text(json.dumps(record, indent=2))
    with (folder/"build.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    sdk = Path(receipt["selector_sdk"]["path"]).parent
    paths = [a.split(",", 2)[2] for a in command if a.startswith("-Wl,-rpath,")]
    if Path(paths[0]) != sdk:
        raise ValueError("Unexpected SDK search order")
    return folder/"control", ":".join(paths), sdk.parent/"tt-metal"


def compare(opts, binaries, lease=None):
    stages = {}
    for name, binary in binaries.items():
        folder = name + ("-hardware" if lease else "-mock")
        rows = control.run(opts, binary, folder, lease)
        if len(rows) != 4 or {(r["linear"], r["marker"]) for r in rows} != {
                (a,b) for a in (False,True) for b in (False,True)}:
            raise ValueError("Missing handler case")
        for r in rows:
            owner = Path(r.pop("handler")).resolve(strict=True)
            expected = binary[0] if name == "rebuilt" else Path(binary[1].split(":")[0]) / "libTTMLIRRuntime.so"
            if owner != expected.resolve(strict=True) or not r["l1_output_reused"]:
                raise ValueError(f"Incorrect operation handler or output ownership {owner}")
            if lease:
                path = opts.output / folder / r["file"]
                if path.stat().st_size != 512*1024*2:
                    raise ValueError("Incorrect output size")
                r["sha256"] = control.digest(path)
                if name == "rebuilt" and path.read_bytes() != (opts.output/"original-hardware"/path.name).read_bytes():
                    raise ValueError(f"BF16 comparison failed for {path}")
        stages[name] = rows
    if stages["original"] != stages["rebuilt"]:
        raise ValueError("TTMLIR outputs or allocations changed")
    return stages["original"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "rebuilt", "output"):
        parser.add_argument("--"+arg, required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--physical", action="store_true")
    opts = parser.parse_args()
    if shutil.disk_usage(opts.output.parent).free < 12 * 1024**3:
        raise RuntimeError("Insufficient disk for controls")
    opts.output.mkdir()
    opts.bundle = Path(json.loads(opts.original.read_bytes())["selector_sdk"]["path"]).parents[3]
    binaries = {name: build(opts, name, getattr(opts, name)) for name in ("original", "rebuilt")}
    result = {"mock":compare(opts, binaries), "training_updates":0}
    if opts.physical:
        from native_engine import launch
        profile = control.control_profile()
        with launch.card_lease(profile, retire_persistent=False) as (lane, fds, paths):
            result.update(device=lane["stable_id"], bdf=lane["bdf"], lease_paths=paths)
            result["hardware"] = compare(opts, binaries, (profile, lane, fds))
    result["status"] = "PASS"
    (opts.output/"RESULT.json").write_text(json.dumps(result, indent=2)+"\n")
    print("PASS", len(result.get("hardware", [])), "physical comparisons")


if __name__ == "__main__":
    main()
