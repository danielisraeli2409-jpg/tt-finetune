"""Relink an authenticated recording role after an SDK-only library change."""
import argparse
import json
from pathlib import Path
import shutil

from build_pjrt_control import verified_binding
from check_ttmlir_submission import HERE, clean_env, digest, read, run


def relink(module, sdk_manifest, profile, role, output):
    proof, command, relocate, dependencies, _, tail = verified_binding(module, sdk_manifest)
    pin = read(profile)["deferred_recording_builds"][role]
    receipt = Path(pin["path"])
    if digest(receipt) != pin["sha256"]:
        raise ValueError("Original controller receipt changed")
    original = read(receipt)
    lib = str(receipt.parent / "controller.so")
    if (original["dependencies"] != proof["dependencies"] or original["libraries"] != proof["libraries"]
            or original["collect_only"] is not (role != "physical")
            or original["demand_only"] is not (role == "demand")
            or original["controller_files"][lib] != pin["controller_sha256"]):
        raise ValueError("Incompatible controller role or SDK")
    src = HERE.parents[1] / "staged-public-source/tt_finetune/_resources/native_runtime"
    units = read(src / "manifest.json")["source_units"]
    files = {}
    objects = {}
    for name, expected in original["controller_files"].items():
        if digest(name) != expected or digest(relocate(name)) != expected:
            raise ValueError(f"Cannot rebind changed build input {name}")
        if name == lib:
            continue
        path = Path(relocate(name))
        if path.suffix == ".o":
            if path.stem in objects:
                raise ValueError("Ambiguous controller object")
            objects[path.stem] = path
            if path.parent == receipt.parent:
                continue
        files[str(path)] = expected
    if set(objects) != {Path(unit).stem for unit in units}:
        raise ValueError("Controller units differ from build")
    output.mkdir()
    for stem, obj in objects.items():
        if obj.parent == receipt.parent:
            target = output / obj.name
            shutil.copyfile(obj, target)
            if digest(target) != original["controller_files"][str(obj)]:
                raise ValueError("Controller object changed while copying")
            objects[stem] = target
            files[str(target)] = digest(target)
    so = output / "controller.so"
    args = [command[0], "-shared", "-Wl,-z,defs",
            *(str(objects[Path(unit).stem]) for unit in units), *map(relocate, tail), "-o", str(so)]
    run(args, output / "link.log", output, clean_env())
    files[str(so)] = digest(so)
    rebuilt = dict(original, dependencies=dependencies, libraries=list(map(relocate, proof["libraries"])),
                   controller_files=files, relinked_from=pin, sdk_manifest=dict(path=str(sdk_manifest),
                                                                            sha256=digest(sdk_manifest)))
    for path, checksum in (dependencies | files).items():
        if digest(path) != checksum:
            raise ValueError(f"Changed build input during relink {path}")
    (output / "VERIFIED_BUILD.json").write_text(json.dumps(rebuilt, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("module", "sdk_manifest", "profile"):
        cli.add_argument(name, type=lambda p: Path(p).resolve(strict=True))
    cli.add_argument("role", choices=("demand", "mock", "physical"))
    cli.add_argument("output", type=lambda p: Path(p).resolve())
    relink(**vars(cli.parse_args()))
