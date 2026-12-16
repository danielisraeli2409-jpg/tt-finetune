"""Build the canonical Resident controller against the source-verified SDK, outside release roots."""
import argparse
import json
from pathlib import Path
import subprocess
import shlex

from check_ttmlir_submission import HERE, clean_env, digest, read, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=lambda p: Path(p).resolve(strict=True))
    parser.add_argument("output", type=lambda p: Path(p).resolve())
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--demand", action="store_true", help="unbound workspace walk in SDK mock only")
    parser.add_argument("--reuse",type=lambda p: Path(p).resolve(strict=True))
    args = parser.parse_args()
    if args.demand and not args.collect:
        parser.error("A demand build can never be a physical runtime")
    root = HERE.parents[1] / "staged-public-source/tt_finetune/_resources/native_runtime"
    src = root / "source"
    manifest = read(root / "manifest.json")
    proof = read(args.module / "VERIFIED_BUILD.json")
    command = read(args.module / "build.json")["argv"]
    if any(digest(Path(k)) != v for k,v in proof["dependencies"].items()):
        raise ValueError("Changed TTMLIR module dependencies")
    units = manifest["source_units"]
    if [Path(v).name for v in manifest["command"] if v.endswith(".cpp")] != units:
        raise ValueError("Controller units differ from public build")
    dest = args.output
    dest.mkdir(exist_ok=True)
    if (dest / "VERIFIED_BUILD.json").exists():
        raise FileExistsError(dest)
    prefix = command[:command.index("-rdynamic")]
    common = [*prefix, "-I",str(HERE),"-I",str(src),"-fPIC"]
    objects = []
    proof["controller_files"] = {}
    for unit in units:
        symbolic = args.demand and unit in ("native_paged_commands_entry13407.cpp","closed_state_workspace_placement12261.cpp")
        reusable = args.reuse and unit!="native_paged_commands_entry13407.cpp" and not symbolic
        obj = (args.reuse if reusable else dest) / (Path(unit).stem+".o")
        record = obj.with_suffix(".receipt")
        dep = obj.with_suffix(".d")
        cmd = [*common,"-O2","-MD","-MF",str(dep),"-c",str(src / unit),"-o",str(obj)]
        if args.collect and unit=="native_paged_commands_entry13407.cpp":
            cmd.insert(1,"-DTT_FINETUNE_SDK_PREFLIGHT")
        elif unit=="native_paged_commands_entry13407.cpp":
            cmd.insert(1,"-DTT_FINETUNE_BIND_RECORDING")
        if symbolic:
            cmd.insert(1,"-DTT_FINETUNE_SYMBOLIC_WORKSPACE")
        old = read(record) if record.exists() else None
        if (not old or old["argv"] != cmd
                or any(not Path(k).is_file() or digest(Path(k)) != v for k,v in old["files"].items())):
            if reusable:
                raise ValueError("Changed shared controller dependencies")
            run(cmd, obj.with_suffix(".log"), dest, clean_env())
            dependencies = shlex.split(dep.read_text().replace("\\\n", " ").split(":",1)[1])
            old = dict(argv=cmd,files={str(v):digest(Path(v)) for v in [*dependencies,obj]})
            record.write_text(json.dumps(old,indent=2))
        proof["controller_files"].update(old["files"])
        objects.append(str(obj))
    tail = command[command.index(str(args.module/"generic.o")):command.index("-o")]
    binding = [str(args.module / x) for x in ("generic.o","matmul.o")]
    if tail[:2] != binding or not all(k in proof["dependencies"] for k in binding):
        raise ValueError("Unverified TTMLIR operation objects")
    so = dest / "controller.so"
    run([command[0],"-shared","-Wl,-z,defs",*objects,*tail,"-o",str(so)],dest/"link.log",dest,clean_env())
    proof["controller_files"][str(so)] = digest(so)
    proof["collect_only"] = args.collect
    proof["demand_only"] = args.demand
    (dest/"VERIFIED_BUILD.json").write_text(json.dumps(proof,indent=2))


if __name__ == "__main__":
    main()
