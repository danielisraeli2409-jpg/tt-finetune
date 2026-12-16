"""Verify deferred TTMLIR submit on the actual images of a compiled program.

Device arguments are described using the TTMLIR runtime's own typed layouts.
Only a native controller may establish cross-module or training acceptance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import time

HERE = Path(__file__).resolve().parent
TOOL = HERE / "collect_ttmlir_program.cpp"


def digest(file):
    with open(file, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(file):
    return json.loads(Path(file).read_bytes())


def run(args, output, cwd, env):
    def no_core():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with output.open("w") as log:
        start = time.monotonic()
        process = subprocess.run(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 preexec_fn=no_core, timeout=300)
    record = dict(argv=args, returncode=process.returncode, seconds=time.monotonic()-start)
    output.with_suffix(".json").write_text(json.dumps(record, indent=2)+"\n")
    if process.returncode:
        raise RuntimeError(f"Operation failed with code {process.returncode}, see {output}")


def clean_env():
    blocked = {"LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "LD_DEBUG", "CPATH", "C_INCLUDE_PATH",
               "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "TT_METAL_HOME", "TT_VISIBLE_DEVICES",
               "TT_FINETUNE_PHYSICAL_CARD_INDEX"}
    return {k: v for k, v in os.environ.items() if k not in blocked}


def build(receipt, generic, dest):
    dest.mkdir()
    r = read(receipt)
    if (r["status"] != "PASS" or not r["sdk_origins_verified"] or not r["native_mode"]
            or r["result"]["cases"] != 32):
        raise ValueError("Need verified non-overlay TTMLIR bindings")
    for dep in [r["original_runtime"], r["selector_sdk"], *r["headers"]]:
        if digest(dep["path"]) != dep["sha256"]:
            raise ValueError(f"TTMLIR dependency changed {dep['path']}")
    if digest(generic) != read(HERE / "ttmlir-source-contract.json")["patched_sha256"]:
        raise ValueError("Generic runtime has unverified address bindings")
    change, = (c for c in read(HERE/"ttmlir-matmul-source-contract.json")["changes"]
               if c["path"].endswith("/matmul.cpp"))
    matmul = receipt.parent / "inputs/source" / change["path"]
    if digest(matmul) != change["patched_sha256"]:
        raise ValueError("Unverified matmul scheduling implementation")
    command = [arg for arg in r["command"] if not arg.startswith("-DTTMLIR_")]
    prefix = [arg for arg in command[:command.index("-MD")] if arg != "-rdynamic"]
    objects = []
    for stem, file in (("generic",generic), ("matmul",matmul)):
        obj = str(dest / (stem+".o"))
        args = [*prefix,"-fPIC","-MD","-MF",str(dest/(stem+".d")),"-c",str(file),"-o",obj]
        run(args, dest/(stem+".log"), dest, clean_env())
        objects.append(obj)
    command[command.index("-MF")+1] = str(dest / "program.d")
    command[command.index("-o")+1] = str(dest / "program")
    start = next(i for i, v in enumerate(command) if v.endswith("/ttmlir_matmul_bindings.cpp"))
    command[start:start+1] = [str(TOOL), *objects]
    run(command, dest/"build.log", dest, clean_env())
    libraries = [v.split(",",2)[2] for v in command if v.startswith("-Wl,-rpath,")]
    sdk = Path(r["selector_sdk"]["path"]).parent
    if Path(libraries[0]) != sdk:
        raise ValueError("Unexpected loader precedence")
    deps = {str(p) for p in [receipt, dest/"program", r["original_runtime"]["path"], *objects]}
    for file in dest.glob("*.d"):
        deps.update(file.read_text().replace("\\\n"," ").split(":",1)[1].split())
    for lib in ("_ttnncpp.so","libtt_metal.so","libtt_stl.so","libtt-umd.so.0"):
        deps.add(str(sdk/lib))
    record = dict(libraries=libraries, dependencies={p:digest(p) for p in sorted(deps)})
    (dest/"VERIFIED_BUILD.json").write_text(json.dumps(record,indent=2)+"\n")


def probe(binary, program_file, module, program, dest):
    r = read(binary/"VERIFIED_BUILD.json")
    for file, expected in r["dependencies"].items():
        if digest(file) != expected:
            raise ValueError(f"Changed submission dependency {file}")
    doc = read(program_file)
    image, = (m["image"] for m in doc["modules"] if m["image"]["binary_id"] == module)
    if not any(o["kind"] == "submit" and (o["binary_id"],o["program"]) == (module,program)
               for block in doc["blocks"].values() for o in block):
        raise ValueError("Unreachable module")
    if digest(image["path"]) != image["sha256"]:
        raise ValueError("Compiled image changed")
    dest.mkdir()
    sdk = Path(r["libraries"][0])
    metal = str(sdk.parent/"tt-metal")
    env = clean_env()
    env.update(LD_LIBRARY_PATH=":".join(r["libraries"]), TT_METAL_RUNTIME_ROOT=metal, TT_METAL_KERNEL_PATH=metal,
               TT_METAL_CACHE=str(binary/"metal-cache"), XDG_CACHE_HOME=str(binary/"xdg"),
               LD_DEBUG="libs", LD_DEBUG_OUTPUT=str(dest/"loader"))
    (dest/"INPUT.json").write_text(json.dumps(dict(image=image, program=program, request=digest(program_file),
        verified_build=digest(binary/"VERIFIED_BUILD.json")), indent=2)+"\n")
    run([str(binary/"program"),image["path"],str(program)],dest/"process.log",dest,env)
    origins = [Path(path.strip()) for file in dest.glob("loader.*")
               for path in re.findall("calling init: (.+)",file.read_text(errors="replace"))]
    for name in ("_ttnncpp.so","libtt_metal.so","libtt_stl.so","libtt-umd.so.0","libTTMLIRRuntime.so"):
        loaded = {p for p in origins if p.name == name}
        if len(loaded) != 1 or str(next(iter(loaded))) not in r["dependencies"]:
            raise ValueError(f"Unverified SDK provider {name} {loaded}")
    result = read(dest/"RESULT.json")
    if (result["status"] != "PASS" or not result["device_closed"] or
            result["physical_devices_opened"] or result["training_updates"]):
        raise ValueError("Unverified TTMLIR submission")
    (dest/"VERIFIED_MODULE.json").write_text(json.dumps(dict(
        collector=digest(dest/"RESOURCE_GRAPH.json"), result=result, origins_verified=True,
        complete_training_program=False),indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    mk = sub.add_parser("build")
    test = sub.add_parser("probe")
    for mode, keys in [(mk,("receipt","generic","dest")), (test,("binary","program-file","dest"))]:
        for key in keys:
            mode.add_argument("--"+key, type=lambda x: Path(x).resolve(),required=True)
    test.add_argument("--module",type=int,required=True)
    test.add_argument("--program",type=int,default=0)
    args = vars(parser.parse_args())
    (build if args.pop("action") == "build" else probe)(**args)


if __name__ == "__main__":
    main()
