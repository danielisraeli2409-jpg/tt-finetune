"""Build a sealed PJRT resource control from the verified TTMLIR operation bindings."""
import argparse
import json
from pathlib import Path
import shlex

from check_ttmlir_submission import HERE, clean_env, digest, read, run


def verified_binding(module, sdk_manifest):
    proof = read(module / "VERIFIED_BUILD.json")
    command = read(module / "build.json")["argv"]
    metal = read(sdk_manifest)["libtt_metal.so"]
    candidate = Path(metal["candidate"]).resolve(strict=True)
    if (candidate.name != "libtt_metal.so" or digest(candidate) != metal["candidate_sha256"]
            or candidate.parent.name != "lib64"):
        raise ValueError("Unverified candidate Metal library")
    old = Path(proof["libraries"][0])
    if old.name != "lib64" or str(old / candidate.name) not in proof["dependencies"]:
        raise ValueError("No verified native dependency chain")

    def relocate(s):
        return s.replace(str(old.parent) + "/", str(candidate.parent.parent) + "/")

    # Reuse the numerical bindings only with identical headers, compiler,
    # TTNN, TTMLIR runtime, generated interfaces, and operation objects.
    dependencies = {}
    for name, expected in proof["dependencies"].items():
        if digest(name) != expected:
            raise ValueError(f"Original module dependency changed: {name}")
        path = relocate(name)
        target = metal["candidate_sha256"] if path == str(candidate) else expected
        if digest(path) != target:
            raise ValueError(f"Cannot reuse numerical binding with changed {path}")
        dependencies[path] = target
    operations = [str(module / v) for v in ("generic.o", "matmul.o")]
    tail = command[command.index(operations[0]):command.index("-o")]
    if tail[:2] != operations or any(o not in dependencies for o in operations):
        raise ValueError("Missing typed TTMLIR operation bindings")
    return proof, command, relocate, dependencies, operations, tail


def build(module, sdk_manifest, output, physical, planned=False):
    if physical and planned:
        raise ValueError("Select exactly one physical ABI")
    proof, command, relocate, dependencies, operations, tail = verified_binding(module, sdk_manifest)
    output.mkdir()
    flags = command[:command.index("-rdynamic")]
    src = HERE.parents[1] / "staged-public-source/tt_finetune/_resources/native_runtime/source"
    so = output / "worker.so"
    dep = output / "worker.d"
    flags += ["-I", str(HERE), "-I", str(src), "-fPIC", "-O1", "-shared", "-Wl,-z,defs"]
    if physical:
        flags.append("-DTTF_PJRT_COMPONENT_DEVICE_CHECK=1")
    if planned:
        flags.append("-DTTF_PJRT_PLANNED_EXECUTION=1")
    args = [*map(relocate, flags), "-MD", "-MF", str(dep), str(HERE / "pjrt_worker_control.cpp"),
            *map(relocate, tail), "-o", str(so)]
    run(args, output / "worker.log", output, clean_env())
    headers = shlex.split(dep.read_text().replace("\\\n", " ").split(":", 1)[1])
    for path in [*headers, so, sdk_manifest, module / "VERIFIED_BUILD.json", module / "build.json"]:
        dependencies[str(path)] = digest(path)
    receipt = dict(role="planned_execution" if planned else "physical_component" if physical else "isolated_assembly",
                   authorization_to_train=False, dependencies=dependencies,
                   libraries=list(map(relocate, proof["libraries"])), worker=str(so),
                   bindings={name: dependencies[name] for name in operations})
    (output / "VERIFIED_BUILD.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("module", type=lambda p: Path(p).resolve(strict=True))
    cli.add_argument("sdk_manifest", type=lambda p: Path(p).resolve(strict=True))
    cli.add_argument("output", type=lambda p: Path(p).resolve())
    cli.add_argument("--physical", action="store_true")
    cli.add_argument("--planned", action="store_true")
    build(**vars(cli.parse_args()))
