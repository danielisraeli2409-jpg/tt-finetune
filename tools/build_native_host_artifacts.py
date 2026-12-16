"""Build reusable HOST artifacts for the TT-Finetune engine wheel."""

import argparse
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
from types import SimpleNamespace

from native_engine.bindings import prepare_compiler_runtime
from tt_finetune.runtime.native_compiler_tools import compiler_resources
from tt_finetune.runtime.native_creator_tools import prepare_retention_tools
from tt_finetune.runtime.native_input_tape import digest
from tt_finetune.runtime.native_prebuilt import FILES, SCHEMA, package_manifest
from tt_finetune_runtime import qualified_runtime


def elf_contract(path):
    dynamic = subprocess.check_output(["readelf", "-WhdV", path], text=True)
    if not re.search(r"(?m)^\s*Class:\s+ELF64\s*$", dynamic):
        raise ValueError(f"Expected x86-64 ELF: {path}")
    if not re.search(r"(?m)^\s*Machine:\s+Advanced Micro Devices X86-64\s*$", dynamic):
        raise ValueError(f"Expected x86-64 ELF: {path}")
    search_paths = re.findall(r"\((?:RPATH|RUNPATH)\).*\[(.*?)\]", dynamic)
    expected = ["$ORIGIN"] if path.suffix == ".so" else []
    names = re.findall(r"\(NEEDED\).*\[(.*?)\]", dynamic)
    if search_paths != expected or any(Path(name).name != name for name in names):
        raise ValueError(f"Nonportable loader dependency: {path}")
    glibc = {tuple(map(int, value.split("."))) for value in
             re.findall(r"\bGLIBC_(\d+(?:\.\d+)+)\b", dynamic)}
    return max(glibc)


def build(output, cache):
    args = SimpleNamespace(compile_cache_dir=str(cache))
    tools, source, spec, runtime, receipt, _ = prepare_compiler_runtime(
        args, capture=False, portable=True)
    runtime_build = json.loads(Path(receipt["path"]).read_text())
    if runtime_build["runtime"] != runtime:
        raise ValueError("Built Native runtime differs from its receipt")
    retention = prepare_retention_tools(args, portable=True)
    inputs = {"unified_native.so": runtime, "metadata.so": tools["helpers"]["metadata"],
              "source-creator-ports": tools["helpers"]["source_creators"],
              **{name: artifact for name, (artifact, _) in retention.items()}}
    if set(inputs) != set(FILES):
        raise ValueError("Incomplete Native HOST artifact roster")
    output.mkdir(parents=True)
    files = {}
    glibc = []
    for name, artifact in inputs.items():
        path = output / name
        shutil.copy2(artifact["path"], path)
        actual = digest(path)
        if actual != artifact["sha256"]:
            raise ValueError(f"Native HOST artifact changed while staging: {name}")
        glibc.append(elf_contract(path))
        files[name] = dict(sha256=actual, bytes=path.stat().st_size)
    creators = {}
    creator_receipts = {"source-creator-ports": tools["source_creators_build_receipt"],
                        **{name: build_receipt for name, (_, build_receipt) in retention.items()}}
    for name, item in creator_receipts.items():
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError(f"Native HOST build receipt changed: {name}")
        build = json.loads(path.read_text())
        if build["helper"] != inputs[name]:
            raise ValueError(f"Native HOST build receipt has a different artifact: {name}")
        identity = build["identity"]
        if identity.pop("compiler") != spec["compiler"]:
            raise ValueError(f"Native HOST build used a different compiler: {name}")
        creators[name] = identity
    resources = compiler_resources()
    provenance = resources / "PROVENANCE.json"
    metadata_sources = dict(provenance_sha256=digest(provenance),
        source_sha256=digest(resources / "program_metadata.cpp"))
    if (tools["identity"]["compiler"] != spec["compiler"]
            or tools["identity"]["source"] != metadata_sources["provenance_sha256"]):
        raise ValueError("Native metadata helper differs from its compiler inputs")
    document = dict(schema=SCHEMA, source=runtime_build["source"], architecture=platform.machine(),
        minimum_glibc=".".join(map(str, max(glibc))), sdk_bundle_id=qualified_runtime()["bundle_id"],
        runtime_build=dict(spec, packaged_host_build=True), runtime_recipe=runtime_build["build_recipe"],
        metadata_sources=metadata_sources, creator_sources=creators, files=files)
    with (output / "manifest.json").open("x") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    package_manifest(source, source.verify(), directory=output)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    arguments = parser.parse_args()
    build(arguments.output.resolve(), arguments.cache.resolve())
