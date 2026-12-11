#!/usr/bin/env python3
"""Isolated reconstruction of the last two historical HOST ELF inputs.

Uses local historical headers only for diagnosis. They are not an independent
build input bundle yet. Never loads the resulting ELF files or publishes them.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from build_aux_host import META, META_CASE, render
from compare_host import links, sections, symbols
from runtime_resolver import sha256
from source_build import (ROOT, PACKAGE, available_memory, GIB, checked_file,
                          compile_one, read_json, require, sdk_contract,
                          source_contract)

STAT_COMMIT = "9f06802f5494f41ccdce4d3f725462f7ce13cdc1"
STAT_SOURCE = "d19313b5dad4cc7754ba024c6f1936015964e5603b1da4cc7059c5271c0b3bf0"
STAT_COMPILER = "75d6ebe4465b19eb9415fa2345418d8c115268f4ad6e4a2f9f7edeffe19cb1d1"
STAT_BEFORE = "0167af461719009a300e2496f3421d8c7ccf0d761535f4836b81b0a5c9e4dc0a"


def compare(reference, candidate):
    print(f"\n=== ELF COMPARISON: {candidate.name} ===", flush=True)
    print("Sizes:", reference.stat().st_size, "->", candidate.stat().st_size)
    print("Reference SHA256:", sha256(reference))
    print("Candidate SHA256:", sha256(candidate))
    a, b = sections(reference), sections(candidate)
    print("Changed sections:", ", ".join(k for k in sorted(a.keys() | b.keys())
                                         if a.get(k) != b.get(k)) or "NONE")
    ai, ae = symbols(reference)
    bi, be = symbols(candidate)
    print("Imports equal:", ai == bi, "Exports equal:", ae == be)
    print("Links equal:", links(reference) == links(candidate))
    for label, path in (("Original GCC comment", reference), ("Candidate GCC comment", candidate)):
        print(label, flush=True)
        subprocess.run(["readelf", "-p", ".comment", str(path)], check=True)


def metadata(contract, runtime, compiler, output, prior, env):
    _, manifest, derivation, _, comp, _ = contract
    document = read_json(ROOT / META / "receipts" / META_CASE / "PROGRAM_METADATA_BUILD_001.json")
    relative = f"{META}/originals/{META_CASE}/public_program_metadata_001.so"
    pin = derivation["rows"]["engine/" + relative]
    reference = ROOT / relative
    if not reference.is_file() or sha256(reference) != pin["before"]:
        original_reference = Path(document["helper"]["path"])
        reference = checked_file(original_reference.parent, original_reference.name, pin["before"])
    if prior is not None:
        compare(reference, prior.resolve(strict=True))
    old_source = Path(document["source"]["path"])
    local_source = checked_file(comp, "program_metadata.cpp", document["source"]["sha256"])
    old_library = Path(document["qualified_runtime"]["path"])
    checked_file(runtime, "lib64/libTTMLIRRuntime.so", document["qualified_runtime"]["sha256"])
    old_root = Path(manifest["source_provenance_root"])
    # The missing historical generated headers may still be in the original
    # include layout. Test that layout without editing any historical files.
    original = document["command"]
    for i, value in enumerate(original[:-1]):
        if value == "-I":
            require(Path(original[i + 1]).is_dir(),
                    f"Original include directory missing: {original[i + 1]}")
    command = render(original, compiler, output,
                     [(old_root, old_root), (old_library.parents[1], runtime.resolve())],
                     {str(old_source): local_source.resolve()})
    result = compile_one(command, output, env, expected_paths=[str(old_library.parent)])
    compare(reference, output)
    result.update(expected_sha256=pin["before"], exact=result["sha256"] == pin["before"],
                  local_historical_headers=True)
    return result


def dependency_hashes(compiler, flags, source, output, env):
    require(available_memory() >= 26 * GIB, "HOST admission requires 26 GiB available")
    dep_text = subprocess.check_output([str(compiler), *flags, "-M", "-MT", "ttf",
                                        str(source)], cwd=output, env=env,
                                       text=True, timeout=180)
    target, sep, files = dep_text.replace("\\\n", " ").partition(":")
    require(sep and target.strip() == "ttf", "Unexpected dependency output")
    result = {}
    for name in shlex.split(files):
        p = Path(name)
        if not p.is_absolute():
            p = output / p
        require(p.is_file(), f"Missing dependency: {p}")
        result[str(p)] = sha256(p)
    require(str(source) in result and len(result) > 1, "Incomplete compiler dependency inventory")
    return result


def statistics(contract, runtime, compiler, output, args, env):
    _, _, derivation, *_ = contract
    root = args.statistics_root.resolve(strict=True)
    source = args.statistics_source.resolve(strict=True)
    require(source.stat().st_size == 4316 and sha256(source) == STAT_SOURCE,
            "Original statistics source differs")
    sdk_library = checked_file(runtime, "lib64/libTTMLIRCompiler.so", STAT_COMPILER)
    registry = read_json(PACKAGE / "_resources/sdk_repairs/REGISTRY.json")
    reg = registry["repairs"]["compiler_statistics_local"]
    require(reg["runtime"]["compiler"]["sha256"] == STAT_COMPILER
            and reg["runtime"]["pass"]["sha256"] == STAT_BEFORE,
            "Statistics registry differs")
    key = "engine/tt_finetune/" + reg["runtime"]["pass"]["path"]
    pin = derivation["rows"][key]
    require(pin["before"] == STAT_BEFORE, "Statistics predecessor identity differs")
    historical_runpath, = reg["ELF"]["runpath"]
    original_source = root / "source" / ("tt-mlir-" + STAT_COMMIT)
    headers = root / "header-build-v4/include"
    toolchain = root / "extracted/opt/ttmlir-toolchain"
    for p in (original_source / "include", headers, toolchain / "include"):
        require(p.is_dir(), f"Missing historical header input: {p}")
    llvm_config = (toolchain / "bin/llvm-config").resolve(strict=True)
    llvm_hash = sha256(llvm_config)
    llvm_flags = shlex.split(subprocess.check_output(
        [str(llvm_config), "--cxxflags"], env=env, text=True, timeout=30))
    print("LLVM flags:", llvm_flags, flush=True)
    flags = ["-std=c++17", "-fPIC", "-O2", "-I" + str(original_source / "include"),
             "-I" + str(headers), "-I" + str(toolchain / "include"), *llvm_flags]
    deps = dependency_hashes(compiler, flags, source, output.parent, env)
    deps[str(sdk_library)] = sha256(sdk_library)
    deps[str(llvm_config)] = llvm_hash
    (output.parent / "STATISTICS_INPUTS.json").write_text(json.dumps({
        "scope": "Observed local dependency identities; historical header equality not established",
        "source_commit": STAT_COMMIT, "llvm_config_sha256": llvm_hash,
        "llvm_flags": llvm_flags, "files": deps}, indent=2) + "\n")
    print("Recorded", len(deps), "compiler/header/link input identities", flush=True)
    command = [str(compiler), *flags, "-shared", str(source), "-L" + str(sdk_library.parent),
               "-Wl,--no-as-needed", "-lTTMLIRCompiler", "-ldl",
               "-Wl,-rpath," + historical_runpath, "-o", str(output)]
    result = compile_one(command, output, env, expected_paths=[historical_runpath])
    require(all(sha256(Path(name)) == digest for name, digest in deps.items()),
            "Statistics build inputs changed")
    reference = checked_file(PACKAGE, reg["runtime"]["pass"]["path"], STAT_BEFORE)
    compare(reference, output)
    result.update(expected_sha256=pin["before"], exact=result["sha256"] == pin["before"],
                  observed_dependency_count=len(deps), local_historical_headers=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", type=Path, required=True)
    parser.add_argument("--sdk-runtime-wheel", type=Path, required=True)
    parser.add_argument("--statistics-root", type=Path, required=True)
    parser.add_argument("--statistics-source", type=Path, required=True)
    parser.add_argument("--metadata-candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.sdk_profile = "historical"
    args.sdk_manifest = None
    try:
        require(sys.platform == "linux" and os.uname().machine == "x86_64"
                and sys.version_info[:2] == (3, 12), "Linux x86-64 / CPython 3.12 required")
        contract = source_contract()
        pins, manifest, derivation = contract[:3]
        sdk, runtime = sdk_contract(args, pins, manifest, derivation)
        require(shutil.which("g++") and shutil.which("readelf"), "Missing g++ or readelf")
        compiler = Path(shutil.which("g++")).resolve(strict=True)
        require(sha256(compiler) == pins["historical_compiler_sha256"], "Real GCC identity differs")
        output = args.output.resolve()
        require(not output.exists() and all(not output.is_relative_to(p.resolve()) for p in (
            ROOT, sdk, args.statistics_root, args.statistics_source.parent,
            Path(manifest["source_provenance_root"]))),
            "Use a fresh output directory outside all input trees")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("TT_", "PJRT_", "PYTHON"))
               and k not in {"CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH",
                             "OBJC_INCLUDE_PATH", "LIBRARY_PATH", "COMPILER_PATH",
                             "GCC_EXEC_PREFIX", "LD_PRELOAD", "LD_LIBRARY_PATH"}}
        env["LC_ALL"] = "C"
        output.mkdir(parents=True, exist_ok=False)
        results = {}
        builds = (
            ("public_program_metadata_001.so",
             lambda p: metadata(contract, runtime, compiler, p, args.metadata_candidate, env)),
            ("libbn_statistics_cow_effects.so",
             lambda p: statistics(contract, runtime, compiler, p, args, env)),
        )
        for name, build in builds:
            try:
                result = build(output / name)
                print(f"{name}: {'EXACT' if result['exact'] else 'DIFFERENT'}", flush=True)
                results[name] = result
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
                results[name] = {"exact": False, "error": str(error)}
                print(f"{name}: STOPPED: {error}", flush=True)
                log = output / (name + ".build.log")
                if log.is_file():
                    print(log.read_text(errors="replace")[-8000:])
        source_contract()
        sdk_contract(args, pins, manifest, derivation)
        require(sha256(compiler) == pins["historical_compiler_sha256"], "Compiler changed")
        (output / "REMAINING_HOST_BUILD.json").write_text(json.dumps({
            "status": "LOCAL_HISTORICAL_HEADER_DIAGNOSTIC",
            "artifacts": results, "numerical_or_physical_acceptance": False,
            "published": False}, indent=2) + "\n")
        print("EXACT:", sum(r["exact"] for r in results.values()), "/ 2")
        print("OUTPUT:", output)
        return 0 if all(r["exact"] for r in results.values()) else 1
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Remaining HOST build stopped: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
