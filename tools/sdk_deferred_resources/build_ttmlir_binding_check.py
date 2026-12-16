"""Build the real TTMLIR argument boundary against the isolated SDK control.

No numerical graph compilation, physical device or installed release changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


def pin(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-build", type=Path, required=True)
    parser.add_argument("--ttmlir-source-root", type=Path, required=True)
    parser.add_argument("--patched-source", type=Path, required=True)
    parser.add_argument("--flatbuffers-include", type=Path, required=True)
    parser.add_argument("--python-library", type=Path, required=True)
    parser.add_argument("--native-library-manifest", type=Path,
                        help="Use verified rebuilt native libraries, with no SDK overlay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tool = Path(__file__).resolve().parent
    contract = json.loads((tool / "ttmlir-source-contract.json").read_bytes())
    original = args.ttmlir_source_root.resolve(strict=True) / contract["path"]
    changed = args.patched_source.resolve(strict=True)
    if (pin(original)["sha256"] != contract["original_sha256"]
            or pin(changed)["sha256"] != contract["patched_sha256"]):
        raise ValueError("TTMLIR source differs from its exact pinned boundary")
    sdk_build = args.sdk_build.resolve(strict=True)
    sdk_receipt = json.loads((sdk_build / "BUILD.json").read_bytes())
    if sdk_receipt.get("run", {}).get("result", {}).get("status") != "PASS":
        raise ValueError("SDK control has not passed its binding/encoder checks")
    overlay = sdk_build / "libtt_deferred_buffer.so"
    if pin(overlay) not in sdk_receipt["artifacts"]:
        raise ValueError("SDK control library changed")
    output = args.output.absolute()
    output.mkdir()
    inputs = output / "inputs"
    inputs.mkdir()
    sources = []
    for path in (Path(__file__), tool / "ttmlir_typed_bindings.cpp", tool / "ttmlir-source-contract.json",
                 tool / "ttmlir-generic-bindings.patch", sdk_build / "BUILD.json", *tool.glob("*.hpp")):
        before = pin(path)
        copied = inputs / path.name
        shutil.copy2(path, copied)
        if pin(copied)["sha256"] != before["sha256"]:
            raise ValueError("Binding-check input changed during preservation")
        sources.append(dict(original=before, preserved=pin(copied)))
    original_bytes = original.read_bytes()
    # Only the namespace is renamed for side-by-side access to original static
    # helpers. Both complete translation units remain otherwise unmodified.
    old_namespace = b"namespace tt::runtime::ttnn::operations::generic_op {"
    if original_bytes.count(old_namespace) != 1:
        raise ValueError("Original TTMLIR namespace boundary changed")
    reference = inputs / "reference_generic_op.cpp"
    reference.write_bytes(original_bytes.replace(old_namespace,
        b"namespace tt::runtime::ttnn::operations::generic_op_reference {", 1))
    patched = inputs / "deferred_generic_op.cpp"
    patched.write_bytes(changed.read_bytes())
    command = sdk_receipt["commands"][-1]
    complete_flatbuffers = args.flatbuffers_include.resolve(strict=True)
    if not (complete_flatbuffers / "flatbuffers/idl.h").is_file():
        raise ValueError("Complete pinned FlatBuffers header closure is required")
    flatbuffers_overlap = []
    for index, value in enumerate(command):
        if value == "-I" and "flatbuffers-source-001/include" in command[index + 1]:
            subset = Path(command[index + 1])
            for existing in sorted(subset.rglob("*.h")):
                full = complete_flatbuffers / existing.relative_to(subset)
                if pin(existing)["sha256"] != pin(full)["sha256"]:
                    raise ValueError(f"FlatBuffers header differs: {existing.relative_to(subset)}")
                flatbuffers_overlap.append(pin(existing))
    if not flatbuffers_overlap:
        raise ValueError("Existing FlatBuffers dependency identity is unavailable")
    cpp = next(i for i, value in enumerate(command) if value.endswith(".cpp"))
    if command[-2] != "-o":
        raise ValueError("Unknown SDK control compiler recipe")
    sdk_source = Path(command[command.index("-I") + 1]).parents[1]
    native_manifest = None
    native_libraries = None
    if args.native_library_manifest:
        native_manifest = json.loads(args.native_library_manifest.read_bytes())
        for row in native_manifest.values():
            if pin(row["candidate"])["sha256"] != row["candidate_sha256"]:
                raise ValueError("Rebuilt native library changed")
        native_libraries = Path(native_manifest["libtt_metal.so"]["candidate"]).parent
        native_sdk = native_libraries.parent / "tt-metal"
        if not native_sdk.is_dir():
            raise ValueError("Frozen native SDK source/header contract is unavailable")
        old_sdk = str(sdk_source)
        command = [value.replace(old_sdk, str(native_sdk)) for value in command]
        sdk_source = native_sdk
    runtime = next(Path(value[2:]) for value in command[cpp + 1:]
                   if value.startswith("-L") and value.endswith("/lib64"))
    runtime_library = runtime / "libTTMLIRRuntime.so"
    if pin(runtime_library)["sha256"] != contract["baseline_runtime_sha256"]:
        raise ValueError("TTMLIR runtime binary differs from its pinned dependency")
    python_library = args.python_library.resolve(strict=True)
    if not python_library.name.startswith("libpython3.12.so"):
        raise ValueError("Pinned SDK embedding requires the real CPython3.12 library")
    executable = output / "ttmlir_typed_bindings"
    deps = output / "headers.d"
    schema_include = output / "generated/include"
    schema_output = schema_include / "ttmlir/Target/TTMetal"
    schema_output.mkdir(parents=True)
    flatc = complete_flatbuffers.parent / "bin/flatc"
    schema_generator = args.ttmlir_source_root / "tools/scripts/sha256-include-gen.py"
    cmake_authority = args.ttmlir_source_root / "cmake/modules/BuildFlatbuffers.cmake"
    schema_inputs = [pin(path) for folder in ("Common", "TTMetal")
                     for path in sorted((args.ttmlir_source_root / "include/ttmlir/Target" / folder).glob("*.fbs"))]
    schema_commands = []
    # Reuse the pinned runtime's own compiler/options and schema-hash script.
    # These are missing private build headers, never invented schema constants.
    for name in ("types", "command", "program", "binary"):
        compile_schema = [str(flatc), "-I", str(args.ttmlir_source_root / "include"),
            "--bfbs-gen-embed", "--cpp", "--cpp-std", "c++17", "--scoped-enums", "--warnings-as-errors",
            "--keep-prefix", "--gen-name-strings", "--gen-object-api", "-o", str(schema_output), name + ".fbs"]
        hash_schema = [sys.executable, str(schema_generator), "tt::target::ttmetal", name + "_bfbs_schema_hash",
                       str(schema_output / (name + "_bfbs_generated.h")),
                       str(schema_output / (name + "_bfbs_hash_generated.h"))]
        for generate in (compile_schema, hash_schema):
            schema_commands.append(generate)
            subprocess.run(generate, cwd=args.ttmlir_source_root / "include/ttmlir/Target/TTMetal",
                           check=True, capture_output=True, timeout=30)
    invocation = [*command[:cpp], "-I", str(complete_flatbuffers),
                  "-I", str(schema_include),
                  "-I", str(args.ttmlir_source_root / "runtime/lib/ttnn"),
                  "-I", str(args.ttmlir_source_root / "include"),
                  "-I", str(args.ttmlir_source_root / "runtime/include"),
                  f'-DTTMLIR_REFERENCE_GENERIC_SOURCE="{reference}"',
                  f'-DTTMLIR_DEFERRED_GENERIC_SOURCE="{patched}"',
                  "-MD", "-MF", str(deps), str(inputs / "ttmlir_typed_bindings.cpp"),
                  *command[cpp + 1:-2], "-l:libTTMLIRRuntime.so", str(python_library),
                  f"-Wl,-rpath,{python_library.parent}", "-o", str(executable)]
    if native_libraries is not None:
        # Remove only the declared SDK overlay. Existing TTMLIR and other donor
        # libraries retain their explicit dependency identities and search paths.
        excluded = {"-ltt_deferred_buffer", f"-L{sdk_build}", f"-Wl,-rpath,{sdk_build}"}
        invocation = [value for value in invocation if value not in excluded]
        invocation[1:1] = [f"-L{native_libraries}", f"-Wl,-rpath,{native_libraries}"]
        invocation[-2:-2] = ["-ltracy"]
    receipt = dict(scope="ISOLATED_REAL_TTMLIR_BOUNDARY_CONTROL;NOT_TRAINING",
                   sdk_build=pin(sdk_build / "BUILD.json"), sdk_overlay=pin(overlay),
                   compiler=pin(invocation[0]), original_source=pin(original), changed_source=pin(changed),
                   namespace_only_reference=pin(reference), archived_changed_source=pin(patched),
                   runtime_library=pin(runtime_library), inputs=sources, command=invocation,
                   python_library=pin(python_library),
                   flatbuffers_overlap=flatbuffers_overlap,
                   schema_build=dict(compiler=pin(flatc), inputs=schema_inputs, authority=pin(cmake_authority),
                                     hash_generator=pin(schema_generator), commands=schema_commands,
                                     outputs=[pin(path) for path in sorted(schema_output.glob("*.h"))]),
                   physical_devices_opened=0, training_updates=0)
    receipt["overlay_used"] = native_libraries is None
    if args.native_library_manifest:
        receipt["native_library_manifest"] = pin(args.native_library_manifest)
    env = dict(os.environ)
    for name in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "LIBRARY_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"):
        env.pop(name, None)
    env["TT_METAL_RUNTIME_ROOT"] = str(sdk_source)
    env["TT_METAL_KERNEL_PATH"] = str(sdk_source)
    env["TT_METAL_CACHE"] = str(output / "kernel-cache")
    env["TT_METAL_TESTING_CAPTURE_MOCK_WRITES"] = "1"
    started = time.monotonic()
    try:
        with (output / "BUILD.log").open("wb") as log:
            result = subprocess.run(invocation, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=180)
        receipt["build_exit_code"] = result.returncode
        if result.returncode:
            raise RuntimeError("TTMLIR typed binding control did not compile; see BUILD.log")
        receipt["executable"] = pin(executable)
        headers = shlex.split(deps.read_text().replace("\\\n", " ").split(":", 1)[1])
        receipt["headers"] = [pin(path) for path in sorted(set(headers))]
        if native_libraries is None:
            env["LD_PRELOAD"] = str(overlay)
        env["LD_LIBRARY_PATH"] = ":".join(value[len("-Wl,-rpath,"):] for value in invocation
                                            if value.startswith("-Wl,-rpath,"))
        def no_core_dump():
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        with (output / "RUN.log").open("wb") as log:
            result = subprocess.run([str(executable)], cwd=output, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=120, preexec_fn=no_core_dump)
        receipt["run_exit_code"] = result.returncode
        if native_manifest is not None:
            mappings = json.loads((output / "LOADED_LIBRARY_MAPS.json").read_bytes())
            expected = {name: Path(row["candidate"]).resolve() for name, row in native_manifest.items()}
            seen = set()
            for name in mappings:
                path = Path(name)
                if "tt_deferred_buffer" in path.name:
                    raise ValueError("Native control accidentally loaded the SDK overlay")
                if path.name in expected:
                    if path.resolve() != expected[path.name]:
                        raise ValueError("Native control loaded another SDK implementation")
                    seen.add(path.name)
            if not {"libtt_metal.so", "_ttnncpp.so"} <= seen:
                raise ValueError("Native control did not resolve its required rebuilt SDK libraries")
            receipt["native_origins_verified"] = sorted(seen)
        parsed = [json.loads(line) for line in (output / "RUN.log").read_text().splitlines()
                  if line.startswith('{"')]
        receipt["result"] = next((item for item in parsed if item.get("status") == "PASS"), None)
        if result.returncode or receipt["result"] is None:
            raise RuntimeError("TTMLIR typed binding control failed; see RUN.log")
        print(json.dumps(receipt["result"]))
    finally:
        receipt["wall_seconds"] = time.monotonic() - started
        (output / "RESULT.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
