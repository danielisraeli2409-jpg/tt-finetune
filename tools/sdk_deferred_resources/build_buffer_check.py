"""Build the isolated SDK buffer change with the existing packaged HOST headers.

This never installs the overlay or changes an SDK bundle or release wheel.
The executable configures the actual SDK mock device, not physical hardware.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import resource
import shlex
import stat


def pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    invocation_start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-source", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--native-resources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Run only the SDK-mock lifecycle check after building")
    parser.add_argument("--full-buffer-unit", action="store_true", help="Compile the full SDK buffer.cpp translation unit")
    parser.add_argument("--tensor-construction", action="store_true", help="Also compile the shared MeshBuffer and Tensor construction changes")
    parser.add_argument("--program-construction", action="store_true", help="Also compile typed descriptor binding and Program construction changes")
    parser.add_argument("--dispatch-metadata", action="store_true", help="Also compile the explicit real dispatch-metadata preparation entry")
    parser.add_argument("--worker-construction", action="store_true", help="Also compile resource-context propagation through actual SDK workers")
    parser.add_argument("--trace-storage", action="store_true", help="Also compile the shared exact trace-storage contract")
    parser.add_argument("--transfer-construction", action="store_true", help="Also compile deferred tensor uploads and physical transfer-stage guards")
    parser.add_argument("--reuse-build", type=Path, help="Reuse unchanged object files only after validating all recorded compiler/header identities")
    parser.add_argument("--check-source", default="buffer_lifecycle.cpp", help="Focused C++ check in this tool directory")
    parser.add_argument("--check-argument", action="append", default=[], help="Argument for the selected focused HOST check")
    parser.add_argument("--private-headers", type=Path,
                        default=Path(__file__).with_name("private-headers"),
                        help="Exact pinned private SDK headers with SOURCES.json")
    args = parser.parse_args()
    sdk = args.sdk_source.resolve(strict=True)
    runtime = args.runtime_root.resolve(strict=True)
    native = args.native_resources.resolve(strict=True)
    contract = json.loads(Path(__file__).with_name("sdk-source-contract.json").read_text())
    for row in contract["changes"]:
        if pin(sdk / row["path"])["sha256"] != row["patched_sha256"]:
            raise ValueError(f"Unreviewed SDK source: {row['path']}")
    for row in contract.get("source_modes", []):
        if (pin(sdk / row["path"])["sha256"] != row["sha256"]
                or stat.S_IMODE((sdk / row["path"]).stat().st_mode) != row["patched_mode"]):
            raise ValueError("SDK source-mode contract differs")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("The existing SDK HOST C++ compiler is unavailable")
    template = json.loads((native / "manifest.json").read_text())["command"]
    roots = dict(native_source=str(native / "source"), runtime_root=str(runtime))
    flags = ["-std=c++20", "-I", str(sdk / "tt_metal/api"),
             "-I", str(sdk / "tt_metal/api/tt-metalium"),
             "-I", str(sdk / "tt_metal/common"), "-I", str(sdk / "tt_metal/llrt"),
             "-I", str(sdk / "ttnn/api/ttnn")]
    private_header_sources = []
    if args.private_headers is not None:
        private = args.private_headers.resolve(strict=True)
        private_header_sources = json.loads((private / "SOURCES.json").read_text())
        for row in private_header_sources:
            if (row["commit"] != "f1f4ff75579ebd7a69c7da52d45368f273026d85"
                    or Path(row["path"]).is_absolute() or ".." in Path(row["path"]).parts
                    or pin(private / row["path"])["sha256"] != row["sha256"]):
                raise ValueError("Unverified source-private SDK header")
        flags.extend(["-I", str(private)])
    absent_search_directories = []
    for index, item in enumerate(template):
        if item in ("-I", "-isystem"):
            path = template[index + 1].format_map(roots)
            original = str(runtime / "tt-metal")
            if path == original or path.startswith(original + "/"):
                path = str(sdk) + path[len(original):]
            if not Path(path).is_dir():
                # Preserve the existing compiler recipe's search order. GCC
                # ignores absent optional search directories; an actually
                # required header must still fail the real compilation.
                absent_search_directories.append(path)
            flags.extend([item, path])
        elif item.startswith("-D"):
            flags.append(item)
    env = dict(os.environ)
    for name in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "LIBRARY_PATH", "LD_PRELOAD"):
        env.pop(name, None)
    libraries = runtime / "lib64"
    compatibility = runtime.parent.parent / "compat"
    private_libraries = runtime.parent / "pjrt_plugin_tt.libs"
    if not (compatibility / "libmpi.so.40").is_file():
        raise FileNotFoundError(compatibility / "libmpi.so.40")
    link = [f"-L{libraries}", f"-Wl,-rpath,{libraries}",
            f"-L{compatibility}", f"-Wl,-rpath,{compatibility}", f"-Wl,-rpath-link,{compatibility}",
            f"-Wl,-rpath,{private_libraries}", f"-Wl,-rpath-link,{private_libraries}",
            "-l:_ttnncpp.so", "-ltt_metal", "-ltt_stl", "-l:libtt-umd.so.0", "-l:libfmt.so.11", "-l:libmpi.so.40"]
    if args.worker_construction:
        link.append("-l:libnuma.so.1")
    source = sdk / "tt_metal/impl/buffers/buffer.cpp"
    if Path(args.check_source).name != args.check_source:
        raise ValueError("Focused check must be a source file in the reviewed tool directory")
    check = Path(__file__).with_name(args.check_source)
    # Preserve the exact focused source and patch, rather than leaving receipts
    # dependent on files that subsequent development legitimately changes.
    check_origin = pin(check)
    preserved = output / "inputs"
    preserved.mkdir()
    inputs = []
    for path in (check, Path(__file__), Path(__file__).with_name("deferred-buffer.patch"),
                 Path(__file__).with_name("sdk-source-contract.json"), *sorted(Path(__file__).parent.glob("*.hpp"))):
        before = pin(path)
        target = preserved / path.name
        shutil.copy2(path, target)
        archived = pin(target)
        if archived["sha256"] != before["sha256"]:
            raise ValueError("Focused build input changed while preserving its source")
        inputs.append(dict(original=before, preserved=archived))
    check = preserved / check.name
    # Build the complete pinned translation unit. The original source-private
    # header omitted by the SDK public file set is now present and hash-bound.
    unit = source
    units = [unit]
    if args.tensor_construction:
        units += [sdk / path for path in (
            "tt_metal/distributed/mesh_buffer.cpp", "tt_metal/impl/tensor/mesh_tensor.cpp",
            "tt_metal/impl/tensor/tensor_impl.cpp", "ttnn/core/tensor/tensor_ops.cpp", "ttnn/core/tensor/tensor.cpp")]
    if args.program_construction:
        units += [sdk / path for path in (
            "tt_metal/impl/program/program_descriptors.cpp", "tt_metal/impl/program/program.cpp",
            "tt_metal/impl/buffers/circular_buffer_config.cpp",
            "tt_metal/impl/buffers/circular_buffer.cpp")]
    if args.dispatch_metadata:
        if (private / "upstream-layout/tt_stl/tt_stl").resolve(strict=True) != (private / "tt_stl").resolve(strict=True):
            raise ValueError("Source-private include layout does not resolve to the reviewed SDK headers")
        units += [sdk / "tt_metal/distributed/mesh_workload.cpp", sdk / "tt_metal/impl/program/dispatch.cpp",
                  sdk / "tt_metal/impl/dispatch/device_command.cpp", sdk / "tt_metal/impl/dispatch/system_memory_manager.cpp"]
    if args.worker_construction:
        units += [sdk / "tt_metal/impl/threading/thread_pool.cpp"]
    if args.transfer_construction:
        if not args.tensor_construction:
            raise ValueError("Transfer construction requires the actual Tensor/MeshBuffer construction units")
        units += [sdk / "tt_metal/impl/tensor/tensor_apis.cpp",
                  sdk / "tt_metal/distributed/mesh_command_queue_base.cpp",
                  sdk / "tt_metal/distributed/fd_mesh_command_queue.cpp"]
    if args.trace_storage or args.dispatch_metadata:
        units += [sdk / "tt_metal/distributed/mesh_trace.cpp"]
    for unit in units:
        relative = str(unit.relative_to(sdk))
        if not any(row["path"] == relative for row in contract["changes"]):
            if pin(unit)["sha256"] != pin(runtime / "tt-metal" / relative)["sha256"]:
                raise ValueError(f"Unchanged SDK compilation unit differs: {relative}")
    overlay = output / "libtt_deferred_buffer.so"
    executable = output / "buffer_lifecycle"
    objects = [output / f"sdk-{index}.o" for index in range(len(units))]
    commands = []
    receipt = dict(scope="ISOLATED_HOST_BUILD_ONLY", compiler=pin(compiler),
                   sources=[*[pin(unit) for unit in units], pin(sdk / "tt_metal/api/tt-metalium/buffer.hpp"), pin(check)],
                   command_template=pin(native / "manifest.json"), commands=commands, stages=[], object_compilations=[])
    receipt["absent_recipe_search_directories"] = absent_search_directories
    receipt["private_sdk_header_sources"] = private_header_sources
    receipt["reproducible_inputs"] = inputs
    receipt["focused_source_origin"] = check_origin
    receipt["complete_buffer_translation_unit"] = True
    old_objects = []
    if args.reuse_build:
        old = json.loads((args.reuse_build.resolve(strict=True) / "BUILD.json").read_text())
        if old["compiler"] == receipt["compiler"]:
            old_objects = old.get("object_compilations", [])
    try:
        for index, (unit, obj) in enumerate(zip(units, objects)):
            start = time.monotonic()
            depfile = output / f"sdk-{index}.d"
            unit_flags = flags + (["-I", str(private / "upstream-layout")] if unit.name == "dispatch.cpp" else [])
            if unit.name == "fd_mesh_command_queue.cpp":
                tracy = sdk / "tt_metal/third_party/tracy/public"
                if not (tracy / "tracy/TracyTTDevice.hpp").is_file():
                    raise FileNotFoundError("Transfer construction needs the complete pinned SDK Tracy header closure")
                unit_flags += ["-I", str(tracy)]
            if unit.name in ("device_command.cpp", "system_memory_manager.cpp", "fd_mesh_command_queue.cpp"):
                if "avx2" not in Path("/proc/cpuinfo").read_text().split():
                    raise RuntimeError("Pinned SDK command-copy implementation requires an AVX2 HOST")
                unit_flags += ["-mavx2"]
            signature = [compiler, *unit_flags, "-O1", "-fPIC", "-c", str(unit)]
            reused = None
            for old in old_objects:
                if old["signature"] != signature:
                    continue
                # Re-resolve include selection, including newly added headers
                # that might shadow an older recorded dependency in the same -I
                # path. Existing-file hashes alone cannot detect that change.
                selected = output / f"sdk-{index}-selected.d"
                preprocessor = [compiler, *unit_flags, "-O1", "-fPIC", "-M", "-MF", str(selected), str(unit)]
                commands.append(preprocessor)
                with (output / f"dependencies-{index}.log").open("xb") as log:
                    probe = subprocess.run(preprocessor, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=120)
                if probe.returncode:
                    break
                paths = shlex.split(selected.read_text().replace("\\\n", " ").split(":",1)[1])
                current = [pin(path) for path in sorted(set(paths))]
                if current == old["dependencies"] and pin(old["object"]["path"]) == old["object"]:
                    reused = old
                break
            if reused:
                shutil.copy2(reused["object"]["path"], obj)
                dependencies = reused["dependencies"]
                receipt["stages"].append(dict(stage=f"compile-{index}", seconds=time.monotonic()-start,
                                              reused_from=reused["object"]["path"], exit_code=0))
            else:
                command = [compiler, *unit_flags, "-O1", "-fPIC", "-MD", "-MF", str(depfile), "-c", str(unit), "-o", str(obj)]
                commands.append(command)
                with (output / f"compile-{index}.log").open("xb") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=300)
                receipt["stages"].append(dict(stage=f"compile-{index}", seconds=time.monotonic()-start, exit_code=result.returncode))
                if result.returncode:
                    raise RuntimeError(f"Isolated SDK compilation failed; see {output / f'compile-{index}.log'}")
                prerequisites = shlex.split(depfile.read_text().replace("\\\n", " ").split(":",1)[1])
                dependencies = [pin(path) for path in sorted(set(prerequisites))]
            receipt["object_compilations"].append(dict(signature=signature, dependencies=dependencies, object=pin(obj)))
        link_commands = [
            [compiler, "-shared", *map(str, objects), *link, "-Wl,-z,defs", "-o", str(overlay)],
            [compiler, *flags, "-O1", str(check), f"-L{output}", f"-Wl,-rpath,{output}", "-ltt_deferred_buffer", *link, "-o", str(executable)],
        ]
        commands.extend(link_commands)
        for index, command in enumerate(link_commands):
            start = time.monotonic()
            with (output / f"build-{index}.log").open("xb") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=300)
            receipt["stages"].append(dict(stage=index, seconds=time.monotonic() - start, exit_code=result.returncode))
            if result.returncode:
                raise RuntimeError(f"Isolated SDK build failed; see {output / f'build-{index}.log'}")
        receipt["artifacts"] = [pin(overlay), pin(executable)]
        if args.run:
            env["TT_METAL_RUNTIME_ROOT"] = str(sdk)
            env["TT_METAL_KERNEL_PATH"] = str(sdk)
            env["LD_LIBRARY_PATH"] = ":".join(map(str, (libraries, private_libraries, compatibility)))
            env["TT_METAL_CACHE"] = str(output / "kernel-cache")
            def disable_core_dump():
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            start = time.monotonic()
            log_path = output / "RUN.log"
            with log_path.open("xb") as log:
                result = subprocess.run([str(executable), *args.check_argument], stdout=log, stderr=subprocess.STDOUT,
                                        env=env, cwd=output, timeout=60, preexec_fn=disable_core_dump)
            receipt["run"] = dict(exit_code=result.returncode, seconds=time.monotonic() - start, log=pin(log_path))
            if result.returncode:
                raise RuntimeError(f"SDK mock lifecycle check failed; see {log_path}")
            records = []
            for line in log_path.read_text().splitlines():
                if not line.startswith("{"):
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and all(key in record for key in (
                        "checks", "status", "training_updates", "physical_devices_opened")):
                    records.append(record)
            if (len(records) != 1 or records[0]["status"] != "PASS" or records[0]["training_updates"] != 0
                    or records[0]["physical_devices_opened"] != 0
                    or type(records[0]["checks"]) is not int or records[0]["checks"] <= 0):
                raise ValueError("SDK mock result does not establish the deferred-buffer contract")
            if "described_live_bytes_per_bank" in records[0]:
                if records[0]["described_live_bytes_per_bank"] <= records[0]["mock_capacity_bytes_per_bank"]:
                    raise ValueError("Oversized description check did not exceed device capacity")
            receipt["run"]["result"] = records[0]
            identity_path = output / "SDK_BUILD_IDENTITY.json"
            if identity_path.is_file():
                actual = json.loads(identity_path.read_bytes())
                if actual.get("observed_from_actual_sdk") is not True:
                    raise ValueError("Kernel compiler identity was not observed from the actual SDK")
                selected = [Path(word) for word in shlex.split(actual["compiler_command"])
                            if Path(word).name == "riscv-tt-elf-g++"]
                if len(selected) != 1:
                    raise ValueError("SDK selected an unknown numerical kernel compiler")
                kernel_compiler = selected[0].resolve(strict=True)
                identity = pin(kernel_compiler)
                expected = contract.get("reference_kernel_toolchain", {}).get("compiler_sha256")
                if expected is None or identity["sha256"] != expected:
                    raise ValueError("SDK numerical compiler differs from the declared original reference")
                version = subprocess.run([str(kernel_compiler), "--version"], check=True,
                                         capture_output=True, text=True, timeout=20).stdout
                sfpi_root = kernel_compiler.parents[2]
                headers = [pin(path) for path in sorted((sfpi_root / "include").rglob("*")) if path.is_file()]
                receipt["kernel_build_identity"] = dict(actual, compiler=identity,
                    compiler_version=version.splitlines()[0], sfpi_headers=headers,
                    observation=pin(identity_path))
    finally:
        receipt["wall_seconds"] = time.monotonic() - invocation_start
        (output / "BUILD.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(executable=str(executable), overlay=str(overlay))))


if __name__ == "__main__":
    main()
