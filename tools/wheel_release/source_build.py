#!/usr/bin/env python3
"""Local source-build preflight and unqualified HOST compilation.

No SDK download, wheel publication, device launch, historical authority rewrite
or installation into the live runtime is performed by this tool.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile

from runtime_resolver import safe_name, sha256, validate_manifest, verify_tree

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "staged-public-source/tt_finetune"
RESOURCES = PACKAGE / "_resources"
PATCH = ROOT / "release_support/source-patch/tt_finetune"
INPUTS = Path(__file__).with_name("source-build-inputs.json")
GIB = 1024 ** 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def checked_file(root, relative, digest, size=None):
    path = root / safe_name(relative)
    require(path.is_file() and path.resolve().is_relative_to(root.resolve()),
            f"Missing or escaped input: {relative}")
    require((size is None or path.stat().st_size == size) and sha256(path) == digest,
            f"Input identity differs: {relative}")
    return path


def release_resource(relative, digest):
    # The recovered tree keeps these final metadata files in source-patch.
    # Read them there without silently applying a patch to the checkout.
    root = PACKAGE if (PACKAGE / relative).exists() else PATCH
    return checked_file(root, relative, digest)


def source_contract():
    pins = read_json(INPUTS)
    require(pins["schema"] == "tt-finetune-source-build-inputs-v1", "Unknown build input schema")
    release = read_json(ROOT / "release_support/release-0.3-manifest.json")
    require(release["version"] == pins["release_version"]
            and release["previous_sdk_bundle"] == pins["final_sdk_bundle_id"],
            "Build inputs do not match the frozen release identity")
    derivation = read_json(release_resource("_resources/portable-elf-derivation.json",
                                           pins["portable_derivation_sha256"]))
    require(derivation["derived_bundle_id"] == pins["final_sdk_bundle_id"]
            and derivation["original_runtime_manifest_sha256"] == pins["native_source_manifest_sha256"]
            and derivation["numerical_or_physical_acceptance"] is False,
            "Unexpected portable derivation")
    transition = derivation["sfpi_substitution"]
    previous = read_json(release_resource("_resources/portable-elf-derivation-predecessor.json",
                                         transition["predecessor_derivation_sha256"]))
    sfpi = read_json(release_resource(transition["receipt_path"], transition["receipt_sha256"]))
    require(previous["derived_bundle_id"] == transition["predecessor_bundle_id"]
            and sfpi["target_text_exact_for_two_probes"] is True,
            "SFPI substitution authority differs")

    native = RESOURCES / "native_runtime"
    manifest_path = checked_file(native, "manifest.json", pins["native_source_manifest_sha256"])
    manifest = read_json(manifest_path)
    require(manifest["schema"] == "tt-finetune-native-runtime-source-v1"
            and manifest["trace_replay_allowed"] is False,
            "Unexpected Native source contract")
    native_root = native / "source"
    native_rows = [r for r in manifest["files"] if r["root"] == "native_source"]
    sdk_rows = [r for r in manifest["files"] if r["root"] == "runtime_root"]
    require(len(native_rows) == pins["native_source_files"]
            and len(sdk_rows) == pins["runtime_sdk_dependencies"]
            and len(native_rows) + len(sdk_rows) == len(manifest["files"]),
            "Native dependency roster changed")
    for row in native_rows:
        checked_file(native_root, row["path"], row["sha256"], row["bytes"])

    comp = RESOURCES / "native_compiler"
    meta = read_json(checked_file(comp, "PROVENANCE.json", pins["metadata_provenance_sha256"]))
    checked_file(comp, "program_metadata.cpp", meta["sources"]["program_metadata.cpp"]["sha256"])
    creators = comp / "creators"
    creator = read_json(checked_file(creators, "PROVENANCE.json", pins["creator_provenance_sha256"]))
    retention = read_json(checked_file(creators, "RETENTION_PROVENANCE.json",
                                       pins["retention_provenance_sha256"]))
    for provenance in (creator, retention):
        for name, row in provenance["sources"].items():
            require(Path(name).name == name, "Creator source is not a local filename")
            checked_file(creators, name, row["sha256"])

    includes = {}
    for row in native_rows:
        for kind, marker in (("flatbuffers", "/flatbuffers-source-001/include/"),
                             ("json", "/header-dependencies-001/json/include/")):
            if marker not in row["path"]:
                continue
            relative = row["path"].split(marker, 1)[0] + marker.rstrip("/")
            path = (native_root / relative).resolve()
            require(path.is_relative_to(native_root.resolve()) and path.is_dir(),
                    "Creator header directory escapes its source tree")
            require(kind not in includes or includes[kind] == path,
                    f"Conflicting creator include roots: {kind}")
            includes[kind] = path
    require(set(includes) == {"flatbuffers", "json"}, "Missing creator headers")
    print(f"PASS: {len(native_rows)} exact Native source files and compiler helper sources", flush=True)
    return pins, manifest, derivation, native_root, comp, includes


def sdk_bundle_id(pins, profile):
    if profile == "final":
        return pins["final_sdk_bundle_id"]
    require(profile == "historical", "Unknown SDK profile")
    return pins["old_builder_sdk_bundle_id"]


def sdk_input_manifest(args, pins):
    if args.sdk_runtime_wheel is None:
        require(args.sdk_manifest is not None, "Supply --sdk-manifest or --sdk-runtime-wheel")
        return read_json(args.sdk_manifest)
    require(args.sdk_profile == "historical", "Original runtime wheel requires --sdk-profile historical")
    authority = read_json(Path(__file__).with_name("sdk-wheels.json"))
    bundle = sdk_bundle_id(pins, args.sdk_profile)
    require(authority["bundle_id"] == bundle, "Historical SDK authority differs")
    row = authority["packages"]["tt-finetune-runtime"]
    wheel = checked_file(args.sdk_runtime_wheel.parent.resolve(), args.sdk_runtime_wheel.name,
                         row["sha256"], row["bytes"])
    require(wheel.name == row["filename"], "Unexpected historical runtime wheel filename")
    with ZipFile(wheel) as archive:
        identity = json.loads(archive.read("tt_finetune_runtime/_identity.json"))
        require(identity["bundle_id"] == bundle, "Historical runtime wheel identity differs")
        return json.loads(archive.read("tt_finetune_runtime/_manifest.json"))


def sdk_contract(args, pins, manifest, derivation):
    require(args.sdk_root is not None, "Supply --sdk-root for an SDK check")
    sdk_root = args.sdk_root.resolve(strict=True)
    sdk_manifest = sdk_input_manifest(args, pins)
    bundle_id = sdk_bundle_id(pins, args.sdk_profile)
    if args.sdk_profile == "historical":
        require(bundle_id == derivation["original_bundle_id"],
                "Historical SDK does not match the Native predecessor authority")
    validate_manifest(sdk_manifest, bundle_id)
    if args.sdk_profile == "final":
        require(len(sdk_manifest["entries"]) == pins["final_sdk"]["entries"],
                "SDK inventory count differs")
    verify_tree(sdk_root, sdk_manifest)
    runtime = sdk_root / safe_name(sdk_manifest["qualified_runtime"]["sdk_root"])
    prefix = "sdk/site-packages/pjrt_plugin_tt/"
    for row in manifest["files"]:
        if row["root"] != "runtime_root":
            continue
        change = (derivation["rows"].get(prefix + row["path"])
                  if args.sdk_profile == "final" else None)
        if change is None:
            digest, size = row["sha256"], row["bytes"]
        else:
            require(change["before"] == row["sha256"], "SDK predecessor pin differs")
            digest, size = change["after"], change.get("bytes")
        checked_file(runtime, row["path"], digest, size)
    print(f"PASS: {bundle_id}; {args.sdk_profile} SDK tree and all pinned runtime inputs", flush=True)
    return sdk_root, runtime

def historical_blockers(derivation):
    expected = {
        "_resources/portable-elf-derivation.json",
        "_resources/portable-elf-derivation-predecessor.json",
        "_resources/sfpi-substitution.json",
        "_resources/native_prebuilt/manifest.json",
        "_resources/native_prebuilt/manifest.before-portable.json",
        *("_resources/native_prebuilt/" + name for name in (
            "unified_native.so", "metadata.so", "source-creator-ports",
            "decoder_retained_ports", "literal_numeric_attributes")),
    }
    for name in sorted(expected):
        if not (PACKAGE / name).is_file():
            print("HISTORICAL STAGING MISSING:", name)
    for key, row in sorted(derivation["rows"].items()):
        if not key.startswith("engine/"):
            continue
        relative = key.removeprefix("engine/")
        root = ROOT if relative.startswith("native_engine/") else ROOT / "staged-public-source"
        path = root / safe_name(relative)
        if not path.is_file() or sha256(path) != row["after"]:
            print("HISTORICAL ELF MISSING OR DIFFERENT:", relative)
    print("The frozen 0.3 authority does not automatically admit newly compiled binaries.")
    print("Full source-to-wheel assembly and new device qualification remain separate gates.")


def available_memory():
    fields = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(line.split()[1]) * 1024 for line in fields if line.startswith("MemAvailable:"))
    # Account for cgroup v2 limits as well as physical memory.
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if not line.startswith("0::"):
            continue
        root = Path("/sys/fs/cgroup")
        path = root / line.split("::", 1)[1].lstrip("/")
        if not path.is_relative_to(root):
            continue
        for group in (path, *path.parents):
            if not group.is_relative_to(root):
                break
            limit, used = group / "memory.max", group / "memory.current"
            if limit.is_file() and used.is_file():
                value = limit.read_text().strip()
                if value != "max":
                    available = min(available, max(0, int(value) - int(used.read_text())))
    return available


def compile_one(command, output, environment, *, expected_paths=None):
    require(available_memory() >= 26 * GIB, "HOST build requires 16 GiB plus 10 GiB reserve")
    require(shutil.disk_usage(output.parent).free >= 5 * GIB, "HOST build requires 5 GiB free disk")
    log = output.with_suffix(output.suffix + ".build.log")
    output.with_suffix(output.suffix + ".command.json").write_text(json.dumps(command, indent=2) + "\n")
    print("Building:", output.name, flush=True)
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=output.parent, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        started = time.monotonic()
        try:
            while process.poll() is None:
                require(available_memory() >= 10 * GIB, "HOST memory reserve lost")
                require(time.monotonic() - started < 1800, "HOST compiler timed out")
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
    require(process.returncode == 0 and output.is_file(), f"Compile failed: {log}")
    readelf = subprocess.check_output(["readelf", "-WhdV", str(output)], text=True, env=environment)
    require(re.search(r"(?m)^\s*Class:\s+ELF64\s*$", readelf)
            and re.search(r"(?m)^\s*Machine:\s+Advanced Micro Devices X86-64\s*$", readelf),
            f"Not an x86-64 ELF: {output}")
    paths = re.findall(r"\((?:RPATH|RUNPATH)\).*\[(.*?)\]", readelf)
    needed = re.findall(r"\(NEEDED\).*\[(.*?)\]", readelf)
    if expected_paths is None:
        expected_paths = ["$ORIGIN"] if output.suffix == ".so" else []
    require(paths == expected_paths
            and all(Path(name).name == name for name in needed),
            f"Nonportable loader dependency: {output.name}")
    output.with_suffix(output.suffix + ".elf.txt").write_text(readelf)
    return {"sha256": sha256(output), "bytes": output.stat().st_size, "needed": needed}


def prefix_map_flags(layout, sdk, pins):
    """Diagnostic historical path mapping or stable paths for new candidates."""
    if layout == "local":
        return []
    if layout == "historical":
        # Only use the recorded path strings. Do not read from or build into
        # the original maintainer's workspace.
        original = read_json(PATCH / "_resources/native_prebuilt/manifest.json")
        require(original["runtime_build"]["source_manifest_sha256"]
                == pins["native_source_manifest_sha256"]
                and original["runtime_build"]["compiler"]["sha256"]
                == pins["historical_host_compiler_wrapper"]["sha256"],
                "Historical build recipe identity differs")
        roots = original["runtime_recipe"]["recorded_roots"]
        old_source = Path(roots["native_source"])
        old_runtime = Path(roots["runtime_root"])
        require(old_source.is_absolute() and old_runtime.is_absolute()
                and old_source.parts[-4:] == ("tt_finetune", "_resources", "native_runtime", "source")
                and old_runtime.parts[-2:] == ("site-packages", "pjrt_plugin_tt"),
                "Unexpected historical path layout")
        package_target = old_source.parents[2]
        runtime_target = old_runtime
    else:
        require(layout == "canonical", "Unknown path layout")
        package_target = Path("/usr/src/tt-finetune/tt_finetune")
        runtime_target = Path("/usr/src/tt-finetune/sdk/site-packages/pjrt_plugin_tt")
    mappings = [(PACKAGE.resolve(), package_target)]
    if sdk:
        mappings.append((sdk[1].resolve(), runtime_target))
    return [f"-ffile-prefix-map={source}={target}" for source, target in mappings]


def build_host(args, contract):
    pins, manifest, derivation, native_root, comp, includes = contract
    require(sys.platform == "linux" and os.uname().machine == "x86_64", "Linux x86-64 required")
    require(sys.version_info[:2] == (3, 12), "Use CPython 3.12")
    require(shutil.which("g++") and shutil.which("readelf"), "Install g++ and binutils")
    compiler = Path(shutil.which("g++")).resolve(strict=True)
    compiler_hash = sha256(compiler)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("TT_", "PJRT_", "PYTHON"))
                   and key not in {"CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH",
                                   "OBJC_INCLUDE_PATH", "LIBRARY_PATH", "COMPILER_PATH",
                                   "GCC_EXEC_PREFIX", "LD_PRELOAD", "LD_LIBRARY_PATH"}}
    output = args.output.resolve()
    require(not output.is_relative_to(ROOT.resolve()), "Use a fresh output directory outside the repository")
    require(not output.exists(), "Output directory already exists; no files overwritten")
    require(available_memory() >= 26 * GIB, "HOST build requires 26 GiB available memory")
    sdk = None
    if args.helpers_only:
        require(args.sdk_root is None and args.sdk_manifest is None and args.sdk_runtime_wheel is None
                and args.sdk_profile == "final", "--helpers-only does not consume SDK inputs")
    else:
        sdk = sdk_contract(args, pins, manifest, derivation)
        require(not output.is_relative_to(sdk[0]), "Do not build inside the sealed SDK")
    output.mkdir(parents=True, exist_ok=False)
    commands = {}
    if sdk:
        runtime = sdk[1]
        substitutions = {"native_source": str(native_root.resolve()), "runtime_root": str(runtime),
                         "runtime_library_rpath": "$ORIGIN", "output": str(output / "unified_native.so")}
        template = manifest["command"]
        require(template[0] == "g++", "Unexpected compiler template")
        native_command = [str(compiler), *(item.format_map(substitutions) for item in template[1:])]
        commands["unified_native.so"] = native_command
        flags = []
        for i, arg in enumerate(native_command[:-1]):
            if arg == "-I":
                flags.extend((arg, native_command[i + 1]))
        commands["metadata.so"] = [str(compiler), "-std=c++20", "-O2", "-fPIC", "-shared",
            "-Wno-unknown-pragmas", *flags, str(comp / "program_metadata.cpp"),
            str(runtime / "lib64/libTTMLIRRuntime.so"), "-ldl", "-Wl,-rpath,$ORIGIN",
            "-o", str(output / "metadata.so")]
    for name, filename, optimization in (
        ("source-creator-ports", "source_creator_ports.cpp", "-O1"),
        ("decoder_retained_ports", "decoder_retained_ports.cpp", "-O2"),
        ("literal_numeric_attributes", "literal_numeric_attributes.cpp", "-O2"),
    ):
        commands[name] = [str(compiler), "-std=c++20", optimization,
            "-I", str(includes["flatbuffers"]), "-I", str(includes["json"]),
            str(comp / "creators" / filename), "-o", str(output / name)]
    # The historical portable-host compiler wrapper appended this exact flag.
    # Apply it explicitly rather than relying on a development-local wrapper.
    extra_flags = pins["historical_host_compiler_wrapper"]["extra_flags"]
    require(extra_flags == ["-mtls-dialect=gnu"], "Unexpected historical compiler flags")
    path_flags = prefix_map_flags(args.path_layout, sdk, pins)
    commands = {name: [*command, *path_flags, *extra_flags] for name, command in commands.items()}
    artifacts = {name: compile_one(command, output / name, environment)
                 for name, command in commands.items()}
    source_contract()
    require(sha256(compiler) == compiler_hash, "Compiler changed during build")
    if sdk:
        sdk_contract(args, pins, manifest, derivation)
    receipt = {"status": "LOCAL_HOST_CANDIDATE_COMPILED_NOT_RELEASE_QUALIFIED",
               "source_manifest_sha256": pins["native_source_manifest_sha256"],
               "sdk_bundle_id": sdk_bundle_id(pins, args.sdk_profile) if sdk else None,
               "sdk_profile": args.sdk_profile if sdk else None,
               "compiler": {"sha256": compiler_hash,
                            "version": subprocess.check_output([str(compiler), "--version"],
                                                               text=True, env=environment).splitlines()[0]},
               "historical_compiler_matches": compiler_hash == pins["historical_compiler_sha256"],
               "compiler_extra_flags": extra_flags,
               "path_layout": args.path_layout,
               "compiler_path_map_flags": path_flags,
               "historical_wrapper_sha256": pins["historical_host_compiler_wrapper"]["sha256"],
               "artifacts": artifacts, "numerical_or_physical_acceptance": False,
               "published": False}
    with (output / "CANDIDATE_HOST_BUILD.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(f"Built {len(artifacts)} candidate HOST tools in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("check", "host"):
        command = sub.add_parser(action)
        command.add_argument("--sdk-root", type=Path)
        command.add_argument("--sdk-profile", choices=("final", "historical"), default="final",
                             help="Historical profile is for pre-relocation comparison only")
        inputs = command.add_mutually_exclusive_group()
        inputs.add_argument("--sdk-manifest", type=Path)
        inputs.add_argument("--sdk-runtime-wheel", type=Path,
                            help="Read the original manifest from the hash-pinned local runtime wheel")
        if action == "host":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--helpers-only", action="store_true")
            command.add_argument("--path-layout", choices=("local", "historical", "canonical"),
                                 default="local", help="Map embedded source paths for comparison or repeatability")
    args = parser.parse_args()
    try:
        contract = source_contract()
        pins, manifest, derivation = contract[:3]
        if args.action == "check":
            if (args.sdk_root is not None or args.sdk_manifest is not None
                    or args.sdk_runtime_wheel is not None or args.sdk_profile != "final"):
                sdk_contract(args, pins, manifest, derivation)
            else:
                print("SDK: NOT PROVIDED (source-only check)")
            historical_blockers(derivation)
        else:
            build_host(args, contract)
    except (ValueError, KeyError, OSError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Source build stopped: {error}\n")


if __name__ == "__main__":
    main()
