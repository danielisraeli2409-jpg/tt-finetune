#!/usr/bin/env python3
"""Rebuild the two documented auxiliary ELF inputs, before release relocation.

The compiler-statistics interposer requires a separate source recovery.
This diagnostic never loads an ELF or changes the live runtime.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from runtime_resolver import sha256
from source_build import (ROOT, PACKAGE, RESOURCES, PATCH, checked_file, compile_one,
                          read_json, require, sdk_contract, source_contract)

EMBED = "_resources/sdk_repairs/embedding_backward_descriptor"
REBUILT = "37e034097ea7a165f8e2cf8ad1dc1ee2b530e2734e38ebc1260c947458033e31"
ORIGINAL = "d309b4cea6672ca0ac1db2b4b66e733e2bb53bd4556e8e558504f5a7c895d670"
META = "native_engine/resources/original-optimization"
META_CASE = "modular-compiled-training-20261028-001/public-program-metadata-001"


def remap(path, roots):
    source = Path(path)
    for old, new in roots:
        if source.is_relative_to(old):
            return new / source.relative_to(old)
    raise ValueError(f"Unmapped historical input: {path}")


def render(command, compiler, output, roots, exact_files=None):
    """Keep the historical loader strings, relocate only compiler input paths."""
    exact_files = exact_files or {}
    def mapped(value):
        return str(exact_files[value] if value in exact_files else remap(value, roots))
    args = [str(compiler)]
    i = 1
    output_seen = False
    while i < len(command):
        value = command[i]
        if value == "-o":
            require(not output_seen and i + 1 < len(command), "Invalid output argument")
            args.extend(["-o", str(output)])
            output_seen = True
            i += 2
            continue
        if value.startswith("/"):
            args.append(mapped(value))
        elif value.startswith("-Wl,--version-script="):
            args.append("-Wl,--version-script=" + mapped(value.split("=", 1)[1]))
        else:
            # Historical absolute RUNPATH and macro strings are retained only
            # inside the diagnostic pre-relocation ELF.
            args.append(value)
        i += 1
    require(output_seen, "Missing output argument")
    for old, new in roots:
        args.append(f"-ffile-prefix-map={new}={old}")
    for old, new in exact_files.items():
        args.append(f"-ffile-prefix-map={new}={old}")
    return args


def verify_headers(headers, roots):
    for name, digest in headers.items():
        old = Path(name)
        live = old if old.is_relative_to("/usr") else remap(old, roots)
        require(live.is_file() and sha256(live) == digest,
                f"Pinned compiler/header dependency missing or different: {name}")
    print(f"PASS: {len(headers)} embedding compiler/header/link inputs", flush=True)


def embedding(contract, runtime, compiler, output, environment):
    pins, _, derivation, *_ = contract
    base = PACKAGE / EMBED / REBUILT
    receipt_path = checked_file(base, "REPAIR_BUILD.rebuilt.json",
                                "850072597b6dad82316c20d015bdfda0c1d912b6866dc1c5767580598214172d")
    receipt = read_json(receipt_path)
    key = f"engine/tt_finetune/{EMBED}/{REBUILT}/embedding_bw_repair.so"
    change = derivation["rows"][key]
    require(receipt["dso"]["sha256"] == REBUILT == change["before"]
            and receipt["compiler"]["sha256"] == sha256(compiler)
            and receipt["all_actual_header_dependencies_pinned_before_and_after_build"] is True,
            "Embedding rebuild authority differs")
    historical = read_json(PATCH / "_resources/native_prebuilt/manifest.json")
    roots_record = historical["runtime_recipe"]["recorded_roots"]
    old_package = Path(roots_record["native_source"]).parents[2]
    old_runtime = Path(roots_record["runtime_root"])
    roots = [(old_package, PACKAGE.resolve()), (old_runtime, runtime.resolve())]
    for name, row in receipt["sources"].items():
        for folder in (ORIGINAL, REBUILT):
            checked_file(PACKAGE / EMBED / folder / "build-source", name, row["sha256"])
    for name, row in receipt["sdk_files"].items():
        checked_file(runtime, name, row["sha256"])
    headers = receipt["actual_header_dependency_sha256"]
    verify_headers(headers, roots)
    command = render(receipt["actual_command"], compiler, output, roots)
    result = compile_one(command, output, environment,
                         expected_paths=[str(old_runtime / "lib64")])
    verify_headers(headers, roots)
    for name, row in receipt["sources"].items():
        for folder in (ORIGINAL, REBUILT):
            checked_file(PACKAGE / EMBED / folder / "build-source", name, row["sha256"])
    result.update(expected_sha256=change["before"],
                  expected_release_sha256=change["after"],
                  exact=result["sha256"] == change["before"])
    return result


def public_metadata(contract, runtime, compiler, output, environment, *, cc1plus=None, crt_dir=None):
    pins, manifest, derivation, native_root, comp, _ = contract
    receipt = read_json(ROOT / META / "receipts" / META_CASE / "PROGRAM_METADATA_BUILD_001.json")
    key = f"engine/{META}/originals/{META_CASE}/public_program_metadata_001.so"
    change = derivation["rows"][key]
    require(receipt["helper"]["sha256"] == change["before"], "Metadata authority differs")
    old_source = Path(receipt["source"]["path"])
    live_source = checked_file(comp, "program_metadata.cpp", receipt["source"]["sha256"])
    old_runtime_file = Path(receipt["qualified_runtime"]["path"])
    checked_file(runtime, "lib64/libTTMLIRRuntime.so", receipt["qualified_runtime"]["sha256"])
    roots = [(Path(manifest["source_provenance_root"]), native_root.resolve()),
             (old_runtime_file.parents[1], runtime.resolve())]
    # GCC's STT_FILE symbol may retain the input basename even when a
    # prefix map restores the historical __FILE__ string. Compile identical
    # source bytes under the original filename in the private build directory.
    staged_source = output.parent / old_source.name
    require(not staged_source.exists() and not staged_source.is_symlink(),
            "Historical source basename already exists in output directory")
    with live_source.open("rb") as incoming, staged_source.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    require(sha256(staged_source) == receipt["source"]["sha256"], "Staged source differs")
    command = render(receipt["command"], compiler, output, roots,
                     {str(old_source): staged_source.resolve()})
    # The recovered source inventory stores generated FlatBuffer headers
    # separately from the old public-header include directory. Both roots
    # below are already used by the pinned Native runtime build command.
    generated = native_root / ("dense-performance-campaign-20261027-001/"
                               "runtime-workspace-repair-source-001/device-headers-002")
    for relative in ("include", "runtime/include"):
        directory = generated / relative
        require(directory.is_dir(), f"Missing generated-header root: {directory}")
        require(any(row["root"] == "native_source"
                    and row["path"].startswith(directory.relative_to(native_root).as_posix() + "/")
                    for row in manifest["files"]), "Generated headers lack source authority")
        command.extend(["-I", str(directory.resolve())])
    frontend_sha256 = None
    crt_hashes = {}
    if cc1plus is not None:
        # Diagnostic only: use a separately obtained frontend, never replace
        # the system compiler or edit ELF identity metadata after linking.
        frontend = cc1plus.resolve(strict=True)
        require(frontend.name == "cc1plus" and frontend.is_file()
                and os.access(frontend, os.X_OK)
                and set(frontend.parent.iterdir()) == {frontend},
                "Use a dedicated directory containing only the trusted cc1plus")
        frontend_sha256 = sha256(frontend)
        flag = "-B" + str(frontend.parent) + "/"
        selected = subprocess.check_output(
            [str(compiler), flag, "-print-prog-name=cc1plus"],
            text=True, env=environment).strip()
        require(Path(selected).resolve() == frontend, "GCC did not select the requested frontend")
        command.insert(1, flag)
        print("Isolated cc1plus SHA256:", frontend_sha256, flush=True)
    if crt_dir is not None:
        require(cc1plus is not None, "Historical CRT requires the isolated frontend")
        crt_root = crt_dir.resolve(strict=True)
        names = {"crtbeginS.o", "crtendS.o"}
        require(crt_root.is_dir() and {p.name for p in crt_root.iterdir()} == names,
                "CRT directory must contain only crtbeginS.o and crtendS.o")
        flag = "-B" + str(crt_root) + "/"
        for name in sorted(names):
            path = crt_root / name
            require(path.is_file() and not path.is_symlink(), f"Invalid CRT input: {name}")
            selected = subprocess.check_output(
                [str(compiler), flag, "-print-file-name=" + name],
                text=True, env=environment).strip()
            require(Path(selected).resolve() == path, f"GCC did not select the requested CRT: {name}")
            crt_hashes[name] = sha256(path)
            print(f"Isolated {name} SHA256: {crt_hashes[name]}", flush=True)
        command.insert(1, flag)
    result = compile_one(command, output, environment,
                         expected_paths=[str(old_runtime_file.parent)])
    if cc1plus is not None:
        require(sha256(frontend) == frontend_sha256, "Isolated frontend changed")
    if crt_dir is not None:
        require(all(sha256(crt_root / name) == digest for name, digest in crt_hashes.items()),
                "Isolated CRT inputs changed")
    result["isolated_cc1plus_sha256"] = frontend_sha256
    result["isolated_crt_sha256"] = crt_hashes
    checked_file(comp, "program_metadata.cpp", receipt["source"]["sha256"])
    require(sha256(staged_source) == receipt["source"]["sha256"], "Staged source changed")
    result.update(expected_sha256=change["before"],
                  expected_release_sha256=change["after"],
                  exact=result["sha256"] == change["before"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", type=Path, required=True)
    parser.add_argument("--sdk-runtime-wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--component", choices=("both", "metadata", "embedding"), default="both")
    parser.add_argument("--metadata-cc1plus", type=Path,
                        help="Trusted, isolated historical GCC frontend; diagnostic only")
    parser.add_argument("--metadata-crt-dir", type=Path,
                        help="Trusted historical shared-object CRT files; diagnostic only")
    args = parser.parse_args()
    if (args.metadata_cc1plus is not None or args.metadata_crt_dir is not None) and args.component != "metadata":
        parser.error("Historical compiler options require --component metadata")
    if args.metadata_crt_dir is not None and args.metadata_cc1plus is None:
        parser.error("--metadata-crt-dir requires --metadata-cc1plus")
    args.sdk_profile = "historical"
    args.sdk_manifest = None
    try:
        require(sys.platform == "linux" and os.uname().machine == "x86_64"
                and sys.version_info[:2] == (3, 12), "Linux x86-64 and CPython 3.12 required")
        contract = source_contract()
        pins, manifest, derivation = contract[:3]
        sdk, runtime = sdk_contract(args, pins, manifest, derivation)
        require(shutil.which("g++") and shutil.which("readelf"), "Missing compiler or readelf")
        compiler = Path(shutil.which("g++")).resolve(strict=True)
        require(sha256(compiler) == pins["historical_compiler_sha256"],
                "Real GCC differs from historical compiler")
        output = args.output.resolve()
        require(not output.exists() and not output.is_relative_to(ROOT.resolve())
                and not output.is_relative_to(sdk), "Use a new output directory outside checkout and SDK")
        environment = {k: v for k, v in os.environ.items()
                       if not k.startswith(("TT_", "PJRT_", "PYTHON"))
                       and k not in {"CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH",
                                     "OBJC_INCLUDE_PATH", "LIBRARY_PATH", "COMPILER_PATH",
                                     "GCC_EXEC_PREFIX", "LD_PRELOAD", "LD_LIBRARY_PATH"}}
        environment["LC_ALL"] = "C"
        output.mkdir(parents=True, exist_ok=False)
        results = {}
        components = (("metadata", "public_program_metadata_001.so", public_metadata),
                      ("embedding", "embedding_bw_repair.so", embedding))
        for component, name, build in components:
            if args.component not in ("both", component):
                continue
            try:
                if component == "metadata":
                    result = build(contract, runtime, compiler, output / name, environment,
                                   cc1plus=args.metadata_cc1plus, crt_dir=args.metadata_crt_dir)
                else:
                    result = build(contract, runtime, compiler, output / name, environment)
                results[name] = result
                print(f"{name}: {'EXACT' if result['exact'] else 'DIFFERENT'}", flush=True)
                print("  actual:", result["sha256"])
                print("  expected:", result["expected_sha256"])
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
                results[name] = {"exact": False, "error": str(error)}
                print(f"{name}: STOPPED: {error}", flush=True)
        source_contract()
        sdk_contract(args, pins, manifest, derivation)
        require(sha256(compiler) == pins["historical_compiler_sha256"],
                "Compiler changed during auxiliary builds")
        result = {"status": "AUXILIARY_PRE_RELOCATION_COMPARISON",
                  "artifacts": results, "compiler_statistics_source_recovery_pending": True,
                  "numerical_or_physical_acceptance": False, "published": False}
        (output / "AUXILIARY_BUILD.json").write_text(json.dumps(result, indent=2) + "\n")
        print("AUXILIARY PRE-RELOCATION EXACT:", sum(r["exact"] for r in results.values()), "/", len(results))
        print("COMPILER STATISTICS: separate source recovery required")
        print("OUTPUT:", output)
        return 0 if all(r["exact"] for r in results.values()) else 1
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Auxiliary build stopped: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
