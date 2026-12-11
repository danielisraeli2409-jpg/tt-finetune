#!/usr/bin/env python3
"""Try the frozen 0.3 HOST ELF relocation on verified rebuilt inputs.

Only copies in a new output directory are modified. No SDK rewrite, device
access, installation, upload, or numerical qualification is performed.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from compare_host import sections, links
from runtime_resolver import sha256
from source_build import ROOT, read_json, require, source_contract

PATCH_TOOL_SHA256 = "3acab15a88e5150b394a051fa573a0bc4faf354decfa8710c901bfa1a051ed56"
RENAMES = {
    "libTTMLIRRuntime.so": "libTTMLIRRuntime-ttf-3ab67115ae3ca5493e68.so",
    "libtt_metal.so": "libtt_metal-ttf-82ad475c51c81c4616a7.so",
    "_ttnncpp.so": "_ttnncpp-ttf-8a60824d526fcc24ab94.so",
    "libtt_stl.so": "libtt_stl-ttf-d7d08b3734e6c2a134b0.so",
}
RUNPATH = "$ORIGIN:$ORIGIN/../../../../sdk/site-packages/pjrt_plugin_tt/lib64"


def matches(path, row):
    return path.is_file() and not path.is_symlink() and (
        path.stat().st_size == row["bytes"] and sha256(path) == row["sha256"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--patchelf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        pins, _, derivation, *_ = source_contract()
        source = args.candidate.resolve(strict=True)
        output = args.output.resolve()
        require(not output.exists() and not output.is_relative_to(ROOT.resolve())
                and not output.is_relative_to(source), "Use a new output directory outside the checkout and candidate")
        receipt = read_json(source / "CANDIDATE_HOST_BUILD.json")
        reference = pins["pre_relocation_host_reference"]["files"]
        final = read_json(ROOT / "release_support/source-patch/tt_finetune/_resources/native_prebuilt/manifest.json")
        require(receipt["sdk_bundle_id"] == pins["old_builder_sdk_bundle_id"]
                and receipt["source_manifest_sha256"] == pins["native_source_manifest_sha256"]
                and receipt["path_layout"] == "historical"
                and receipt["compiler_extra_flags"] == pins["historical_host_compiler_wrapper"]["extra_flags"]
                and set(receipt["artifacts"]) == set(reference) == set(final["files"])
                and final["sdk_bundle_id"] == pins["final_sdk_bundle_id"],
                "Not the verified historical source-build profile")
        for name, row in reference.items():
            path = source / name
            require(matches(path, row) and matches(path, receipt["artifacts"][name]),
                    f"Rebuilt input not bit-exact: {name}")
            key = "engine/tt_finetune/_resources/native_prebuilt/" + name
            change = derivation["rows"].get(key)
            if name.endswith(".so"):
                require(change and change["before"] == row["sha256"]
                        and change["after"] == final["files"][name]["sha256"],
                        f"Relocation authority differs: {name}")
            else:
                require(change is None and row == final["files"][name],
                        f"Unchanged helper authority differs: {name}")
        tool = args.patchelf.resolve(strict=True)
        require(sha256(tool) == PATCH_TOOL_SHA256, "Original patchelf executable hash differs")
        require(subprocess.check_output([str(tool), "--version"], text=True).strip()
                == "patchelf 0.19.3", "Original patchelf version differs")
        output.mkdir(parents=True, exist_ok=False)
        results = {}
        for name in reference:
            before = source / name
            after = output / name
            shutil.copy2(before, after)
            command = []
            if name.endswith(".so"):
                old = links(before)
                needed = [value for kind, value in old if kind == "NEEDED"]
                changes = {n: RENAMES[n] for n in needed if n in RENAMES}
                expected = {"libTTMLIRRuntime.so"} if name == "metadata.so" else set(RENAMES)
                require(set(changes) == expected, f"Unexpected original dependencies: {name}")
                require([v for k, v in old if k in {"RPATH", "RUNPATH"}] == ["$ORIGIN"],
                        f"Unexpected original RUNPATH: {name}")
                command = [str(tool)]
                for old_name, new_name in changes.items():
                    command.extend(["--replace-needed", old_name, new_name])
                command.extend(["--set-rpath", RUNPATH, str(after)])
                subprocess.run(command, check=True, timeout=90)
                new = links(after)
                require([v for k, v in new if k == "NEEDED"]
                        == [changes.get(n, n) for n in needed]
                        and [v for k, v in new if k in {"RPATH", "RUNPATH"}] == [RUNPATH],
                        f"Relocated dependencies differ: {name}")
                require(sections(before)[".text"] == sections(after)[".text"],
                        f"Relocation changed .text: {name}")
            exact = matches(after, final["files"][name])
            results[name] = {"bytes": after.stat().st_size, "sha256": sha256(after),
                             "expected_sha256": final["files"][name]["sha256"],
                             "exact": exact, "command": command}
            print(f"{name}: {'EXACT' if exact else 'DIFFERENT'} "
                  f"({after.stat().st_size:,} bytes)", flush=True)
            if not exact:
                print("  actual:  ", results[name]["sha256"])
                print("  expected:", results[name]["expected_sha256"])
        require(sha256(tool) == PATCH_TOOL_SHA256, "Patchelf changed during replay")
        require(all(matches(source / name, row) for name, row in reference.items()),
                "Rebuilt inputs changed during replay")
        count = sum(r["exact"] for r in results.values())
        result = {"status": "HOST_ELF_REPLAY_EXACT" if count == len(reference) else "HOST_ELF_REPLAY_DIFFERS",
                  "sdk_bundle_id": pins["final_sdk_bundle_id"], "exact": count,
                  "artifacts": results, "numerical_or_physical_acceptance": False,
                  "published": False}
        (output / "HOST_ELF_REPLAY.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"FINAL RELEASE HOST BINARIES: {count}/{len(reference)} EXACT")
        print(f"OUTPUT: {output}")
        return 0 if count == len(reference) else 1
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"HOST ELF replay stopped: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
