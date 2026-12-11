#!/usr/bin/env python3
"""Replay auxiliary engine ELF relocation on exact rebuilt inputs.

The original wheel is a read-only comparison reference, never a binary source
for candidate output. No device access, installation, or publication.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile

from compare_host import links, sections
from replay_host_relocation import PATCH_TOOL_SHA256
from runtime_resolver import sha256
from source_build import ROOT, read_json, require, source_contract


def run_replay(args):
    _, _, derivation, *_ = source_contract()
    source = args.candidate.resolve(strict=True)
    output = args.output.resolve()
    require(not output.exists() and not output.is_relative_to(ROOT.resolve())
            and not output.is_relative_to(source.parent),
            "Use a fresh output directory outside the checkout and input directory")
    key, = [key for key in derivation["rows"]
            if key.startswith("engine/") and key.endswith("/" + source.name)
            and ("/sdk_repairs/" in key or "/public-program-metadata-001/" in key)]
    pin = derivation["rows"][key]
    require(sha256(source) == pin["before"], "Input is not the exact historical pre-relocation ELF")
    release = read_json(ROOT / "release_support/release-0.3-manifest.json")
    expected, = [row for row in release["wheels"] if row["name"].startswith("tt_finetune_engine-0.3-")]
    wheel = args.release_wheel.resolve(strict=True)
    require(wheel.name == expected["name"] and wheel.stat().st_size == expected["bytes"]
            and sha256(wheel) == expected["sha256"], "Frozen reference wheel identity differs")
    tool = args.patchelf.resolve(strict=True)
    require(sha256(tool) == PATCH_TOOL_SHA256, "Historical patchelf hash differs")
    require(subprocess.check_output([str(tool), "--version"], text=True).strip()
            == "patchelf 0.19.3", "Historical patchelf version differs")
    member = key.removeprefix("engine/")
    with tempfile.TemporaryDirectory(prefix="ttf-aux-reference-") as tmp, ZipFile(wheel) as archive:
        # Read the historical published reference solely for ELF comparison.
        reference = Path(tmp) / source.name
        candidates = [name for name in archive.namelist() if name == member or
                      re.fullmatch(r"[^/]+\.data/(?:purelib|platlib)/" + re.escape(member), name)]
        require(len(candidates) == 1, "Reference ELF is missing or ambiguous")
        with archive.open(candidates[0]) as incoming, reference.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        require(sha256(reference) == pin["after"], "Reference ELF differs from derivation")
        before, target = links(source), links(reference)
        old_needed = [v for k, v in before if k == "NEEDED"]
        target_needed = [v for k, v in target if k == "NEEDED"]
        require(len(old_needed) == len(target_needed), "Dependency roster differs")
        command = [str(tool)]
        for old, new in zip(old_needed, target_needed, strict=True):
            if old == new:
                continue
            require(".so" in old and re.fullmatch(
                re.escape(old.split(".so", 1)[0]) + r"-ttf-[0-9a-f]{20}\.so" +
                re.escape(old.split(".so", 1)[1]), new), "Unexpected private library rename")
            command += ["--replace-needed", old, new]
        require([v for k, v in before if k == "SONAME"] ==
                [v for k, v in target if k == "SONAME"], "Unexpected SONAME change")
        target_paths = [(k, v) for k, v in target if k in {"RPATH", "RUNPATH"}]
        require(len(target_paths) == 1 and target_paths[0][0] == "RUNPATH"
                and all(p == "$ORIGIN" or p.startswith("$ORIGIN/")
                        for p in target_paths[0][1].split(":")), "Unexpected final RUNPATH")
        command += ["--set-rpath", target_paths[0][1]]
        output.mkdir(parents=True, exist_ok=False)
        result = output / source.name
        shutil.copy2(source, result)
        command.append(str(result))
        subprocess.run(command, check=True, timeout=90)
        require(links(result) == target, "Final dynamic link contract differs")
        require(sections(source)[".text"] == sections(result)[".text"],
                "Relocation changed machine-code section")
        actual = sha256(result)
        exact = actual == pin["after"] and result.stat().st_size == reference.stat().st_size
        require(sha256(source) == pin["before"] and sha256(tool) == PATCH_TOOL_SHA256,
                "An input changed during replay")
        receipt = {"status": "AUXILIARY_RELOCATION_EXACT" if exact else "AUXILIARY_RELOCATION_DIFFERS",
                   "artifact": source.name, "before_sha256": pin["before"],
                   "sha256": actual, "expected_sha256": pin["after"],
                   "bytes": result.stat().st_size, "command": command, "exact": exact,
                   "numerical_or_physical_acceptance": False, "published": False}
        (output / "AUXILIARY_ELF_REPLAY.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"{source.name}: {'FINAL EXACT' if exact else 'DIFFERENT'}")
        print(" actual:  ", actual)
        print(" expected:", pin["after"])
        print(" OUTPUT:  ", output)
        return 0 if exact else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--release-wheel", type=Path, required=True)
    parser.add_argument("--patchelf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        return run_replay(args)
    except (ValueError, KeyError, OSError, BadZipFile, subprocess.SubprocessError) as error:
        parser.exit(1, f"Auxiliary relocation stopped: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
