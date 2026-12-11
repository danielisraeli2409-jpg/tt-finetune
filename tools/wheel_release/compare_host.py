#!/usr/bin/env python3
"""Read-only ELF comparison against the pinned pre-relocation HOST tools."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from runtime_resolver import sha256

INPUTS = Path(__file__).with_name("source-build-inputs.json")


def readelf(path, *args):
    return subprocess.check_output(["readelf", *args, str(path)], text=True)


def sections(path):
    data = path.read_bytes()
    result = {}
    pattern = (r"^\s*\[\s*\d+\]\s+(\.\S+)\s+(\S+)\s+"
               r"[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+")
    for line in readelf(path, "-SW").splitlines():
        match = re.match(pattern, line)
        if match:
            name, kind, offset, size = match.groups()
            offset, size = int(offset, 16), int(size, 16)
            if kind != "NOBITS" and offset + size > len(data):
                raise ValueError("Invalid ELF section extent")
            result[name] = (size, None if kind == "NOBITS" else
                            hashlib.sha256(data[offset:offset + size]).hexdigest())
    if ".text" not in result:
        raise ValueError("Missing ELF text section")
    return result


def symbols(path):
    imports, exports = set(), set()
    for line in readelf(path, "--dyn-syms", "--wide").splitlines():
        parts = line.split(None, 7)
        if len(parts) != 8 or not re.fullmatch(r"\d+:", parts[0]):
            continue
        name = re.sub(r"\s+\(\d+\)$", "", parts[7])
        symbol = (name, parts[3], parts[4], parts[5])
        (imports if parts[6] == "UND" else exports).add(symbol)
    return imports, exports


def links(path):
    return re.findall(r"\((NEEDED|SONAME|RPATH|RUNPATH)\).*\[(.*?)\]",
                      readelf(path, "-dW"))


def source_strings(path):
    # Diagnostic only: embedded path differences do not establish code equality.
    values = subprocess.check_output(["strings", "-a", str(path)], text=True,
                                     errors="replace").splitlines()
    return {line for line in values if any(s in line for s in (
        "staged-public-source/", "/native_runtime/source/",
        "/native_compiler/creators/", "/site-packages/pjrt_plugin_tt/",
    ))}


def verify(path, row):
    if (not path.is_file() or path.stat().st_size != row["bytes"]
            or sha256(path) != row["sha256"]):
        raise ValueError(f"File differs from its receipt: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads(INPUTS.read_text())
    reference = pins["pre_relocation_host_reference"]["files"]
    candidate = json.loads((args.candidate / "CANDIDATE_HOST_BUILD.json").read_text())
    if set(reference) != set(candidate["artifacts"]):
        raise ValueError("Incomplete HOST artifact roster")
    if candidate.get("compiler_extra_flags") != pins["historical_host_compiler_wrapper"]["extra_flags"]:
        raise ValueError("Candidate does not use the recorded historical compiler flags")
    print("REFERENCE: historical PORTABLE stage, before final ELF relocation")
    print("CANDIDATE SDK:", candidate.get("sdk_profile", "final"), candidate.get("sdk_bundle_id"))
    print("COMPILER FLAGS:", candidate["compiler_extra_flags"])
    print("PATH LAYOUT:", candidate.get("path_layout", "local"))
    print("PATH MAP FLAGS:", candidate.get("compiler_path_map_flags", []))
    totals = dict(binary=0, text=0, rodata=0, imports=0, exports=0, links=0)
    for name, row in reference.items():
        a, b = args.reference / name, args.candidate / name
        verify(a, row)
        verify(b, candidate["artifacts"][name])
        sa, sb = sections(a), sections(b)
        ia, ea = symbols(a)
        ib, eb = symbols(b)
        la, lb = links(a), links(b)
        tests = dict(binary=row["sha256"] == candidate["artifacts"][name]["sha256"],
                     text=sa[".text"] == sb[".text"],
                     rodata=".rodata" in sa and sa.get(".rodata") == sb.get(".rodata"),
                     imports=ia == ib, exports=ea == eb, links=la == lb)
        print(f"\n=== {name} ===")
        print(f"Size: {a.stat().st_size:,} -> {b.stat().st_size:,}")
        for key, value in tests.items():
            totals[key] += value
            print(f"{key.upper():8} {'EXACT' if value else 'DIFFERENT'}")
        print("Changed sections:", ", ".join(k for k in sorted(sa.keys() | sb.keys())
                                             if sa.get(k) != sb.get(k)) or "NONE")
        if ia != ib:
            print("Added imports:", sorted(ib - ia))
            print("Removed imports:", sorted(ia - ib))
        if la != lb:
            print("Original links:", la)
            print("Candidate links:", lb)
        pa, pb = source_strings(a), source_strings(b)
        for label, values in (("Original path strings", pa - pb),
                              ("Candidate path strings", pb - pa)):
            if values:
                print(label + ":")
                for value in sorted(values)[:6]:
                    print(" ", value[:500])
    print("\n=== SUMMARY ===")
    for key, value in totals.items():
        print(f"{key.upper():8} {value}/{len(reference)}")
    print("No binary execution or numerical qualification performed.")


if __name__ == "__main__":
    main()
