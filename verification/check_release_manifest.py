#!/usr/bin/env python3
"""Verify frozen release metadata. No wheel downloads or installations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "danielisraeli2409-jpg/tt-finetune"
VERSION = "0.3"
EXPECTED = {
    "tt_finetune", "tt_finetune_core", "tt_finetune_data",
    "tt_finetune_engine", "tt_finetune_kernels", "tt_finetune_runtime",
    *(f"tt_finetune_runtime_payload_{i:03d}" for i in range(1, 7)),
}
TORCH = ("torch @ https://download.pytorch.org/whl/cpu/"
         "torch-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(url):
    request = Request(url, headers={"User-Agent": "TT-Finetune-release-audit",
                                    "Accept": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def local_manifest():
    manifest = json.loads((ROOT / "release_support/release-0.3-manifest.json").read_text())
    require(manifest["version"] == VERSION, "manifest version changed")
    require(isinstance(manifest["redistribution_clearance"], bool), "missing clearance status")
    rows = manifest["wheels"]
    require(len(rows) == 12, "expected 12 wheels")
    names = {}
    for row in rows:
        name = row["name"]
        require(re.fullmatch(r"[a-z0-9_]+-0\.3-(?:py3-none-any|cp312-cp312-manylinux_2_39_x86_64)\.whl", name),
                f"unexpected wheel name: {name}")
        require(name not in names, f"duplicate wheel: {name}")
        require(re.fullmatch(r"[0-9a-f]{64}", row["sha256"]), f"invalid SHA-256: {name}")
        require(type(row["bytes"]) is int and 0 < row["bytes"] < 100_000_000,
                f"invalid release size: {name}")
        names[name] = row
    require({name.split("-", 1)[0] for name in names} == EXPECTED, "component roster differs")

    requirements = (ROOT / "requirements-github-0.3.txt").read_text().splitlines()
    entries = [line.strip() for line in requirements if line.strip() and not line.lstrip().startswith("#")]
    require(entries.count(TORCH) == 1, "CPU PyTorch pin differs")
    require(entries.count("--only-binary=:all:") == 1, "missing binary-only policy")
    links = {}
    for entry in entries:
        if entry in {TORCH, "--only-binary=:all:"}:
            continue
        url = urlsplit(entry)
        prefix = f"/{REPOSITORY}/releases/download/v{VERSION}/"
        require(url.scheme == "https" and url.netloc == "github.com"
                and url.path.startswith(prefix) and not url.query, f"unexpected requirement: {entry}")
        name = url.path[len(prefix):]
        require(name in names and name not in links, f"unknown or duplicate wheel: {name}")
        links[name] = url.fragment
    require(links == {name: "sha256=" + row["sha256"] for name, row in names.items()},
            "requirements and manifest hashes differ")
    print(f"PASS: {len(names)} local wheel identities; {sum(r['bytes'] for r in rows):,} bytes")
    print(f"Recorded redistribution clearance: {manifest['redistribution_clearance']}")
    return names


def check_github(names):
    release = read_json(f"https://api.github.com/repos/{REPOSITORY}/releases/tags/v{VERSION}")
    require(not release["draft"] and release["tag_name"] == f"v{VERSION}", "release not public or wrong tag")
    assets = {a["name"]: a for a in release["assets"] if a["name"].endswith(".whl")}
    require(set(assets) == set(names), "GitHub wheel roster differs")
    for name, row in names.items():
        a = assets[name]
        require(a["state"] == "uploaded" and a["size"] == row["bytes"]
                and a.get("digest") == "sha256:" + row["sha256"], f"asset metadata mismatch: {name}")
    print("PASS: all 12 GitHub wheel asset sizes and SHA-256 metadata")


def check_pypi(names):
    passed = 0
    for name, row in sorted(names.items()):
        project = name.split("-", 1)[0].replace("_", "-")
        try:
            data = read_json(f"https://pypi.org/pypi/{project}/{VERSION}/json")
        except HTTPError as error:
            print(f"{'MISSING' if error.code == 404 else 'UNVERIFIED'}: {project} (HTTP {error.code})")
            continue
        except (URLError, TimeoutError, OSError, ValueError) as error:
            print(f"UNVERIFIED: {project} ({error})")
            continue
        matches = [a for a in data.get("urls", []) if a.get("filename") == name]
        if (len(matches) == 1 and not matches[0].get("yanked")
                and matches[0].get("size") == row["bytes"]
                and matches[0].get("digests", {}).get("sha256") == row["sha256"]):
            print(f"PASS: {project}")
            passed += 1
        else:
            print(f"MISSING, YANKED OR MISMATCHED: {project} / {name}")
    print(f"PyPI: {passed}/{len(names)} verified")
    require(passed == len(names), "PyPI publication incomplete or unverified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github", action="store_true", help="query GitHub release metadata")
    parser.add_argument("--pypi", action="store_true", help="query PyPI release metadata")
    args = parser.parse_args()
    try:
        names = local_manifest()
        if args.github:
            check_github(names)
        if args.pypi:
            check_pypi(names)
    except (KeyError, ValueError, OSError, URLError) as error:
        parser.exit(1, f"Release audit failed: {error}\n")


if __name__ == "__main__":
    main()
