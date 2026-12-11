#!/usr/bin/env python3
"""Restore only the original, published historical provenance JSON files.

The frozen engine wheel is verified against the release manifest. No new
qualification evidence is generated and no executable/source is extracted.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from rebuild_frozen_release import PROVENANCE_ONLY, identity, payload_name, record_rows
from source_build import ROOT, checked_file, read_json, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-wheelhouse", required=True,
                        type=lambda p: Path(p).expanduser().resolve())
    args = parser.parse_args()
    frozen = read_json(ROOT / "release_support/release-0.3-manifest.json")
    expected, = [r for r in frozen["wheels"]
                 if r["name"].startswith("tt_finetune_engine-0.3-")]
    wheel = checked_file(args.reference_wheelhouse, expected["name"],
                         expected["sha256"], expected["bytes"])
    root = ROOT / "release_support/source-patch"
    with ZipFile(wheel) as archive:
        _, rows = record_rows(archive)
        recovered = {}
        for relative in sorted(PROVENANCE_ONLY):
            member, = [n for n in rows if payload_name(n) == relative]
            value = archive.read(member)
            require(identity(value) == rows[member], "Receipt identity differs: " + relative)
            require(isinstance(json.loads(value), dict), "Expected a JSON receipt: " + relative)
            dest = root / relative
            require(dest.resolve().is_relative_to(root.resolve()) and not dest.is_symlink(),
                    "Receipt path escapes checkout")
            if dest.exists():
                require(dest.is_file() and dest.read_bytes() == value,
                        "Existing receipt differs; refusing to overwrite: " + relative)
            recovered[dest] = value
        for dest, value in recovered.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with dest.open("xb") as stream:
                    stream.write(value)
            require(identity(dest) == identity(value), "Restored receipt differs")
            print("RESTORED ORIGINAL RECEIPT:", dest.relative_to(ROOT), identity(value)[0])
    print("PASS: historical receipts recovered without changing acceptance claims")


if __name__ == "__main__":
    main()
