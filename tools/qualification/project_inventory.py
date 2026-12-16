"""Bind both archived inventories to a release without importing historical acceptance."""
import argparse
import json
from pathlib import Path
import re

from release_ledger import audit_pin, sha
from run_public_case import write


def read_pin(item):
    if audit_pin(item) != "VERIFIED":
        raise ValueError(f"Archived bytes unavailable or changed: {item['path']}")
    return json.loads(Path(item["path"]).read_bytes())


def cold_floor(row, admissions):
    floor = row.get("historical_cold_disk_floor_bytes")
    if floor is None:
        item = admissions[row["case"]]
        dispatch = read_pin(item["proof"])
        handoff = read_pin(item["handoff"])
        floor = item["minimum_free_bytes"]
        if not (item["status"] == "VERIFIED_EXISTING_CASE_DISK_ADMISSION"
                and row["case"] == item["case"] == dispatch["case"]
                and row["geometry"] == item["geometry"]
                and floor == dispatch["minimum_disk_available_bytes"]
                and floor == handoff["existing_cold_launcher_disk_floor_bytes"]
                and handoff["disk_floor_authority"] == item["proof"]
                and handoff["source_request"] == row["request"]
                and any(all(r.get(k) == row[k] for k in ("case", "geometry", "expected_updates"))
                        for r in handoff["sequence"])):
            raise ValueError(f"Unverified disk requirement for {row['case']}")
    if type(floor) is not int or floor <= 0:
        raise ValueError("Missing or invalid disk requirement")
    return floor


def weights(row):
    source = row["weights"]
    snapshot = Path(source["snapshot"])
    if snapshot.name != row["revision"]:
        raise ValueError("Frozen weight revision changed")
    declared = source.get("blob_sha256")
    pins = []
    for name, size in source["named_weights_bytes"].items():
        if Path(name).name != name or type(size) is not int or size <= 0:
            raise ValueError("Invalid checkpoint shard name or size")
        # The early inventory used pinned HF content-addressed links. Only accept
        # a complete LFS digest, and check the actual bytes again during staging.
        if declared is None:
            link = snapshot / name
            if not link.is_symlink() or link.resolve(strict=True).parent.name != "blobs":
                raise ValueError(f"Missing original LFS identity for {link}")
            digest = link.resolve().name
        else:
            digest = declared[name]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Missing weight pin for {name}")
        pins.append(dict(filename=name, sha256=digest, bytes=size))
    if not pins:
        raise ValueError("No frozen model weights")
    return pins


def project(ledger_path, manifest_path, admissions_path, out):
    ledger = json.loads(ledger_path.read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    if ledger["release"] != manifest["version"]:
        raise ValueError("Wrong target version")
    admissions = json.loads(admissions_path.read_bytes())
    entries = {r["case"]:r for r in ledger["rows"]}
    rows = {}
    for ref in ledger["inventories"]:
        data = read_pin(ref)
        functional = ref["population"] == "functional"
        for row in data["cases" if functional else "rows"]:
            case = row["case"]
            entry = entries[case]
            request = row["config" if functional else "request"]
            if (case in rows or ref["population"] != entry["population"] or entry["request"] != request
                    or any(row[k] != entry[k] for k in ("checkpoint", "revision", "geometry",
                                                       "dataset", "expected_updates"))):
                raise ValueError(f"Frozen request changed: {case}")
            if functional:
                projected = dict(row, request=request, weight_pins=weights(row),
                                 candidate_snapshot_path=row["weights"]["snapshot"],
                                 historical_cold_disk_floor_bytes=row["minimum_free_bytes"],
                                 expected_original_strategies=[], entry_point="SFTTrainer.from_yaml")
            else:
                projected = row.copy()
            projected["historical_cold_disk_floor_bytes"] = cold_floor(projected, admissions)
            rows[case] = projected
    if len(rows) != 105 or set(rows) != set(entries):
        raise ValueError("Not a complete projection")
    write(out, dict(distribution_version=manifest["version"], frozen_commit=manifest["canonical_commit"],
                    manifest_sha256=sha(manifest_path), admissions_sha256=sha(admissions_path),
                    inventories=ledger["inventories"], rows=list(rows.values())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger_path", "manifest_path", "admissions_path", "out"):
        ap.add_argument(key, type=Path)
    project(**vars(ap.parse_args()))
