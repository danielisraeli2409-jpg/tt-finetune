"""Preserve pinned requests without carrying over any past release verdicts."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def audit_pin(item):
    path = Path(item["path"])
    if not path.is_file():
        return "MISSING"
    return "VERIFIED" if sha(path) == item["sha256"] else "MISMATCH"


def initialize(roster, cohort, target):
    rows = []
    inventories = []
    gates = ("functional", "independent_numerical", "same_engine_regression",
             "performance", "physical", "lifecycle", "installed_release")
    for path, group, key, n, steps in [(roster,"qualification","rows",75,24),
                                       (cohort,"functional","cases",30,5)]:
        entries = json.loads(path.read_bytes())[key]
        if len(entries) != n:
            raise ValueError(f"Wrong number of cases in {path}")
        inventories.append(dict(path=str(path),sha256=sha(path),population=group))
        for row in entries:
            if row["expected_updates"] != steps:
                raise ValueError(f"Horizon mismatch for {row['case']}")
            request = row["config" if key=="cases" else "request"]
            entry = {k:row[k] for k in ("case","checkpoint","revision",
                                         "geometry","expected_updates","dataset")}
            entry.update(architecture=row.get("architecture"),population=group,request=request,
                         request_pin=audit_pin(request),data_pin=audit_pin(row["dataset"]),
                         historical_reference=row.get("reference"),
                         historical_performance_card=row.get("historical_performance_card"),
                         status=dict.fromkeys(gates,"OPEN"),attempts=[])
            rows.append(entry)
    if len({r["case"] for r in rows}) != len(rows):
        raise ValueError("Ambiguous case identities")
    with target.open("x") as out:
        json.dump(dict(release="0.3.1",frozen_candidate=None,
                       inventories=inventories,rows=rows,controls=[]),out,indent=2)
        out.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("roster","cohort","target"):
        ap.add_argument(arg,type=Path)
    initialize(**vars(ap.parse_args()))
