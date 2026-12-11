"""Compare complete evolving audit sets without accepting a whole model family."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare(reference: dict, candidate: dict, *, reference_audit_key="safe_evolving_audit") -> dict:
    if reference_audit_key not in ("safe_evolving_audit", "reference_evolving_audit"):
        raise ValueError("unknown reference audit contract")
    expected = reference.get(reference_audit_key, [])
    actual = candidate.get("resident_evolving_audit", [])
    fields = ("raw_gradients", "clipped_gradients", "parameters", "first_moment", "second_moment")
    steps = []
    for before, after in zip(expected, actual):
        row = {"step": before["step"], "step_identity_exact": before["step"] == after["step"],
               "loss_exact": before["loss"] == after["loss"],
               "reference_loss": before["loss_value"], "candidate_loss": after["loss_value"]}
        for field in fields:
            def normalize(values):
                result = {key.removeprefix("_orig_mod."): value for key, value in values.items()}
                if len(result) != len(values):
                    raise ValueError("Ambiguous normalized audit names")
                return result
            wanted, found = normalize(before[field]), normalize(after[field])
            row[field] = {"exact_count": sum(found.get(k) == v for k, v in wanted.items()),
                          "expected_count": len(wanted), "actual_count": len(found),
                          "exact": bool(wanted) and wanted == found}
        row["all_exact"] = row["step_identity_exact"] and row["loss_exact"] and all(row[f]["exact"] for f in fields)
        steps.append(row)
    return {"scope": "evolving audited tensor equality only; not family or performance acceptance",
            "reference_steps": len(expected), "candidate_steps": len(actual),
            "all_compared_steps_exact": bool(steps) and all(row["all_exact"] for row in steps),
            "complete_audit_match": bool(steps) and len(expected) == len(actual) and all(row["all_exact"] for row in steps),
            "reference_executor": reference.get("execution", {}).get("actual_executor"),
            "candidate_executor": candidate.get("execution", {}).get("actual_executor"),
            "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["complete_audit_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
