"""Verify an integrated derivative capture uses the established evolving operands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from blackhole_training.diagnose_updated_projection import comparison, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "operands", "derivative", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    capture, operands, derivative = (
        torch.load(path, map_location="cpu", weights_only=False)
        for path in (args.capture, args.operands, args.derivative)
    )
    invocation = capture["backward_invocation"]
    if invocation != operands["backward_invocation"] or invocation < 2:
        raise ValueError("captures must represent the same evolving backward invocation")
    if capture["segment"] != operands["segment"]:
        raise ValueError("captures belong to different partitions")
    previous = json.loads(args.reference.read_text())["safe_evolving_audit"][invocation - 2]
    expected = {k.removeprefix("_orig_mod."): v for k, v in previous["parameters"].items()}
    actual = capture["forward"]["parameters"]
    state_exact = set(actual) == set(operands["forward"]["parameters"]) and all(
        digest(value) == expected[name] for name, value in actual.items()
    )
    report = {
        "diagnostic_only": True,
        "capture_stage": capture.get("capture_stage"),
        "invocation": invocation,
        "segment": capture["segment"],
        "parameter_count": len(actual),
        "parameters_exact": state_exact,
        "incoming_gradient": comparison(capture["incoming_gradient"], operands["incoming_gradient"]),
        "forward_arenas": [{"raw_bytes_exact": digest(a) == digest(b)} for a, b in zip(
            capture["forward"]["arenas"], operands["forward"]["arenas"], strict=True)],
        "integrated_mlp_dx": comparison(capture["returned_gradient"].reshape_as(derivative["reference"]),
                                        derivative["reference"]),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    # Captures contain scratch/padding, so whole-arena differences are reported
    # but cannot alone invalidate logical operands or establish their equality.
    return 0 if state_exact and report["incoming_gradient"]["exact"] and report["integrated_mlp_dx"]["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
