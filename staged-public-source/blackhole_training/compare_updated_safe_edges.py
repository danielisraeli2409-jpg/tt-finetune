"""Compare hooked safe edges, retaining uninstrumented hashes as authority."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from blackhole_training.diagnose_updated_projection import comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("safe", "metrics", "reference", "native", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    safe = torch.load(args.safe, map_location="cpu", weights_only=False)["tensors"]
    native = torch.load(args.native, map_location="cpu", weights_only=False)
    measured = json.loads(args.metrics.read_text())["safe_evolving_audit"]
    reference = json.loads(args.reference.read_text())["safe_evolving_audit"]
    audit = []
    for candidate, expected in zip(measured, reference):
        result = {}
        for key in ("raw_gradients", "clipped_gradients", "parameters", "first_moment", "second_moment"):
            normalize = lambda state: {k.removeprefix("_orig_mod."): v for k,v in state.items()}
            a, b = normalize(candidate[key]), normalize(expected[key])
            result[key] = {"exact": a == b, "exact_count": sum(a.get(k) == v for k,v in b.items()), "expected_count": len(b)}
        audit.append(result)
    pairs = {
        "post_norm_input": (safe["post_norm.input"], native["inputs"]["x"]),
        "post_norm_output_gradient": (safe["post_norm.output_gradient"], native["inputs"]["dy"]),
        "o_projection_input": (safe["o_proj.input"], native["inputs"]["head"]),
        "o_projection_output_gradient": (safe["o_proj.output_gradient"], native["attention_dy"]),
    }
    result = {"diagnostic_only": True, "hooked_evolving_audit": audit,
              "edges": {k: comparison(a.reshape_as(b), b) for k,(a,b) in pairs.items()}}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
