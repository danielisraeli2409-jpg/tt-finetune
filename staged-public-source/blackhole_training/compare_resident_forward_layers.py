"""Compare captured safe layer outputs with native parity checkpoint arenas."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def tiled_pages(matrix: torch.Tensor) -> torch.Tensor:
    rows, columns = matrix.shape
    return matrix.reshape(rows // 32, 32, columns // 32, 32).permute(
        0, 2, 1, 3
    ).reshape(-1, 32, 32)


def decode_matrix(pages: torch.Tensor, *, offset: int, rows: int, columns: int) -> torch.Tensor:
    count = rows // 32 * (columns // 32)
    return pages[offset:offset + count].reshape(
        rows // 32, columns // 32, 32, 32
    ).permute(0, 2, 1, 3).reshape(rows, columns)


def compare(safe: dict, native: dict) -> dict:
    rows, columns = native["checkpoint_hidden"].shape[-2:]
    results = []
    global_layer = 0
    for segment in native["segments"]:
        arenas = [tiled_pages(arena) for arena in segment["arenas"]]
        for layer in range(segment["layers"]):
            region = segment["layout"]["layer_output"]
            offset = (layer // 2) * segment["layer_allocated_pages"] + region["page_offset"]
            actual = decode_matrix(arenas[layer % 2], offset=offset, rows=rows, columns=columns)
            reference = safe["boundaries"][f"layer{global_layer}_output"].reshape_as(actual)
            results.append({
                "layer": global_layer,
                "exact": torch.equal(actual, reference),
                "finite": bool(actual.isfinite().all()),
                "max_abs_difference": float((actual.float() - reference.float()).abs().max()),
                "different_elements": int((actual != reference).sum()),
            })
            global_layer += 1
    result = {
        "diagnostic_only": True,
        "layer_count": len(results),
        "exact_layer_count": sum(item["exact"] for item in results),
        "first_divergence": next((r["layer"] for r in results if not r["exact"]), None),
        "layers": results,
    }
    if "preceding_evolving_audit" in safe and "preceding_evolving_audit" in native:
        from blackhole_training.compare_safe_native_evolving import compare as compare_audit

        preceding = compare_audit(
            {"safe_evolving_audit": safe["preceding_evolving_audit"]},
            {"resident_evolving_audit": native["preceding_evolving_audit"]},
        )
        expected_steps = int(native["step"]) - 1
        result["preceding_state"] = {
            "expected_steps": expected_steps,
            "reference_steps": preceding["reference_steps"],
            "candidate_steps": preceding["candidate_steps"],
            "exact": (
                safe["step"] == native["step"]
                and preceding["reference_steps"] == expected_steps
                and preceding["candidate_steps"] == expected_steps
                and (expected_steps == 0 or preceding["complete_audit_match"])
            ),
        }
    # Optional state evidence is captured after the same completed update.
    # Never let matching activations hide a stale/missing parameter tensor.
    if "trainable_parameters" in safe and "consumed_parameter_hashes" in native:
        expected = {
            name.removeprefix("_orig_mod."): hashlib.sha256(
                value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            for name, value in safe["trainable_parameters"].items()
        }
        actual = {
            name.removeprefix("_orig_mod."): value
            for name, value in native["consumed_parameter_hashes"].items()
        }
        result["consumed_parameters"] = {
            "exact": expected == actual,
            "reference_count": len(expected), "native_count": len(actual),
            "exact_count": sum(actual.get(name) == value for name, value in expected.items()),
            "missing": sorted(expected.keys() - actual.keys()),
            "unexpected": sorted(actual.keys() - expected.keys()),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--safe", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(
        torch.load(args.safe, map_location="cpu", weights_only=False),
        torch.load(args.native, map_location="cpu", weights_only=False),
    )
    encoded = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n")
    print(encoded)
    return 0 if (result["first_divergence"] is None
                 and result.get("consumed_parameters", {}).get("exact", True)
                 and result.get("preceding_state", {}).get("exact", True)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
