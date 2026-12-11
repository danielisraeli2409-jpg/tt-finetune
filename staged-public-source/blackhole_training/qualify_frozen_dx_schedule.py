#!/usr/bin/env python3
"""Find the shape-dependent exact frozen-base dX schedule on P150a."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from blackhole_training.qualify_native_qk_composed_attention_module import _comparison
from tt_finetune.kernels.tt_lang_frozen_linear_backward import (
    build_tt_lang_frozen_linear_backward_dx,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--input-features", type=int, required=True)
    parser.add_argument("--output-features", type=int, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument(
        "--mode", choices=("spill", "retain", "packer"), default="spill"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(48481)
    dy = torch.randn(
        (args.tokens, args.output_features),
        generator=generator, dtype=torch.bfloat16,
    )
    weight = torch.randn(
        (args.output_features, args.input_features),
        generator=generator, dtype=torch.bfloat16,
    )
    device = xm.xla_device()
    dy_d, weight_d = dy.to(device), weight.to(device)
    reference = dy_d @ weight_d
    torch_xla.sync(wait=True)
    reference_cpu = reference.cpu().clone()
    candidate = build_tt_lang_frozen_linear_backward_dx(
        tokens=args.tokens,
        input_features=args.input_features,
        output_features=args.output_features,
        reduction_tiles_per_phase=args.phase,
        retain_destination_across_reduction=args.mode == "retain",
        packer_l1_accumulate_across_reduction=args.mode == "packer",
    )(
        dy_d,
        weight_d,
        torch.full(
            (args.tokens, args.input_features), -31.0,
            dtype=torch.bfloat16, device=device,
        ),
    )
    torch_xla.sync(wait=True)
    comparison = _comparison(reference_cpu, candidate.cpu())
    result = {
        "schema": "tt-finetune-frozen-dx-schedule-v1",
        "geometry": {
            "tokens": args.tokens,
            "input_features": args.input_features,
            "output_features": args.output_features,
        },
        "phase": args.phase,
        "mode": args.mode,
        "comparison": comparison,
        "status": "accepted" if comparison["exact"] else "mismatch",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if comparison["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
