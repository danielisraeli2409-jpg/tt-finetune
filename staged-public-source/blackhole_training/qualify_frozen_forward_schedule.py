#!/usr/bin/env python3
"""Find the shape-dependent exact frozen-base forward schedule on P150a."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm

from blackhole_training.qualify_native_qk_composed_attention_module import (
    _comparison,
)
from tt_finetune.kernels.tt_lang_frozen_linear_lora import (
    build_tt_lang_frozen_linear_lora_forward_prototype,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--input-features", type=int, required=True)
    parser.add_argument("--output-features", type=int, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        value <= 0 or value % 32
        for value in (
            args.tokens, args.input_features, args.output_features,
        )
    ):
        parser.error("all dimensions must be positive tile multiples")

    generator = torch.Generator().manual_seed(48482)
    x = torch.randn(
        (args.tokens, args.input_features),
        generator=generator,
        dtype=torch.bfloat16,
    )
    weight = torch.randn(
        (args.output_features, args.input_features),
        generator=generator,
        dtype=torch.bfloat16,
    )
    device = xm.xla_device()
    x_d = x.to(device)
    weight_d = weight.to(device)
    reference = F.linear(x_d, weight_d)
    torch_xla.sync(wait=True)
    reference_cpu = reference.cpu().clone()

    operation = build_tt_lang_frozen_linear_lora_forward_prototype(
        scale=2.0,
        tokens=args.tokens,
        input_features=args.input_features,
        output_features=args.output_features,
        physical_rank=32,
        n_tiles_per_block=1,
        base_k_tiles_per_phase=args.phase,
        base_partial_fp32=True,
        math_approx_mode=False,
        exact_reduction=True,
    )
    candidate_arena = operation(
        x_d,
        weight_d.transpose(0, 1).contiguous(),
        torch.zeros(
            (32, args.input_features), dtype=torch.bfloat16, device=device,
        ),
        torch.zeros(
            (args.output_features, 32), dtype=torch.bfloat16, device=device,
        ),
        torch.zeros(
            (args.tokens, args.output_features + 32),
            dtype=torch.bfloat16,
            device=device,
        ),
    )
    candidate = candidate_arena[:, : args.output_features]
    torch_xla.sync(wait=True)
    comparison = _comparison(reference_cpu, candidate.cpu())
    result = {
        "schema": "tt-finetune-frozen-forward-schedule-v1",
        "geometry": {
            "tokens": args.tokens,
            "input_features": args.input_features,
            "output_features": args.output_features,
        },
        "phase": args.phase,
        "comparison": comparison,
        "status": "accepted" if comparison["exact"] else "mismatch",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if comparison["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
