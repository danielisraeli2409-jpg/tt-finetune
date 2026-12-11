#!/usr/bin/env python3
"""Focused silicon probe for the Q/K RMSNorm backward rstd checkpoint."""

from __future__ import annotations

import json

import tt_finetune
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.tt_lang_rmsnorm_forward import (
    build_tt_lang_rmsnorm_forward,
)


def main() -> int:
    generator = torch.Generator().manual_seed(29081)
    source = torch.randn(
        (32, 128), generator=generator, dtype=torch.bfloat16
    )
    gamma = torch.randn(
        (1, 128), generator=generator, dtype=torch.bfloat16
    )
    device = xm.xla_device()
    source_d = source.to(device)
    gamma_d = gamma.to(device)
    fp32_seed = torch.zeros((32, 128), dtype=torch.float32).to(device)
    expected_d = torch.rsqrt(
        source_d.float().pow(2.0).mean(dim=-1, keepdim=True) + 1.0e-6
    ).expand_as(source_d)
    operation = build_tt_lang_rmsnorm_forward(
        sequence_length=32,
        hidden_size=128,
        epsilon=1.0e-6,
        stage="backward_rstd_expanded_fp32",
    )
    actual_d = operation(
        source_d, gamma_d, fp32_seed, fp32_seed, fp32_seed
    )
    torch_xla.sync(wait=True)
    expected = expected_d.cpu()
    actual = actual_d.cpu()
    report = {
        "exact": torch.equal(expected, actual),
        "mismatches": int((expected != actual).sum()),
        "max_absolute_error": float((expected - actual).abs().max()),
        "expected_first": [float(v) for v in expected.reshape(-1)[:8]],
        "actual_first": [float(v) for v in actual.reshape(-1)[:8]],
        "expected_rows": [float(v) for v in expected[:, 0]],
        "actual_rows": [float(v) for v in actual[:, 0]],
    }
    print(json.dumps(report, indent=2))
    return 0 if report["exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
