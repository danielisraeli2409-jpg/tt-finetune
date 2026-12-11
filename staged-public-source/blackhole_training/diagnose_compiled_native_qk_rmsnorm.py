#!/usr/bin/env python3
"""Reproduce the full-graph Dynamo embedding of native Q/K RMSNorm."""

from __future__ import annotations

import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm


class Module(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(128, dtype=torch.bfloat16), requires_grad=False
        )
        self.register_buffer(
            "bf16_seed", torch.zeros((32, 128), dtype=torch.bfloat16)
        )
        self.register_buffer(
            "fp32_seed", torch.zeros((32, 128), dtype=torch.float32)
        )
        self.register_buffer(
            "gradient", torch.zeros((256, 2048), dtype=torch.bfloat16)
        )

    def forward(self, values):
        return native_qk_rmsnorm(
            values,
            self.weight,
            epsilon=1e-6,
            bf16_seed=self.bf16_seed,
            fp32_seed=self.fp32_seed,
            token_major_heads=True,
            backward_output=self.gradient,
        )


def main() -> int:
    device = xm.xla_device()
    module = Module().to(device)
    values = torch.randn(
        (1, 256, 16, 128), dtype=torch.bfloat16, device=device
    ).requires_grad_(True)
    compiled = torch.compile(
        module,
        backend="tt",
        options={
            "tt_enable_torch_fx_fusion_pass": True,
            "tt_legacy_compile": True,
            "tt_use_aot_autograd": False,
            "enable_const_eval": True,
        },
    )
    output = compiled(values)
    gradient = torch.autograd.grad(output.sum(), values)[0]
    torch_xla.sync(wait=True)
    result = {
        "output_finite": bool(torch.isfinite(output.cpu()).all()),
        "gradient_finite": bool(torch.isfinite(gradient.cpu()).all()),
    }
    Path("/tmp/compiled_native_qk_rmsnorm.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
