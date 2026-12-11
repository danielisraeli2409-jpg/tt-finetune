#!/usr/bin/env python3
"""Assign Qwen-medium packed AdamW liveness to one physical phase."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tt_finetune  # noqa: F401 - bootstrap bundled TT userspace
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.adamw_descriptor_bundle import (
    PHASE_ORDER,
    load_exact_adamw_descriptor_bundle,
)
from tt_finetune.kernels.tt_lang_adamw_descriptor_phase import (
    build_tt_lang_adamw_descriptor_phase,
)
from tt_finetune.kernels.tt_lang_adamw_descriptor_owner import (
    build_tt_lang_adamw_descriptor_owner,
)
from tt_finetune.kernels.tt_lang_packed_gradient_clip_owner import (
    build_tt_lang_packed_gradient_clip_owner,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=(*PHASE_ORDER, "owner", "clip_owner"))
    parser.add_argument(
        "--descriptor-bundle",
        type=Path,
        default=None,
        help="exact AdamW descriptor bundle (defaults to the Qwen 36-layer bundle)",
    )
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--hidden-features", type=int, default=2048)
    parser.add_argument("--intermediate-features", type=int, default=11008)
    parser.add_argument("--kv-features", type=int, default=256)
    parser.add_argument("--physical-rank", type=int, default=32)
    parser.add_argument(
        "--sequence-length",
        type=int,
        choices=(32, 128),
        default=32,
        help="physical resident sequence geometry used by the clipping plan",
    )
    parser.add_argument(
        "--nonzero-gradient",
        action="store_true",
        help="fill the packed gradient arena with ones instead of zeros",
    )
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    bundle_path = arguments.descriptor_bundle or (
        root / "generated/adamw_descriptors_qwen25_medium_36layer_exact_v1"
    )
    bundle = load_exact_adamw_descriptor_bundle(bundle_path)
    rows = bundle.rows
    pages = bundle.gradient_pages
    prefix = bundle.gradient_prefix_pages
    device = xm.xla_device()

    def z(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16):
        return torch.zeros(shape, dtype=dtype, device=device)

    state = z((3 * rows, 32))
    gradient = (
        torch.ones((prefix + pages, 32), dtype=torch.bfloat16, device=device)
        if arguments.nonzero_gradient else
        z((prefix + pages, 32))
    )
    moments = z((4 * rows, 32))
    denominator_raw = z((rows, 32), torch.float32)
    denominator = z((rows, 32), torch.float32)
    scalar_bf16 = z((32, 32))
    scalar_fp32 = z((32, 32), torch.float32)

    phase_arguments = {
        "moments": (state, gradient, scalar_bf16, moments),
        "denominator": (moments, scalar_fp32, scalar_fp32, denominator_raw),
        "epsilon": (denominator_raw, scalar_fp32, scalar_fp32, denominator),
        "parameter": (moments, denominator, scalar_bf16, state),
    }
    if arguments.phase in {"owner", "clip_owner"}:
        operation = build_tt_lang_adamw_descriptor_owner(
            descriptor_bundle=str(bundle_path)
        )
        adamw_gradient = gradient
        if arguments.phase == "clip_owner":
            clip = build_tt_lang_packed_gradient_clip_owner(
                layer_count=arguments.layers,
                sequence_length=arguments.sequence_length,
                hidden_features=arguments.hidden_features,
                intermediate_features=arguments.intermediate_features,
                kv_features=arguments.kv_features,
                physical_rank=arguments.physical_rank,
                grouped_norms=True,
            )
            norm_rows = clip.logical_gradient_tensors * 32
            print("QWEN_MEDIUM_GRADIENT_CLIP_CALL", flush=True)
            adamw_gradient = clip(
                gradient,
                torch.cat((
                    torch.ones((32, 32), dtype=torch.bfloat16),
                    torch.full((32, 32), 0.5, dtype=torch.bfloat16),
                )).to(device),
                z((norm_rows, 32)),
                z((norm_rows, 32)),
                torch.cat((
                    torch.full((32, 32), 1.0e-6, dtype=torch.bfloat16),
                    torch.ones((32, 32), dtype=torch.bfloat16),
                    torch.ones((32, 32), dtype=torch.bfloat16),
                )).to(device),
                z((32, 32)),
                z((prefix + pages, 32)),
            )
            torch_xla.sync(wait=True)
            print("QWEN_MEDIUM_GRADIENT_CLIP_DONE", flush=True)
        print("QWEN_MEDIUM_ADAMW_OWNER_CALL", flush=True)
        result = operation(
            state,
            adamw_gradient,
            scalar_bf16,
            scalar_fp32,
            scalar_fp32,
            moments,
            denominator_raw,
            state.clone(),
        )
        torch_xla.sync(wait=True)
        result[:1].detach().cpu()
        print(
            f"QWEN_MEDIUM_ADAMW_OWNER_DONE {tuple(result.shape)}", flush=True
        )
        return 0
    operation = build_tt_lang_adamw_descriptor_phase(
        descriptor_bundle=str(bundle_path), phase=arguments.phase
    )
    print(f"QWEN_MEDIUM_ADAMW_{arguments.phase.upper()}_CALL", flush=True)
    result = operation(*phase_arguments[arguments.phase])
    torch_xla.sync(wait=True)
    print(
        f"QWEN_MEDIUM_ADAMW_{arguments.phase.upper()}_DONE {tuple(result.shape)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
