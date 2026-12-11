#!/usr/bin/env python3
"""Run the Qwen-medium full-layer backward owner without loading a model.

This diagnostic keeps the exact production operation and tensor geometry but
replaces semantic inputs with zero-filled tensors.  It is intentionally a
liveness/reuse probe: avoiding the 3B checkpoint load and hundreds of generic
weight-tilize operations makes CB/semaphore failures in the composed owner
observable directly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tt_finetune  # noqa: F401 - bootstrap the bundled TT runtime
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.tt_lang_output_attention_resident_backward import (
    build_tt_lang_output_attention_resident_backward,
    full_attention_backward_arena_shape,
    output_attention_arena_shape,
)
from tt_finetune.kernels.tt_lang_resident_layer_autograd_owner import (
    build_tt_lang_resident_layer_autograd_owner,
)
from tt_finetune.kernels.tt_lang_resident_layer_autograd_split_owner import (
    build_tt_lang_resident_layer_autograd_split_owner,
)
from tt_finetune.kernels.adamw_descriptor_bundle import (
    load_exact_adamw_descriptor_bundle,
)
from tt_finetune.kernels.tt_lang_adamw_descriptor_owner import (
    build_tt_lang_adamw_descriptor_owner,
)
from tt_finetune.kernels.tt_lang_owner_aligned_copy import (
    build_tt_lang_owner_aligned_copy,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split-mlp-owner",
        action="store_true",
        help="run the split owner's one-program MLP publication path",
    )
    parser.add_argument(
        "--geometry", choices=("small", "medium"), default="medium",
        help="select one qualified Qwen tensor geometry for the owner probe",
    )
    parser.add_argument("--lora-scale", type=float, default=2.0)
    parser.add_argument(
        "--epoch-prefix",
        action="store_true",
        help="prepend the composed schedule's scrub and all-worker barrier",
    )
    parser.add_argument(
        "--adamw-after",
        action="store_true",
        help="run the production packed AdamW owner after the MLP diagnostic",
    )
    parser.add_argument(
        "--copy-after",
        action="store_true",
        help="run a two-CB owner-aligned copy after the MLP diagnostic",
    )
    parser.add_argument(
        "--materialize-owner",
        action="store_true",
        help="force the MLP result through the PJRT device-to-host boundary",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        choices=(1, 2),
        default=2,
        help="number of MLP-owner invocations before the optional AdamW owner",
    )
    parser.add_argument(
        "--distinct-repeat-storage",
        action="store_true",
        help=(
            "invoke the same compiled owner with a second complete set of "
            "device buffers, matching segmented cross-layer reuse"
        ),
    )
    parser.add_argument(
        "--chain-repeat-dx",
        action="store_true",
        help=(
            "feed the first invocation's published dX to the next owner's "
            "dY input, matching reverse segmented execution"
        ),
    )
    parser.add_argument(
        "--attention-stage",
        default="mlp_dx",
        choices=(
            "mlp_dx", "post_extract", "post_residual", "post_rstd",
            "post_backward", "input_norm", "attention_input", "attention",
            "direct_attention", "attention_dram", "attention_dy_internal",
            "attention_dy_post_direct", "attention_dy_copy",
            "attention_hidden_internal", "input_backward", "full",
            "raw_attention_core", "raw_attention_handoff",
        ),
        help="resident layer boundary to execute after the MLP owner",
    )
    cli = parser.parse_args()
    sequence, rank = 128, 32
    if cli.geometry == "small":
        hidden, intermediate = 896, 4864
        kv, query_heads, kv_heads, head_dim = 128, 14, 2, 64
        source_name = "qwen_resident_layer_backward_sequence_v12"
        descriptor_name = "adamw_descriptors_qwen_24layer_exact_v1"
    else:
        hidden, intermediate = 2048, 11008
        kv, query_heads, kv_heads, head_dim = 256, 16, 2, 128
        source_name = "qwen25_medium_resident_layer_backward_sequence_v1"
        descriptor_name = "adamw_descriptors_qwen25_medium_36layer_exact_v1"
    device = xm.xla_device()

    def z(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16):
        return torch.zeros(shape, dtype=dtype, device=device)

    attention_arena = full_attention_backward_arena_shape(
        tokens=sequence,
        hidden_features=hidden,
        kv_features=kv,
    )
    repository_root = Path(__file__).resolve().parents[1]
    source_path = repository_root / "generated" / source_name
    if not source_path.exists():
        source_path = (
            repository_root / "tt_finetune" / "_resident_bundles"
            / source_name
        )
    source_bundle = str(source_path)
    raw_attention = cli.attention_stage.startswith("raw_attention_")
    operation = (
        build_tt_lang_output_attention_resident_backward(
            sequence_length=sequence,
            hidden_features=hidden,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            physical_rank=rank,
            lora_scale=cli.lora_scale,
            attention_scale=head_dim ** -0.5,
            resident_qkv_handoff=(
                cli.attention_stage == "raw_attention_handoff"
            ),
        )
        if raw_attention else (
        build_tt_lang_resident_layer_autograd_split_owner(
            source_bundle=source_bundle,
            sequence_length=sequence,
            hidden_features=hidden,
            intermediate_features=intermediate,
            kv_features=kv,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            physical_rank=rank,
            lora_scale=cli.lora_scale,
            attention_scale=head_dim ** -0.5,
            rmsnorm_epsilon=1.0e-6,
            debug_stop_after_mlp=True,
            diagnostic_epoch_prefix=cli.epoch_prefix,
        ) if cli.split_mlp_owner else build_tt_lang_resident_layer_autograd_owner(
        source_bundle=source_bundle,
        sequence_length=sequence,
        hidden_features=hidden,
        intermediate_features=intermediate,
        kv_features=kv,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        physical_rank=rank,
        lora_scale=cli.lora_scale,
        attention_scale=head_dim ** -0.5,
        rmsnorm_epsilon=1.0e-6,
        debug_attention_stop_after=(
            None if cli.attention_stage == "full" else cli.attention_stage
        ),
        pre_rms_copy=False,
        ))
    )

    arguments = (
        z((sequence, hidden)),                 # output dY
        z((sequence, hidden)),                 # saved hidden
        z((32, hidden)), z((32, hidden)),      # RMS weights
        z((sequence, hidden), torch.float32),
        z((sequence, hidden), torch.float32),
        z((sequence, hidden)),
        z((hidden, hidden)), z((hidden, rank)), z((rank, hidden)),
        z((sequence, head_dim)), z((sequence, head_dim)),
        z((hidden, hidden)), z((hidden, rank)), z((rank, hidden)),
        z((kv, hidden)), z((kv, rank)), z((rank, hidden)),
        z((kv, hidden)), z((kv, rank)), z((rank, hidden)),
        z((hidden, intermediate)), z((hidden, rank)), z((rank, intermediate)),
        z((intermediate, hidden)), z((intermediate, rank)), z((rank, hidden)),
        z((intermediate, hidden)), z((intermediate, rank)), z((rank, hidden)),
        z((2464, hidden)),                      # exact forward arena geometry
        z(attention_arena),
        z((rank, hidden)), z((intermediate, rank)),
        z((rank, hidden)), z((intermediate, rank)),
        z((rank, intermediate)), z((hidden, rank)),
    )
    if raw_attention:
        raw_arena = output_attention_arena_shape(
            tokens=sequence,
            hidden_features=hidden,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
        )
        raw_arguments = (
            z((sequence, hidden)),
            z((hidden, hidden)), z((hidden, rank)), z((sequence, rank)),
            z((rank, hidden)), z((sequence, hidden)),
            z((query_heads * sequence, sequence), torch.float32),
            z((query_heads * sequence, head_dim)),
            z((kv_heads * sequence, head_dim)),
            z((kv_heads * sequence, head_dim)),
            z((sequence, head_dim)), z((sequence, head_dim)),
            z((sequence, hidden)),
            z((hidden, hidden)), z((hidden, rank)), z((sequence, rank)),
            z((rank, hidden)),
            z((kv, hidden)), z((kv, rank)), z((sequence, rank)),
            z((rank, hidden)),
            z((kv, hidden)), z((kv, rank)), z((sequence, rank)),
            z((rank, hidden)),
            z((1, 1)), z(raw_arena),
        )
        arguments = raw_arguments
    elif cli.split_mlp_owner:
        arguments = (*arguments, z((sequence, hidden)))
    print("QWEN_MEDIUM_BACKWARD_OWNER_CALL", flush=True)
    result = operation(*arguments)
    torch_xla.sync(wait=True)
    if cli.materialize_owner:
        result[0][:1].detach().cpu()
    print("QWEN_MEDIUM_BACKWARD_OWNER_DONE", tuple(result[0].shape), flush=True)

    if cli.repeats == 2:
        if cli.distinct_repeat_storage:
            repeat_arguments = list(
                z(tuple(argument.shape), argument.dtype)
                for argument in arguments
            )
            if cli.chain_repeat_dx:
                repeat_arguments[0] = result[-1]
            repeat_arguments = tuple(repeat_arguments)
        else:
            repeat_arguments = (
                arguments if raw_attention
                else (*arguments[:31], result[0], *arguments[32:])
            )
            if cli.chain_repeat_dx:
                repeat_arguments = (
                    result[-1], *repeat_arguments[1:]
                )
        result = operation(*repeat_arguments)
        torch_xla.sync(wait=True)
        if cli.materialize_owner:
            result[0][:1].detach().cpu()
        print(
            "QWEN_MEDIUM_BACKWARD_OWNER_REPEAT_DONE",
            tuple(result[0].shape),
            flush=True,
        )

    if cli.adamw_after:
        bundle_path = repository_root / "generated" / descriptor_name
        if not bundle_path.exists():
            bundle_path = (
                repository_root / "tt_finetune" / "_resident_bundles"
                / descriptor_name
            )
        bundle = load_exact_adamw_descriptor_bundle(bundle_path)
        rows = bundle.rows
        gradient_rows = bundle.gradient_prefix_pages + bundle.gradient_pages
        adamw = build_tt_lang_adamw_descriptor_owner(
            descriptor_bundle=str(bundle_path)
        )
        print("QWEN_MEDIUM_POST_BACKWARD_ADAMW_CALL", flush=True)
        adamw_result = adamw(
            z((3 * rows, 32)),
            z((gradient_rows, 32)),
            z((32, 32)),
            z((32, 32), torch.float32),
            z((32, 32), torch.float32),
            z((4 * rows, 32)),
            z((rows, 32), torch.float32),
            z((3 * rows, 32)),
        )
        torch_xla.sync(wait=True)
        adamw_result[:1].detach().cpu()
        print("QWEN_MEDIUM_POST_BACKWARD_ADAMW_DONE", flush=True)
    if cli.copy_after:
        copy = build_tt_lang_owner_aligned_copy(rows=32, columns=32)
        print("QWEN_MEDIUM_POST_BACKWARD_COPY_CALL", flush=True)
        copied = copy(z((32, 32)), z((32, 32)))
        torch_xla.sync(wait=True)
        copied.detach().cpu()
        print("QWEN_MEDIUM_POST_BACKWARD_COPY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
