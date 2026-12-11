#!/usr/bin/env python3
"""Isolate repeated one-layer composed backward reuse without a full model.

This intentionally constructs the physical Qwen2/Qwen3 one-layer ABI from
zero tensors.  It distinguishes a reusable multi-layer-schedule lifecycle bug
from model loading, forward, loss, and 24-partition state materialization.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path

import torch

import tt_finetune  # noqa: F401 - installs the bundled runtime paths
import torch_xla
import torch_xla.core.xla_model as xm
from tt_finetune.kernels.optimizer_gradient_arena_planner import (
    plan_multi_layer_optimizer_gradient_arena,
)
from tt_finetune.runtime.packed_state import (
    PackedTransformerStack,
    ResidentModelShape,
    _packed_tile_pages,
)
from tt_finetune.runtime.resident_engine import ResidentStackEngine
from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
from tt_finetune.kernels.tt_lang_arena_page_copy import (
    build_tt_lang_arena_page_copy,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distinct-engines", action="store_true")
    parser.add_argument("--engine-count", type=int, default=2)
    parser.add_argument(
        "--layers-per-engine",
        type=int,
        default=1,
        help="repeat the homogeneous Qwen block inside each composed owner",
    )
    parser.add_argument("--run-forward", action="store_true")
    parser.add_argument("--full-backward", action="store_true")
    parser.add_argument("--share-owners", action="store_true")
    parser.add_argument("--materialize-state", action="store_true")
    parser.add_argument("--compiled-backward", action="store_true")
    parser.add_argument("--dump-backward-hlo", type=Path)
    parser.add_argument(
        "--backward-order", choices=("reverse", "forward"), default="reverse"
    )
    parser.add_argument("--hard-exit", action="store_true")
    parser.add_argument(
        "--host-fence",
        action="store_true",
        help=(
            "copy the first dX tile to the host after every invocation; this "
            "is the authoritative silicon-completion fence"
        ),
    )
    cli = parser.parse_args()
    if cli.run_forward and not cli.distinct_engines:
        parser.error("--run-forward requires --distinct-engines")
    if cli.engine_count < 1:
        parser.error("--engine-count must be positive")
    if cli.layers_per_engine < 1:
        parser.error("--layers-per-engine must be positive")
    if cli.engine_count != 2 and not cli.distinct_engines:
        parser.error("non-default --engine-count requires --distinct-engines")
    sequence, hidden, intermediate, kv = 128, 896, 4864, 128
    query_heads, kv_heads, head_dim = 14, 2, 64
    logical_rank = physical_rank = 32
    dtype = torch.bfloat16

    def z(rows: int, columns: int) -> torch.Tensor:
        return torch.zeros((rows, columns), dtype=dtype)

    # Exact 34-block resident ABI. ``packed_post`` is itself a page stream.
    packed_post_pages = (
        28 + 16 + (28 * 304) + 28 + 152 + 28 + 152
        + (152 * 28) + 152 + 28
    )
    block = (
        z(hidden, hidden), z(32, hidden), z(physical_rank, hidden),
        z(hidden, physical_rank),
        z(hidden, kv), z(32, kv), z(physical_rank, hidden),
        z(kv, physical_rank),
        z(hidden, kv), z(32, kv), z(physical_rank, hidden),
        z(kv, physical_rank),
        z(hidden, hidden), z(physical_rank, hidden),
        z(hidden, physical_rank),
        z(sequence, head_dim), z(sequence, head_dim), z(sequence, sequence),
        z(32, hidden), z(packed_post_pages * 32, 32),
        z(physical_rank, hidden), z(intermediate, physical_rank),
        z(physical_rank, hidden), z(intermediate, physical_rank),
        z(physical_rank, intermediate), z(hidden, physical_rank),
        z(32, hidden),
        z(hidden, hidden), z(hidden, hidden), z(kv, hidden), z(kv, hidden),
        z(intermediate, hidden), z(intermediate, hidden),
        z(intermediate, hidden),
    )
    if len(block) != 34:
        raise AssertionError("resident block ABI changed")
    frozen_chunks: list[torch.Tensor] = []
    offsets: list[int] = []
    cursor = 0
    for tensor in block:
        pages = _packed_tile_pages(tensor)
        offsets.append(cursor)
        frozen_chunks.append(pages)
        cursor += pages.shape[0] // 32

    plan = plan_multi_layer_optimizer_gradient_arena(
        layer_count=cli.layers_per_engine,
        tokens=sequence,
        hidden_features=hidden,
        intermediate_features=intermediate,
        kv_features=kv,
        physical_rank=physical_rank,
    )
    packed = PackedTransformerStack(
        shape=ResidentModelShape(
            layers=cli.layers_per_engine,
            batch_size=1,
            sequence_length=sequence,
            hidden_features=hidden,
            intermediate_features=intermediate,
            kv_features=kv,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            logical_rank=logical_rank,
            physical_rank=physical_rank,
            lora_scale=32.0 / math.sqrt(32.0),
            attention_scale=head_dim ** -0.5,
            rmsnorm_epsilon=1.0e-6,
            has_bias=True,
        ),
        frozen_pages=torch.cat(frozen_chunks * cli.layers_per_engine),
        trainable_pages=torch.zeros(
            (plan.layer_gradient_pages * 32, 32), dtype=dtype
        ),
        block_page_offsets=tuple(
            tuple(
                offset + layer * cursor
                for offset in offsets
            )
            for layer in range(cli.layers_per_engine)
        ),
        block_template=block,
        gradient_plan=plan,
        regions=(),
    )

    root = Path(__file__).resolve().parents[1]
    source = (
        root / "tt_finetune" / "_resident_bundles"
        / "qwen_resident_layer_backward_sequence_v12"
    )
    device = xm.xla_device()
    packed_instances = (
        tuple(
            packed if index == 0 else replace(
                packed,
                frozen_pages=packed.frozen_pages.clone(),
                trainable_pages=packed.trainable_pages.clone(),
            )
            for index in range(cli.engine_count)
        )
        if cli.distinct_engines else (packed,)
    )
    engines = tuple(
        ResidentStackEngine(
            item,
            source_bundle=source,
            descriptor_bundle=None,
            device=device,
            stack_only=True,
            compact_forward=True,
            canonical_exact_attention=True,
            diagnostic_top_mlp_only=not cli.full_backward,
        )
        for item in packed_instances
    )
    if cli.share_owners and len(engines) > 1:
        authority = engines[0]
        for engine in engines[1:]:
            engine.forward_owner = authority.forward_owner
            engine.backward_owner = authority.backward_owner
            engine.final_hidden_copy = authority.final_hidden_copy
    if cli.materialize_state:
        for invocation, engine in enumerate(engines):
            values = engine.device_state_tensors()
            for start in range(0, len(values), 8):
                torch_xla._XLAC._xla_sync_multi(
                    list(values[start : start + 8]),
                    devices=[], wait=True, sync_xla_data=True,
                )
            print(f"COMPOSED_MATERIALIZE {invocation} completed", flush=True)
    hidden_device = torch.zeros(
        (1, sequence, hidden), dtype=dtype, device=device
    )
    dy = torch.zeros_like(hidden_device)

    def backward_operands(engine: ResidentStackEngine) -> tuple[torch.Tensor, ...]:
        assert engine._pending_checkpoints is not None
        return (
            engine.fp32_seed_a,
            engine.fp32_seed_b,
            engine.bf16_seed,
            engine._pending_checkpoints[0],
            engine._pending_checkpoints[1],
            engine.attention_template,
            *engine.mlp_templates,
            engine.gradient_template,
            engine.frozen,
            engine.optimizer_state,
            *engine.block_templates,
            engine.gradient_output,
            engine.final_input_gradient_output,
        )

    def reusable_backward(
        initial_hidden: torch.Tensor,
        top_gradient: torch.Tensor,
        *operands: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return engines[0].backward_owner(
            initial_hidden.reshape(sequence, hidden),
            top_gradient.reshape(sequence, hidden),
            *operands,
        )

    compiled_backward = (
        torch_xla.compile(
            reusable_backward,
            full_graph=True,
            name="qwen_segment_reusable_backward",
            max_different_graphs=1,
        )
        if cli.compiled_backward else None
    )

    if cli.run_forward:
        segment_inputs: list[torch.Tensor] = []
        forward_hidden = hidden_device
        for invocation, engine in enumerate(engines):
            segment_inputs.append(forward_hidden)
            print(f"COMPOSED_FORWARD {invocation} started", flush=True)
            forward_hidden = engine.forward_hidden(forward_hidden)
            assert engine._pending_checkpoints is not None
            materialized = _device_data_leaves(
                (forward_hidden, *engine._pending_checkpoints)
            )
            forward_hidden = materialized[0]
            engine._pending_checkpoints = (
                materialized[1], materialized[2]
            )
            engine.checkpoints[:] = engine._pending_checkpoints
            print(f"COMPOSED_FORWARD {invocation} completed", flush=True)
        invocations = tuple(reversed(range(len(engines))))
        if cli.backward_order == "forward":
            invocations = tuple(reversed(invocations))
        del forward_hidden
    else:
        segment_inputs = [hidden_device] * len(engines)
        invocations = tuple(range(len(engines)))

    dy = _device_data_leaves((dy,))[0]
    host_fence_copy = (
        build_tt_lang_arena_page_copy(
            rows=32, columns=32, source_page_offset=0
        )
        if cli.host_fence else None
    )
    host_fence_destination = (
        torch.zeros((32, 32), dtype=dtype, device=device)
        if cli.host_fence else None
    )

    if cli.dump_backward_hlo is not None:
        cli.dump_backward_hlo.mkdir(parents=True, exist_ok=True)
        for invocation in invocations:
            outputs = reusable_backward(
                segment_inputs[invocation], dy,
                *backward_operands(engines[invocation]),
            )
            hlo = xm.get_stablehlo(outputs)
            (cli.dump_backward_hlo / f"backward_{invocation}.mlir").write_text(
                hlo, encoding="utf-8"
            )
            print(
                f"COMPOSED_HLO {invocation} bytes={len(hlo)}",
                flush=True,
            )
            torch_xla._XLAC._clear_pending_irs(str(device))
        if cli.hard_exit:
            os._exit(0)
        return 0

    for invocation in invocations:
        engine = engines[invocation] if cli.distinct_engines else engines[0]
        if not cli.run_forward:
            engine._pending_checkpoints = engine._checkpoint_outputs[
                invocation % len(engine._checkpoint_outputs)
            ]
        print(f"COMPOSED_REUSE {invocation} started", flush=True)
        if compiled_backward is None:
            arena, dx = engine.backward_raw(segment_inputs[invocation], dy)
        else:
            arena, dx = compiled_backward(
                segment_inputs[invocation], dy, *backward_operands(engine)
            )
            engine.gradient_output = arena
            engine.final_input_gradient_output = dx
            engine._pending_checkpoints = None
            engine.checkpoints.clear()
        torch_xla._XLAC._xla_sync_multi(
            [arena, dx], devices=[], wait=True, sync_xla_data=True
        )
        if host_fence_copy is not None:
            assert host_fence_destination is not None
            sample = host_fence_copy(
                dx.reshape(sequence, hidden), host_fence_destination
            )
            sample = _device_data_leaves((sample,))[0]
            sample.detach().cpu()
            print(
                f"COMPOSED_HOST_FENCE {invocation} completed", flush=True
            )
        print(f"COMPOSED_REUSE {invocation} completed", flush=True)
        dy = dx.reshape_as(dy)
        segment_inputs[invocation] = None
    if cli.hard_exit:
        # Diagnostic construction leaves many unused lazy seed tensors alive;
        # ordinary interpreter teardown asks PJRT to synchronize all of them.
        # The requested evidence is already synchronized above, so avoid
        # turning successful device qualification into a shutdown wait.
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
