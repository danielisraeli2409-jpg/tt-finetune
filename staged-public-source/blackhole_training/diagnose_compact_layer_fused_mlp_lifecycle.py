#!/usr/bin/env python3
"""Run one compact Qwen layer to localize fused-MLP device lifecycles."""

from __future__ import annotations

import sys
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm
from tt_finetune.kernels.tt_lang_resident_layer_forward_compact_owner import (
    build_tt_lang_resident_layer_forward_compact_owner,
)
from tt_finetune.kernels.tt_lang_resident_layer_forward_trainable_owner import (
    build_tt_lang_resident_layer_forward_trainable_owner,
)
from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from tt_finetune.kernels.tt_lang_program_composition import (
    compile_serialized_child,
    compiled_ttl_program,
    extract_resident_full_mlp_forward_child,
    remap_serialized_child,
    serialized_child_tensor_ids,
)

ttl = None


def build_isolated_mlp():
    """Expose only the extracted MLP child with normalized/residual inputs."""
    global ttl
    import ttl as ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    ttl = ttl_module

    monolithic = build_tt_lang_resident_layer_forward_trainable_owner(
        sequence_length=128,
        hidden_features=2048,
        intermediate_features=11008,
        kv_features=256,
        query_heads=16,
        kv_heads=2,
        head_dim=128,
        physical_rank=32,
        lora_scale=2.0,
        attention_scale=128 ** -0.5,
        has_bias=True,
        input_rmsnorm_epsilon=1e-6,
        post_attention_rmsnorm_epsilon=1e-6,
        decomposed_full_mlp=True,
    )

    @ttl.operation(grid="full")
    def _probe(
        t00, t01, t02, t03, t04, t05, t06, t07, t08, t09, t10, t11,
    ):
        source = ttl.make_dataflow_buffer_like(t00, shape=(1, 1), block_count=1)
        output = ttl.make_dataflow_buffer_like(t11, shape=(1, 1), block_count=1)

        @ttl.datamovement()
        def read():
            with source.reserve() as tile:
                transaction = ttl.copy(t00[0:1, 0:1], tile)
                transaction.wait()

        @ttl.compute()
        def compute():
            with source.wait() as tile:
                with output.reserve() as target:
                    target.store(tile)

        @ttl.datamovement()
        def write():
            with output.wait() as tile:
                transaction = ttl.copy(tile, t11[0:1, 0:1])
                transaction.wait()

    @tt_lang_operation(
        operation_id="tt_finetune.diagnose.extracted_qwen_mlp.v1",
        arg_roles=("in",) * 11 + ("out",),
        version_tag="diagnose-extracted-qwen-mlp-v1",
    )
    def operation(
        t00, t01, t02, t03, t04, t05, t06, t07, t08, t09, t10, t11,
    ):
        # Reconstruct the source owner's tensor table only for serialization.
        # Entries removed by extraction may alias normalized because no
        # surviving MLP kernel references them.
        source_arguments = (
            t00,
            *([t00] * 15),
            t01, t02,
            t00, t00,
            t03, t04, t05, t06, t07, t08, t09,
            t11,
        )
        child = compile_serialized_child(monolithic, source_arguments)
        child = extract_resident_full_mlp_forward_child(
            child, normalized_tensor=0, residual_tensor=28
        )
        used = serialized_child_tensor_ids(child)
        print("EXTRACTED_MLP_USED_TENSORS", sorted(used), flush=True)
        print(
            "EXTRACTED_MLP_ACCESSOR_OFFSETS",
            sorted({
                int(match.group(2))
                for kernel in child["kernels"]
                for match in re.finditer(
                    r"get_tensor_accessor_args_cta_offset<\s*(\d+)\s*,\s*(\d+)\s*>",
                    kernel["cpp_source"],
                )
            }),
            flush=True,
        )
        mapping = {
            0: 0,
            16: 1,
            17: 2,
            20: 3,
            21: 4,
            22: 5,
            23: 6,
            24: 7,
            25: 8,
            26: 9,
            27: 11,
            28: 10,
        }
        child = remap_serialized_child(child, mapping)
        _clear_ttl_compile_wrapper_cache(_probe)
        result = _probe(
            t00, t01, t02, t03, t04, t05, t06, t07, t08, t09, t10, t11
        )
        compiled_ttl_program(_probe).serialized_program_override = child
        return result

    operation.artifact_format = 3
    operation._ttl_program = _probe
    return operation


def main() -> int:
    s, h, i, kv, rank = 128, 2048, 11008, 256, 32
    operation = build_isolated_mlp()
    device = xm.xla_device()

    def z(shape: tuple[int, ...], dtype=torch.bfloat16) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    args = (
        z((s, h)),
        z((s, 128)), z((s, 128)),
        z((2155264, 32)),
        z((rank, h)), z((i, rank)),
        z((rank, h)), z((i, rank)),
        z((rank, i)), z((h, rank)),
        # Explicit residual precedes the public arena.
        z((s, h)), z((2464, h)),
    )
    print("COMPACT_LAYER_CALL", flush=True)
    result = operation(*args)
    torch_xla.sync(wait=True)
    print("COMPACT_LAYER_DONE", tuple(result.shape), flush=True)
    # A second invocation is required to expose stale CB/semaphore epochs.
    result = operation(*args[:-1], result)
    torch_xla.sync(wait=True)
    print("COMPACT_LAYER_REPEAT_DONE", tuple(result.shape), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
