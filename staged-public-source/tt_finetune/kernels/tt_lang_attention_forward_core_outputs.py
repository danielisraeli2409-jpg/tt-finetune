"""Composable native softmax/value forward with typed semantic outputs.

The historical attention-forward core stored FP32 probability bits in two
BF16 arena pages.  That is efficient inside a monolithic resident owner, but
it is not a truthful public boundary for a composed native autograd graph.
This owner preserves the same reader/compute schedule while publishing the
BF16 head result and FP32 probability as two correctly typed outputs.
"""

from __future__ import annotations

import hashlib
import inspect
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID


ttl = None
tt_lang_operation = None


def _physical_cb_capacity(logical_tiles: int) -> int:
    """Return the Blackhole-safe power-of-two CB page capacity."""
    if logical_tiles <= 0:
        raise ValueError("logical CB tile count must be positive")
    capacity = 1 << (logical_tiles - 1).bit_length()
    if capacity > 32:
        raise ValueError("attention forward CB capacity exceeds 32 tiles")
    return capacity


@lru_cache(maxsize=16)
def build_tt_lang_attention_forward_core_outputs(
    *, sequence_length: int, query_heads: int, kv_heads: int,
    head_dim: int, value_k_phase_tiles: int = 1,
) -> Callable:
    """Return one native attention-tail call with BF16/FP32 outputs."""

    dimensions = (sequence_length, head_dim)
    if any(value <= 0 or value % 32 for value in dimensions):
        raise ValueError("attention forward dimensions must be positive /32")
    if query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    seq_tiles = sequence_length // 32
    dim_tiles = head_dim // 32
    # Blackhole's circular-buffer pointer arithmetic requires a power-of-two
    # physical page ring.  A logical S288/S320 row has 9/10 tiles; allocating
    # exactly that many pages makes the producer wrap after eight even though
    # the kernel quite correctly reserves 9/10 logical tiles.  Round only the
    # physical capacity up while all wait/reserve/push/pop counts remain the
    # true sequence width.
    seq_capacity = _physical_cb_capacity(seq_tiles)
    vector_tiles = seq_tiles * dim_tiles
    vector_banked = vector_tiles > 32
    vector_bank0_tiles = min(vector_tiles, 32)
    vector_bank1_tiles = max(0, vector_tiles - vector_bank0_tiles)
    if vector_bank1_tiles > 32:
        raise ValueError(
            "attention forward currently supports at most two value banks"
        )
    jobs = query_heads * seq_tiles
    if jobs > 110:
        raise ValueError("attention forward rows exceed the 110-core grid")
    if value_k_phase_tiles != 1:
        raise ValueError(
            "exact TTNN P@V contract requires one K tile per spill phase"
        )

    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        try:
            import ttl as ttl_module
            from tt_torch.tt_lang import tt_lang_operation as decorator
        except ImportError as exc:  # pragma: no cover - runtime-only path
            raise RuntimeError(
                "native attention forward requires TT-XLA"
            ) from exc
        ttl, tt_lang_operation = ttl_module, decorator

    options: dict[str, object] = {
        "grid": BLACKHOLE_P150A_GRID,
        "fp32_dest_acc_en": True,
        "options": "--ttl-matmul-full-fp32",
    }
    if "math_approx_mode" in inspect.signature(ttl.operation).parameters:
        options["math_approx_mode"] = True

    @ttl.operation(**options)
    def _program(scores, value, head_output, probability_output):
        def dfb(tensor, blocks):
            return ttl.make_dataflow_buffer_like(
                tensor, shape=(1, 1), block_count=max(1, blocks)
            )

        score = dfb(scores, seq_capacity)
        score_fp32 = dfb(probability_output, seq_capacity)
        max_scaler = dfb(probability_output, 1)
        maximum = dfb(probability_output, 1)
        exps = dfb(probability_output, seq_capacity)
        sum_scaler = dfb(probability_output, 1)
        reciprocal = dfb(probability_output, 1)
        probability = dfb(probability_output, seq_capacity)
        probability_saved = dfb(probability_output, seq_capacity)
        probability_bf16 = dfb(head_output, seq_capacity)
        # V is consumed one K row at a time after the probability handoff.
        # Keeping the whole SxD vector in this reader CB creates a circular
        # wait once it exceeds the 32-tile allocator limit: reader cannot
        # reach FP32->BF16 probability conversion while compute cannot consume
        # V before that conversion.  A one-row stream is also the natural
        # TTNN matmul input epoch.
        value_full = dfb(value, dim_tiles)
        partial = dfb(probability_output, dim_tiles)
        head = dfb(head_output, dim_tiles)
        # CB13 is the canonical Moreh one-tile temporary.  Keeping it
        # separate from CB8 lets CB8 remain a pure FP32 probability output
        # FIFO for the writer instead of changing producer/consumer roles
        # midway through the program.  V itself is phase-streamed through
        # CB10 and no longer needs a second bank.
        value_bank1 = dfb(probability_output, 1)
        tail_mask = dfb(probability_output, 1)

        @ttl.datamovement()
        def read():
            with score.reserve() as block:
                tx = ttl.copy(scores[0:1, 0:1], block); tx.wait()
            with value_full.reserve() as block:
                tx = ttl.copy(value[0:1, 0:1], block); tx.wait()

        @ttl.compute()
        def compute():
            with score.wait() as item:
                with head.reserve() as result:
                    result.store(item)
            node_x, node_y = ttl.node(dims=2)
            if node_x + node_y < 0:
                with score_fp32.wait() as _: pass
                with max_scaler.wait() as _: pass
                with maximum.wait() as _: pass
                with exps.wait() as _: pass
                with sum_scaler.wait() as _: pass
                with reciprocal.wait() as _: pass
                with probability.wait() as _: pass
                with probability_saved.wait() as _: pass
                with probability_bf16.wait() as _: pass
                with value_full.wait() as _: pass
                with partial.wait() as _: pass
                with value_bank1.wait() as _: pass
                with tail_mask.wait() as _: pass

        @ttl.datamovement()
        def write():
            with head.wait() as item:
                tx = ttl.copy(item, head_output[0:1, 0:1]); tx.wait()
            with probability_saved.wait() as item:
                tx = ttl.copy(
                    item, probability_output[0:1, 0:1]
                ); tx.wait()

    variant = hashlib.sha256(
        (
            "attention-forward-core-typed-v1:"
            f"{sequence_length}:{query_heads}:{kv_heads}:{head_dim}:"
            f"phase={value_k_phase_tiles}"
        ).encode()
    ).hexdigest()[:16]

    @tt_lang_operation(
        operation_id=f"tt_finetune.attention_forward_core_outputs.{variant}",
        arg_roles=("in", "in", "out", "out"),
        version_tag=f"attention-forward-core-typed-v1-{variant}",
    )
    def operation(scores, value, head_output, probability_output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(scores, value, head_output, probability_output)
        closure = _program.__closure__ or ()
        for name, cell in zip(_program.__code__.co_freevars, closure):
            if name != "cache" or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 15:
                    raise RuntimeError(
                        "typed attention forward expected 15 CBs, got "
                        f"{len(compiled.cb_configs)}"
                    )
                reader_indices = [
                    compiled.kernel_tensor_indices[index]
                    for index, (path, thread) in enumerate(
                        compiled.kernel_paths
                    )
                    if thread != "compute" and "read" in Path(path).name
                ]
                writer_indices = [
                    compiled.kernel_tensor_indices[index]
                    for index, (path, thread) in enumerate(
                        compiled.kernel_paths
                    )
                    if thread != "compute" and "write" in Path(path).name
                ]
                if len(reader_indices) != 1 or sorted(
                    reader_indices[0]
                ) != [0, 1]:
                    raise RuntimeError(
                        f"typed attention reader ABI changed: {reader_indices!r}"
                    )
                if len(writer_indices) != 1 or sorted(
                    writer_indices[0]
                ) != [2, 3]:
                    raise RuntimeError(
                        f"typed attention writer ABI changed: {writer_indices!r}"
                    )
                reader_positions = {
                    tensor: position
                    for position, tensor in enumerate(reader_indices[0])
                }
                writer_positions = {
                    tensor: position
                    for position, tensor in enumerate(writer_indices[0])
                }
                replacements = {
                    "@SEQ_TILES@": str(seq_tiles),
                    "@DIM_TILES@": str(dim_tiles),
                    "@QUERY_HEADS@": str(query_heads),
                    "@KV_HEADS@": str(kv_heads),
                    "@PV_PHASE_TILES@": str(value_k_phase_tiles),
                    "@FP32_CANONICAL_ATTENTION@": "0",
                    "@CANONICAL_MOREH_SOFTMAX@": "0",
                    "@CANONICAL_POW2_SCALE@": "0",
                    "@GROUPED_PV_OWNER@": "0",
                    "@PROBABILITY_BF16_CB@": "9",
                    "@PUBLISH_RAW_SCORE_CHECKPOINT@": "0",
                    "@NUM_CBS@": "15",
                    "@VECTOR_BANKED@": "1" if vector_banked else "0",
                    "@VECTOR_BANK0_TILES@": str(vector_bank0_tiles),
                    "@VECTOR_BANK1_TILES@": str(vector_bank1_tiles),
                    "@STREAMED_VALUE@": "1",
                }
                cpp = Path(__file__).with_name("cpp")
                sources = {
                    "read": (cpp / "attention_forward_core_reader.cpp").read_text(),
                    "compute": (cpp / "attention_forward_core_compute.cpp").read_text(),
                    "write": (
                        cpp / "attention_forward_core_outputs_writer.cpp"
                    ).read_text(),
                }
                sources["read"] = re.sub(
                    r"get_common_arg_val<uint32_t>\((\d+)\)",
                    lambda match: (
                        "get_common_arg_val<uint32_t>("
                        f"{reader_positions[int(match.group(1))]})"
                    ),
                    sources["read"],
                )
                sources["write"] = re.sub(
                    r"get_common_arg_val<uint32_t>\((\d+)\)",
                    lambda match: (
                        "get_common_arg_val<uint32_t>("
                        f"{writer_positions[int(match.group(1)) + 2]})"
                    ),
                    sources["write"],
                )
                for kind, source in tuple(sources.items()):
                    for placeholder, replacement in replacements.items():
                        source = source.replace(placeholder, replacement)
                    if re.search(r"@[A-Z0-9_]+@", source):
                        raise RuntimeError(
                            f"unexpanded typed attention {kind} placeholder"
                        )
                    sources[kind] = source
                for path, thread in compiled.kernel_paths:
                    kind = "compute" if thread == "compute" else (
                        "read" if "read" in Path(path).name else "write"
                    )
                    Path(path).write_text(sources[kind], encoding="utf-8")

                from ttl.dataflow_buffer import CompilerAllocatedDFBConfig

                fp32_buffers = {
                    1: seq_capacity, 2: 1, 3: 1, 4: seq_capacity,
                    5: 1, 6: 1, 7: seq_capacity, 8: seq_capacity,
                    11: dim_tiles, 13: 1, 14: 1,
                }
                for cb_index, blocks in fp32_buffers.items():
                    config = CompilerAllocatedDFBConfig(
                        dfb_index=cb_index, num_tiles=1,
                        data_format="float32", block_count=blocks,
                    )
                    config._cb_index = cb_index
                    compiled.cb_configs[cb_index] = config
                for config in compiled.kernel_configs:
                    if hasattr(config, "math_fidelity"):
                        enum_type = type(config.math_fidelity)
                        config.math_fidelity = getattr(enum_type, "HiFi4")
                    if hasattr(config, "math_approx_mode"):
                        config.math_approx_mode = True
                    if hasattr(config, "fp32_dest_acc_en"):
                        config.fp32_dest_acc_en = True
            break
        return result

    operation.head_shape = (query_heads * sequence_length, head_dim)
    operation.probability_shape = (
        query_heads * sequence_length, sequence_length
    )
    operation.public_custom_calls = 1
    operation.intermediate_dram_bytes = 0
    operation.experimental_backend = "attention_forward_typed_v1"
    operation._ttl_program = _program
    return operation


__all__ = ["build_tt_lang_attention_forward_core_outputs"]
