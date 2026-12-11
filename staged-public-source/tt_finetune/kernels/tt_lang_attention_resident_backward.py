"""One-call, query-row-sharded resident GQA attention backward."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

from .attention_block_planner import plan_attention_block
from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID


ttl = None
tt_lang_operation = None


def _bf16_scalar_as_fp32_bits(value: float) -> int:
    """Return the FP32 encoding of the RNE-BF16 scalar used by StableHLO."""
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    exponent = bits & 0x7F800000
    if exponent != 0x7F800000:
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    else:
        bits &= 0xFFFF0000
    return bits


def _physical_cb_capacity(logical_tiles: int) -> int:
    """Return a legal power-of-two CB ring for a logical tile payload."""

    if logical_tiles <= 0 or logical_tiles > 32:
        raise ValueError(
            "resident attention CB payload must be in [1, 32] tiles"
        )
    return 1 << (logical_tiles - 1).bit_length()


def needs_partial_fifo_epoch(*, capacity: int, dim_tiles: int, banked_vectors: bool) -> bool:
    """Select non-divisor partial bursts that fit the existing physical ring.

    This is a FIFO scheduling decision, not numerical/model admission. Banked
    vectors use their separate one-tile partial schedule. Oversized bursts are
    outside this correction; they do not gain admission from this predicate.
    """
    if (type(capacity) is not int or capacity <= 0 or capacity > 32
            or capacity & (capacity - 1) or type(dim_tiles) is not int
            or dim_tiles <= 0 or type(banked_vectors) is not bool):
        raise ValueError("partial FIFO scheduling requires explicit physical geometry")
    return not banked_vectors and dim_tiles < capacity and capacity % dim_tiles != 0


def partial_fifo_epoch_compute(source: str, *, capacity: int) -> str:
    """Keep irregular partial spills inside one contiguous physical epoch.

    A three-tile spill repeated on a four-tile CB crosses its end, potentially
    overwriting the concurrently owned dS handoff. Reserve/publish/wait/pop the
    full epoch for non-divisor bursts, but copy/reload/pack ONLY logical tiles.
    Every matmul instruction, reduction phase and rounding boundary is retained.
    """
    if type(capacity) is not int or capacity <= 0 or capacity > 32 or capacity & (capacity - 1):
        raise ValueError("partial FIFO capacity must be a power of two in [1, 32]")
    for name, next_name, width in (
        ('matmul_dv_exact', 'matmul_dv_exact_streamed', 'm_tiles * out_subblock_tiles'),
        ('matmul_row', 'matmul_row_banked_rhs', 'n_subblock_tiles'),
    ):
        start_marker = 'FORCE_INLINE void ' + name + '('
        end_marker = 'FORCE_INLINE void ' + next_name + '('
        if source.count(start_marker) != 1 or source.count(end_marker) != 1:
            raise ValueError("partial FIFO compute function boundary changed")
        start, end = source.index(start_marker), source.index(end_marker)
        original = source[start:end]
        marker = '    lhs.wait_front('
        if original.count(marker) != 1:
            raise ValueError("partial FIFO first operand boundary changed")
        at = original.index(marker)
        declarations = (f'    const uint32_t partial_logical_tiles = {width};\n'
            f'    const uint32_t partial_epoch_tiles = {capacity}u % partial_logical_tiles == 0\n'
            f'        ? partial_logical_tiles : {capacity}u;\n')
        changed = original[:at] + declarations + original[at:]
        for operation in ('wait_front', 'pop_front', 'reserve_back', 'push_back'):
            old = f'partial.{operation}({width});'
            if changed.count(old) != 1:
                raise ValueError("partial FIFO publication/consumption boundary changed")
            changed = changed.replace(old, f'partial.{operation}(partial_epoch_tiles);', 1)
        source = source[:start] + changed + source[end:]
    return source


def prescaled_gqa_cb_geometry(logical_tiles: int) -> tuple[int, int]:
    """Keep a power-of-two gather ring without exceeding TTL's 32-block cap.

    Only physical allocation changes: the reader still gathers complete dK/dV
    member tiles and the compute owner keeps its existing ordered reduction.
    Other resident FIFOs retain their established one-tile geometry/limits.
    """
    if type(logical_tiles) is not int or logical_tiles <= 0:
        raise ValueError("prescaled GQA CB payload must be a positive integer")
    if logical_tiles <= 32:
        return 1, _physical_cb_capacity(logical_tiles)
    from .attention_block_planner import BLACKHOLE_L1_BYTES, DEFAULT_L1_FRACTION
    from .tt_lang_rmsnorm_forward import _ttl_cb_geometry
    capacity = 1 << (logical_tiles - 1).bit_length()
    if capacity * 4096 > int(BLACKHOLE_L1_BYTES * DEFAULT_L1_FRACTION):
        raise ValueError("prescaled GQA gather alone exceeds conservative worker L1")
    return _ttl_cb_geometry(capacity)


def validate_prescaled_gqa_cb_l1(descriptors: list[dict]) -> int:
    """Check the actual serialized 32-CB allocation, not the BF16 plan estimate."""
    from .attention_block_planner import BLACKHOLE_L1_BYTES, DEFAULT_L1_FRACTION
    if len(descriptors) != 32 or {d['buffer_index'] for d in descriptors} != set(range(32)):
        raise ValueError("prescaled GQA L1 check requires the complete actual CB ABI")
    if any(type(d['total_size']) is not int or d['total_size'] <= 0 for d in descriptors):
        raise ValueError("prescaled GQA CB allocation must have positive byte sizes")
    total = sum(d['total_size'] for d in descriptors)
    budget = int(BLACKHOLE_L1_BYTES * DEFAULT_L1_FRACTION)
    if total > budget:
        raise ValueError(f"prescaled GQA configured CB L1 budget exceeded: {total} > {budget}")
    return total


@dataclass(frozen=True)
class PrescaledGQAGatherPlan:
    streaming: bool
    geometry: tuple[int, int]
    configured_cb_bytes: int
    original_configured_cb_bytes: int


def prescaled_gqa_gather_plan(
    *, seq_tiles: int, dim_tiles: int, group: int,
) -> PrescaledGQAGatherPlan:
    """Retain fitting gather layouts; stream complete member groups if needed.

    These are the physical blocks of the FP32 prescaled 32-CB ABI below, not
    the BF16 resident planner estimate. Lowering checks the actual serialized
    allocation against this estimate before launch, so ABI drift fails closed.
    Streaming changes lifetime only: every output still reduces the complete
    logical group in the same order, with the same final rounding boundary.
    """
    from .attention_block_planner import BLACKHOLE_L1_BYTES, DEFAULT_L1_FRACTION
    for value in (seq_tiles, dim_tiles, group):
        if type(value) is not int or value <= 0:
            raise ValueError("prescaled GQA geometry requires positive integers")
    seq_capacity = _physical_cb_capacity(seq_tiles)
    vector_tiles = seq_tiles * dim_tiles
    banked = vector_tiles > 32
    vector_capacity = 32 if banked else _physical_cb_capacity(vector_tiles)
    full_capacity = 1 << (2 * dim_tiles * group - 1).bit_length()
    blocks = (
        seq_capacity, seq_capacity, dim_tiles, vector_capacity,
        vector_capacity if banked else vector_tiles,
        1 if banked else vector_tiles, vector_capacity if banked else vector_tiles,
        1, seq_capacity, dim_tiles, vector_capacity if banked else vector_tiles,
        seq_capacity, seq_capacity, _physical_cb_capacity(dim_tiles),
        _physical_cb_capacity(max(dim_tiles, seq_tiles)), seq_capacity,
        seq_capacity, dim_tiles, seq_capacity, seq_capacity, seq_capacity,
        seq_capacity, dim_tiles, (group - 1) * dim_tiles, (group - 1) * dim_tiles,
        full_capacity, 1, 1, dim_tiles, dim_tiles, dim_tiles, seq_capacity,
    )
    original_bytes = sum(max(1, n) * (2048 if i == 31 else 4096)
                         for i, n in enumerate(blocks))
    budget = int(BLACKHOLE_L1_BYTES * DEFAULT_L1_FRACTION)
    streaming = original_bytes > budget
    capacity = (1 << (group - 1).bit_length()) if streaming else full_capacity
    configured_bytes = original_bytes - (full_capacity - capacity) * 4096
    if configured_bytes > budget:
        raise ValueError("prescaled GQA streamed CBs still exceed conservative worker L1")
    return PrescaledGQAGatherPlan(streaming, prescaled_gqa_cb_geometry(capacity),
                                configured_bytes, original_bytes)


def stream_prescaled_gqa_gather(
    reader: str, compute: str, *, group: int,
) -> tuple[str, str]:
    """Bound CB25 to one padded physical epoch, without splitting its reduction.

    Publish/consume the complete power-of-two epoch, including unused padding,
    so irregular groups never leave the next contiguous gather across a ring
    wrap. Arithmetic reads only the logical members. The zero tile is already
    published before gathering; local/peer dK/dV remain owned until all copies
    complete. Only compute wait/pop counts change, not an arithmetic statement.
    """
    if type(group) is not int or group <= 0:
        raise ValueError("streamed GQA group must be a positive integer")
    capacity = _physical_cb_capacity(group)
    start = "            constexpr uint32_t gathered_tiles = 2 * dim_tiles * group;"
    end = '            WAYPOINT("AR5");'
    if reader.count(start) != 1 or reader.count(end) != 1:
        raise ValueError("streamed GQA reader gather boundary changed")
    begin, finish = reader.index(start), reader.index(end)
    old = reader[begin:finish]
    changes = {
        """            constexpr uint32_t gathered_tiles = 2 * dim_tiles * group;
            gqa_rows.reserve_back(gathered_tiles);
            uint32_t linear = 0;""":
        f"            constexpr uint32_t gather_epoch_tiles = {capacity}u;",
        """                for (uint32_t tile = 0; tile < dim_tiles; ++tile) {
                    for (uint32_t source_member = 0;""":
        """                for (uint32_t tile = 0; tile < dim_tiles; ++tile) {
                    gqa_rows.reserve_back(gather_epoch_tiles);
                    uint32_t linear = 0;
                    for (uint32_t source_member = 0;""",
        """                        ++linear;
                    }
                }
            }
            noc_async_write_barrier();
            gqa_rows.push_back(gathered_tiles);""":
        """                        ++linear;
                    }
                    noc_async_write_barrier();
                    gqa_rows.push_back(gather_epoch_tiles);
                }
            }""",
    }
    changed = old
    for before, after in changes.items():
        if changed.count(before) != 1:
            raise ValueError("streamed GQA reader ownership boundary changed")
        changed = changed.replace(before, after, 1)
    reader = reader[:begin] + changed + reader[finish:]
    for before, after in (
        ("gathered.wait_front(group);", f"gathered.wait_front({capacity}u);"),
        ("gathered.pop_front(group);", f"gathered.pop_front({capacity}u);"),
    ):
        if compute.count(before) != 1:
            raise ValueError("streamed GQA compute epoch boundary changed")
        compute = compute.replace(before, after, 1)
    return reader, compute


def fp32_probability_dv_compute(source: str) -> str:
    """Preserve the FP32 dV result before its explicit BF16 boundary.

    CB8 must hold FP32 P-transpose; CB13 (already FP32) temporarily holds dV
    before its later, disjoint row-sum lifetime. No new physical CB is needed.
    """
    marker = "    if constexpr (kBf16) {\n        if constexpr (!probability_bf16_input) {"
    call = """        matmul_row(
            cb_pt, cb_dout_full, cb_dv, cb_partial,
            dim_tiles, seq_tiles, dim_tiles, matmul_phase_tiles);"""
    if source.count(marker) != 1 or source.count(call) != 1:
        raise ValueError("FP32 dV lost the reviewed precision boundary")
    source = source.replace(marker,
        "    if constexpr (false) {\n        if constexpr (!probability_bf16_input) {", 1)
    return source.replace(call, """        matmul_row(
            cb_pt, cb_dout_full, cb_rowsum, cb_partial,
            dim_tiles, seq_tiles, dim_tiles, matmul_phase_tiles);
        fp32_to_bf16_tiles(cb_rowsum, cb_dv, dim_tiles);
        CircularBuffer(cb_rowsum).pop_front(dim_tiles);""", 1)


def full_score_diagnostic_writer(source: str) -> str:
    """Publish every score column for a prefix-only diagnostic, not dQ/dV."""
    start = source.index('DeviceZoneScopedN("attention_final_dq_write")')
    end = source.index("noc1.async_write_barrier();", start)
    block = source[start:end]
    if block.count("tile < dim_tiles") != 1 or block.count("node * dim_tiles + tile") != 1:
        raise ValueError("attention score diagnostic writer boundary changed")
    block = block.replace("tile < dim_tiles", "tile < seq_tiles")
    block = block.replace("node * dim_tiles + tile", "node * seq_tiles + tile")
    return source[:start] + block + source[end:]


def prescaled_qk_compute(source: str, root_scale_bits: int, *, dim_tiles: int, seq_tiles: int,
                        query_fp32: bool = False) -> str:
    """FP32 pre-scaled Q/K contract with BF16 per-head gradient boundaries.

Reuse empty centered/rowsum CBs before their later lifetimes. Final output
CBs are published only after scaling/rounding, so their writer cannot race
an in-place correction. Inputs Q and K must already be pre-scaled.
"""
    if type(query_fp32) is not bool:
        raise ValueError('pre-scaled Query output precision must be explicit')
    row_capacity = _physical_cb_capacity(dim_tiles)
    centered_capacity = _physical_cb_capacity(max(dim_tiles, seq_tiles))
    def align(cb: str, padding: int) -> str:
        if not padding:
            return ""
        return f"""        CircularBuffer({cb}).reserve_back({padding});
        CircularBuffer({cb}).push_back({padding});
        CircularBuffer({cb}).pop_front({padding});
"""
    def finish(output: str, bits: int) -> str:
        publication = (f'        copy_tiles_preserve(cb_rowsum, {output}, dim_tiles);\n'
            if query_fp32 and output == 'cb_dq' else
            f'        fp32_to_bf16_tiles(cb_rowsum, {output}, dim_tiles);\n')
        return f"""        scale_tiles(cb_centered, cb_rowsum, dim_tiles, {bits}u);
""" + publication + """\
        CircularBuffer(cb_rowsum).pop_front(dim_tiles);
""" + align("cb_rowsum", row_capacity - dim_tiles) + align("cb_centered", centered_capacity - dim_tiles)
    replacements = {
        """            cb_pt, cb_dout_full, cb_dv, cb_partial,
            dim_tiles, seq_tiles, dim_tiles, matmul_phase_tiles);""":
        """            cb_pt, cb_dout_full, cb_centered, cb_partial,
            dim_tiles, seq_tiles, dim_tiles, matmul_phase_tiles);
""" + finish("cb_dv", 0x3F800000),
        "cb_ds_scaled, cb_dout_full, cb_dq, cb_partial,":
        "cb_ds_scaled, cb_dout_full, cb_centered, cb_partial,",
        "cb_ds_scaled, cb_k, cb_dq, cb_partial,":
        "cb_ds_scaled, cb_k, cb_centered, cb_partial,",
        '    WAYPOINT("ADQ");': finish("cb_dq", root_scale_bits) + '    WAYPOINT("ADQ");',
        "    transpose_linear(cb_sum_dv_b, cb_dk, dim_tiles);":
        "    transpose_linear(cb_sum_dv_b, cb_centered, dim_tiles);\n" + finish("cb_dk", root_scale_bits),
        "    centered.pop_front(seq_tiles);\n    if constexpr (diagnostic_unscaled_ds)":
        "    centered.pop_front(seq_tiles);\n" + align("cb_centered", centered_capacity - seq_tiles)
        + "    if constexpr (diagnostic_unscaled_ds)",
        "    rowsum.pop_front(1);\n    dp.pop_front(seq_tiles);":
        "    rowsum.pop_front(1);\n" + align("cb_rowsum", row_capacity - 1) + "    dp.pop_front(seq_tiles);",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError("pre-scaled QK output publication boundary changed")
        source = source.replace(old, new, 1)
    marker = "        if constexpr (!kBf16) {\n            exact_gqa_h_reduce"
    if source.count(marker) != 1:
        raise ValueError("pre-scaled QK GQA reduction boundary changed")
    source = source.replace(marker, "        if constexpr (false) {\n            exact_gqa_h_reduce", 1)
    old = """                reduced.reserve_back(1);
                tile_regs_wait();
                PACK((pack_reconfig_data_format(cb_sum_dk_b)));
                pack_tile(0, cb_sum_dk_b);
                tile_regs_release();
                reduced.push_back(1);
                WAYPOINT("AG2");"""
    new = """                CircularBuffer(cb_p_bf16).reserve_back(1);
                tile_regs_wait();
                PACK((pack_reconfig_data_format(cb_p_bf16)));
                pack_tile(0, cb_p_bf16);
                tile_regs_release();
                CircularBuffer(cb_p_bf16).push_back(1);
                copy_tiles_preserve(cb_p_bf16, cb_sum_dk_b, 1);
                CircularBuffer(cb_p_bf16).pop_front(1);
                WAYPOINT("AG2");"""
    if source.count(old) != 1:
        raise ValueError("pre-scaled QK GQA packing boundary changed")
    source = source.replace(old, new, 1)
    source = source.replace('                WAYPOINT("AG1");', '''                WAYPOINT("AG1");
                // The preceding BF16 pack/widen changed the copy engine's
                // formats. Re-arm the next ordered reduction explicitly.
                compute_kernel_hw_startup(cb_sum_dk_a, cb_sum_dv_a, cb_sum_dk_b);
                binary_op_init_common(cb_sum_dk_a, cb_sum_dv_a, cb_sum_dk_b);''', 1)
    return source


def mixed_attention_compute(source: str, root_scale_bits: int, *, dim_tiles: int, seq_tiles: int) -> str:
    """Keep BF16 external vectors/RoPE while using the verified FP32 core.

Two fixed 32-tile FP32 windows reuse dead P-transpose/V-transpose buffers.
This initial admission requires the vectors to fit those bounded windows.
"""
    source = fp32_probability_dv_compute(source)
    start = source.index("FORCE_INLINE void scale_tiles(")
    end = source.index("FORCE_INLINE void copy_tiles_preserve(", start)
    scaling = source[start:end].replace("void scale_tiles(", "void scale_tiles_fp32(", 1)
    cast_start = scaling.index("        if constexpr (kBf16) {")
    cast_end = scaling.index("        tile_regs_commit();", cast_start)
    scaling = scaling[:cast_start] + scaling[cast_end:]
    source = source[:end] + scaling + source[end:]
    centered_capacity = _physical_cb_capacity(max(dim_tiles, seq_tiles))
    row_capacity = _physical_cb_capacity(dim_tiles)
    def align(cb, padding):
        return "" if not padding else f"""    CircularBuffer({cb}).reserve_back({padding});
    CircularBuffer({cb}).push_back({padding});
    CircularBuffer({cb}).pop_front({padding});
"""
    def finish(output):
        return f"""    scale_tiles_fp32(cb_centered, cb_rowsum, dim_tiles, {root_scale_bits}u);
    fp32_to_bf16_tiles(cb_rowsum, {output}, dim_tiles);
    CircularBuffer(cb_rowsum).pop_front(dim_tiles);
""" + align("cb_rowsum", row_capacity - dim_tiles) + align("cb_centered", centered_capacity - dim_tiles)
    old_scale = """    if constexpr (kBf16) {
        fp32_to_bf16_tiles(cb_ds, cb_p_bf16, seq_tiles);
        CircularBuffer ds_fp32(cb_ds);
        ds_fp32.pop_front(seq_tiles);
        scale_tiles(cb_p_bf16, cb_ds_scaled, seq_tiles, scale_bits);
    } else {
        scale_tiles(cb_ds, cb_ds_scaled, seq_tiles, scale_bits);
    }"""
    replacements = {
        "        pt.pop_front(seq_tiles);\n    }\n    WAYPOINT(\"ADV\");":
        "        pt.pop_front(seq_tiles);\n" + align("cb_pt", 32 - seq_tiles)
        + align("cb_rowsum", row_capacity - dim_tiles) + "    }\n    WAYPOINT(\"ADV\");",
        "    p_row.wait_front(seq_tiles);\n    dp.wait_front(seq_tiles);":
        f"""    scale_tiles_fp32(cb_q_full, cb_pt, vector_tiles, {root_scale_bits}u);
    scale_tiles_fp32(cb_k, cb_vt, vector_tiles, {root_scale_bits}u);
    p_row.wait_front(seq_tiles);
    dp.wait_front(seq_tiles);""",
        "        vt.pop_front(vector_tiles);\n    }\n    if constexpr (diagnostic_dp)":
        "        vt.pop_front(vector_tiles);\n" + align("cb_vt", 32 - seq_tiles * dim_tiles)
        + "    }\n    if constexpr (diagnostic_dp)",
        "    centered.pop_front(seq_tiles);\n    if constexpr (diagnostic_unscaled_ds)":
        "    centered.pop_front(seq_tiles);\n" + align("cb_centered", centered_capacity - seq_tiles)
        + "    if constexpr (diagnostic_unscaled_ds)",
        "    rowsum.pop_front(1);\n    dp.pop_front(seq_tiles);":
        "    rowsum.pop_front(1);\n" + align("cb_rowsum", row_capacity - 1) + "    dp.pop_front(seq_tiles);",
        old_scale: "    copy_tiles_preserve(cb_ds, cb_ds_scaled, seq_tiles);\n    ds.pop_front(seq_tiles);",
        "cb_ds_scaled, cb_k, cb_dq, cb_partial,": "cb_ds_scaled, cb_vt, cb_centered, cb_partial,",
        '    WAYPOINT("ADQ");': finish("cb_dq") + '    WAYPOINT("ADQ");',
        "                cb_q_full, cb_ds_t, seq_tiles, dim_tiles, dim);":
        "                cb_pt, cb_ds_t, seq_tiles, dim_tiles, dim);",
        "    transpose_linear(cb_sum_dv_b, cb_dk, dim_tiles);":
        "    transpose_linear(cb_sum_dv_b, cb_centered, dim_tiles);\n" + finish("cb_dk"),
        "        q_full.pop_front(vector_tiles);\n        k.pop_front(vector_tiles);":
        "        pt.pop_front(vector_tiles);\n        vt.pop_front(vector_tiles);",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"mixed attention lifecycle boundary changed: {old[:70]}")
        source = source.replace(old, new, 1)
    return source


def original_mha_identity_compute(source: str) -> str:
    """Copy the sole raw-FP32 MHA member, preserving gather/scatter ownership.

    This is selected only by the explicit compiled-TT contract. A group of one
    is not an FP32 reduction: the latter's register unpack changes the words.
    Real GQA retains its existing reduction; no default BF16 owner changes.
    """
    old = """            exact_gqa_h_reduce<cb_sum_dk_a, cb_sum_dv_a, cb_sum_dk_b>(
                2 * dim_tiles * 32);"""
    new = """            if constexpr (group == 1) {
                // Original MHA has no GQA sum. Gather row0 is the identity;
                // preserve its F32 words and the existing writer scatter ABI.
                for (uint32_t tile = 0; tile < 2 * dim_tiles * 32; ++tile) {
                    copy_tiles_preserve(cb_sum_dk_a, cb_sum_dk_b, 1);
                    CircularBuffer(cb_sum_dk_a).pop_front(1);
                }
            } else {
                exact_gqa_h_reduce<cb_sum_dk_a, cb_sum_dv_a, cb_sum_dk_b>(
                    2 * dim_tiles * 32);
            }"""
    if source.count(old) != 1:
        raise ValueError("original MHA identity gather/reduction ABI changed")
    return source.replace(old, new, 1)


def original_fp32_registers(*, group: int, terminal_bf16: bool) -> frozenset[int]:
    """Additional unpack modes, not a blanket FP32/HiFi4 precision policy."""
    if type(group) is not int or group <= 0 or type(terminal_bf16) is not bool:
        raise ValueError("explicit actual group/terminal precision required")
    return frozenset({28, 25} if group == 1 and not terminal_bf16 else {28})


def mixed_attention_reader(source: str) -> str:
    start = source.index('DeviceZoneScopedN("attention_ds_noc_transpose")')
    end = source.index("noc_async_write_barrier();", start)
    block = source[start:end]
    if block.count("kTileBytes") != 3:
        raise ValueError("mixed attention dS NoC byte-stride contract changed")
    return source[:start] + block.replace("kTileBytes", "(2 * kTileBytes)") + source[end:]


@lru_cache(maxsize=8)
def build_tt_lang_attention_resident_backward(
    *, sequence_length: int, query_heads: int, kv_heads: int,
    head_dim: int, scale: float, diagnostic_ds: bool = False,
    diagnostic_dv: bool = False,
    diagnostic_pt: bool = False,
    diagnostic_dq: bool = False,
    diagnostic_dk: bool = False,
    diagnostic_dp: bool = False,
    diagnostic_product: bool = False,
    diagnostic_centered: bool = False,
    diagnostic_rowsum: bool = False,
    diagnostic_unscaled_ds: bool = False,
    probability_bf16_input: bool = False,
    dtype_name: str = "float32",
    diagnostic_fp32_probability_dv: bool = False,
    diagnostic_full_score_output: bool = False,
    prescaled_qk_root_scale: float | None = None,
    mixed_fp32_attention: bool = False,
    compiled_tt_fp32_contract: bool = False,
    prescaled_query_fp32: bool = False,
) -> Callable:
    """Build the exact experimental dQ/dK/dV owner for B=1, S=128."""

    plan = plan_attention_block(
        batch_size=1, sequence_length=sequence_length,
        query_heads=query_heads, kv_heads=kv_heads, head_dim=head_dim,
        resident_exact_bf16=(dtype_name == "bfloat16"),
    )
    if plan.reference_dpdqdv_workers > 110:
        raise ValueError("resident attention backward exceeds the 110-worker grid")
    group = query_heads // kv_heads
    seq_tiles = sequence_length // 32
    dim_tiles = head_dim // 32
    if dtype_name not in {"float32", "bfloat16"}:
        raise ValueError("resident attention dtype must be float32 or bfloat16")
    if type(compiled_tt_fp32_contract) is not bool or (compiled_tt_fp32_contract and (
        dtype_name != "float32" or probability_bf16_input or mixed_fp32_attention
    )):
        raise ValueError("compiled TT register contract requires explicit FP32 vectors/probability")
    if diagnostic_fp32_probability_dv and (
        dtype_name != "bfloat16" or probability_bf16_input or not diagnostic_dv
    ):
        raise ValueError("mixed FP32-probability probe requires BF16 vectors and dV-only diagnostics")
    if diagnostic_full_score_output and (
        not any((diagnostic_dp, diagnostic_product, diagnostic_centered,
                 diagnostic_rowsum, diagnostic_unscaled_ds, diagnostic_ds))
        or any((diagnostic_dv, diagnostic_pt, diagnostic_dq, diagnostic_dk))
    ):
        raise ValueError("full score output requires a score-prefix-only diagnostic")
    if prescaled_qk_root_scale is not None and (
        dtype_name != "float32" or probability_bf16_input or scale != 1.0
        or not math.isfinite(prescaled_qk_root_scale) or prescaled_qk_root_scale <= 0
    ):
        raise ValueError("pre-scaled QK contract requires FP32 inputs, unit dS scale and positive root scale")
    if type(prescaled_query_fp32) is not bool or (prescaled_query_fp32 and (
        not compiled_tt_fp32_contract or prescaled_qk_root_scale is None
        or dtype_name != 'float32' or mixed_fp32_attention or probability_bf16_input
    )):
        raise ValueError('FP32 Query handoff requires its explicit compiled pre-scaled contract')
    element_bytes = 4 if dtype_name == "float32" else 2
    tile_bytes = 32 * 32 * element_bytes
    probability_tile_bytes = (
        tile_bytes
        if probability_bf16_input
        else (32 * 32 * 4 if dtype_name == "bfloat16" else tile_bytes)
    )
    # TTNN's Blackhole BF16 BMM contract also uses FP32 destination
    # accumulation, one K tile per block, and an FP32 partial spill/reload.
    fp32_destination = True
    matmul_phase_tiles = 1
    # StableHLO converts the scalar to the BF16 tensor dtype before multiply.
    # The Tensix unary primitive accepts FP32 bits, so widen that exact BF16
    # scalar back to FP32 rather than silently using the higher precision.
    scale_bits = (
        _bf16_scalar_as_fp32_bits(scale)
        if dtype_name == "bfloat16"
        else struct.unpack("<I", struct.pack("<f", float(scale)))[0]
    )
    vector_tiles = seq_tiles * dim_tiles
    if mixed_fp32_attention and (
        dtype_name != "bfloat16" or probability_bf16_input or prescaled_qk_root_scale is not None
        or diagnostic_fp32_probability_dv or vector_tiles > 32
        or any((diagnostic_dp, diagnostic_product, diagnostic_centered, diagnostic_rowsum,
                diagnostic_unscaled_ds, diagnostic_ds, diagnostic_full_score_output))
    ):
        raise ValueError("mixed attention requires BF16 vectors in the fixed 32-tile window and vector outputs")
    banked_vectors = vector_tiles > 32
    # Long vectors are presented through one fixed 32-tile circular stream.
    # The row constants remain in the generated ABI while the old two-bank
    # helpers are retired, but no resident vector allocation depends on S.
    sequence_bank0_rows = min(seq_tiles, max(1, 32 // dim_tiles))
    dimension_bank0_rows = max(1, dim_tiles // 2)
    vector_bank_capacity = (
        32 if banked_vectors else _physical_cb_capacity(vector_tiles)
    )
    seq_capacity = _physical_cb_capacity(seq_tiles)
    partial_fifo_epoch = needs_partial_fifo_epoch(
        capacity=seq_capacity, dim_tiles=dim_tiles, banked_vectors=banked_vectors)
    gqa_gather_plan = (
        prescaled_gqa_gather_plan(seq_tiles=seq_tiles, dim_tiles=dim_tiles, group=group)
        if prescaled_qk_root_scale is not None and 2 * dim_tiles * group > 32
        else None
    )

    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        try:
            import ttl as ttl_module
            from tt_torch.tt_lang import tt_lang_operation as decorator
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("native attention requires TT-XLA") from exc
        ttl = ttl_module
        tt_lang_operation = decorator

    @ttl.operation(
        grid=BLACKHOLE_P150A_GRID,
        fp32_dest_acc_en=fp32_destination,
        options="--ttl-matmul-full-fp32",
    )
    def _program(probability, output_gradient, query, key, value, arena):
        def dfb(tensor, blocks):
            return ttl.make_dataflow_buffer_like(
                tensor, shape=(1, 1), block_count=max(1, blocks)
            )

        p_row = dfb(probability, seq_capacity)
        p_column = dfb(probability, seq_capacity)
        dout_row = dfb(output_gradient, dim_tiles)
        dout_full = dfb(output_gradient, vector_bank_capacity)
        q_full = dfb(
            query,
            vector_bank_capacity if banked_vectors else vector_tiles,
        )
        k = dfb(key, 1 if banked_vectors else vector_tiles)
        v = dfb(
            value,
            vector_bank_capacity if banked_vectors else vector_tiles,
        )
        scaler = dfb(arena, 1)
        pt = dfb(arena, seq_capacity)
        dv = dfb(arena, dim_tiles)
        vt = dfb(
            arena,
            vector_bank_capacity if banked_vectors else vector_tiles,
        )
        dp = dfb(arena, seq_capacity)
        product = dfb(probability, seq_capacity)
        rowsum = dfb(arena, 1)
        centered = dfb(arena, seq_capacity)
        ds = dfb(arena, seq_capacity)
        ds_scaled = dfb(arena, seq_capacity)
        dq = dfb(arena, dim_tiles)
        partial = dfb(arena, seq_capacity)
        ds_handoff = dfb(arena, seq_capacity)
        ds_column = dfb(arena, seq_capacity)
        # Reused by the exact dK tail as Q.T (dim_tiles x seq_tiles).
        ds_t = dfb(arena, seq_capacity)
        dk = dfb(arena, dim_tiles)
        peer_dk = dfb(arena, (group - 1) * dim_tiles)
        peer_dv = dfb(arena, (group - 1) * dim_tiles)
        # TTNN's FP32 GQA sum is transpose(group, H) -> FPU H-reduce ->
        # transpose back.  These four CBs form a one-tile streaming version of
        # that exact schedule: packed group rows, reduced row, COL scaler, and
        # a reserved ABI/scratch slot.
        sum_dk_a = dfb(
            arena,
            2 * dim_tiles * group if dtype_name == "bfloat16" else 1,
        )
        sum_dk_b = dfb(arena, 1)
        sum_dv_a = dfb(arena, 1)
        # Pre-transpose dK result (dim_tiles x one key-row tile).
        sum_dv_b = dfb(arena, dim_tiles)
        final_dk = dfb(arena, dim_tiles)
        final_dv = dfb(arena, dim_tiles)
        # BF16 forward packs the FP32 softmax output only for the value
        # matmul. Backward retains the FP32 probability and reuses this final
        # CB slot as the exact BF16 boundary for dV and scaled dS.
        p_bf16 = dfb(arena, seq_capacity)

        @ttl.datamovement()
        def read():
            # ABI probes. The generated body is replaced after lowering.
            with p_row.reserve() as block:
                tx = ttl.copy(probability[0:1, 0:1], block); tx.wait()
            with dout_row.reserve() as block:
                tx = ttl.copy(output_gradient[0:1, 0:1], block); tx.wait()
            with q_full.reserve() as block:
                tx = ttl.copy(query[0:1, 0:1], block); tx.wait()
            with k.reserve() as block:
                tx = ttl.copy(key[0:1, 0:1], block); tx.wait()
            with v.reserve() as block:
                tx = ttl.copy(value[0:1, 0:1], block); tx.wait()

        @ttl.compute()
        def compute():
            with p_row.wait() as item:
                with product.reserve() as result:
                    result.store(item)
            with dout_row.wait() as item:
                with dq.reserve() as result:
                    result.store(item)
            with q_full.wait() as item:
                with dq.reserve() as result:
                    result.store(item)
            with k.wait() as item:
                with dq.reserve() as result:
                    result.store(item)
            with v.wait() as item:
                with dq.reserve() as result:
                    result.store(item)
            x, y = ttl.node(dims=2)
            if y * 11 + x < 0:
                with p_column.wait() as _: pass
                with dout_row.wait() as _: pass
                with dout_full.wait() as _: pass
                with q_full.wait() as _: pass
                with k.wait() as _: pass
                with v.wait() as _: pass
                with scaler.wait() as _: pass
                with pt.wait() as _: pass
                with dv.wait() as _: pass
                with vt.wait() as _: pass
                with dp.wait() as _: pass
                with product.wait() as _: pass
                with rowsum.wait() as _: pass
                with centered.wait() as _: pass
                with ds.wait() as _: pass
                with ds_scaled.wait() as _: pass
                with partial.wait() as _: pass
                with ds_handoff.wait() as _: pass
                with ds_column.wait() as _: pass
                with ds_t.wait() as _: pass
                with dk.wait() as _: pass
                with peer_dk.wait() as _: pass
                with peer_dv.wait() as _: pass
                with sum_dk_a.wait() as _: pass
                with sum_dk_b.wait() as _: pass
                with sum_dv_a.wait() as _: pass
                with sum_dv_b.wait() as _: pass
                with final_dk.wait() as _: pass
                with final_dv.wait() as _: pass
                with p_bf16.wait() as _: pass

        @ttl.datamovement()
        def write():
            for _ in range(4):
                with dq.wait() as item:
                    tx = ttl.copy(item, arena[0:1, 0:1])
                    tx.wait()

    variant = hashlib.sha256(
        (
            f"attention-resident-bwd-v56-prefix-before-stream:{sequence_length}:{query_heads}:"
            f"{kv_heads}:{head_dim}:{scale:.17g}:{dtype_name}:"
            f"diag-ds={int(diagnostic_ds)}:diag-dp={int(diagnostic_dp)}:"
            f"diag-dv={int(diagnostic_dv)}:"
            f"diag-pt={int(diagnostic_pt)}:"
            f"diag-dq={int(diagnostic_dq)}:"
            f"diag-dk={int(diagnostic_dk)}:"
            f"diag-product={int(diagnostic_product)}"
            f":diag-centered={int(diagnostic_centered)}"
            f":diag-rowsum={int(diagnostic_rowsum)}"
            f":diag-unscaled-ds={int(diagnostic_unscaled_ds)}"
            f":p-bf16-input={int(probability_bf16_input)}"
            f":fp32-p-dv-spill-v3={int(diagnostic_fp32_probability_dv)}"
            f":full-score-output={int(diagnostic_full_score_output)}"
            f":prescaled-qk={prescaled_qk_root_scale}:gqa-bf16-pack-v4"
            f":mixed-fp32-attention={int(mixed_fp32_attention)}"
            # Keep every default operation/version identity unchanged.
            + (":compiled-tt-fp32-register-v1" if compiled_tt_fp32_contract else "")
            + (":prescaled-wide-gqa-cb-v1" if prescaled_qk_root_scale is not None
               and 2 * dim_tiles * group > 32 else "")
            + (":prescaled-gqa-epoch-v1" if gqa_gather_plan is not None
               and gqa_gather_plan.streaming else "")
            + (":prescaled-query-fp32-v1" if prescaled_query_fp32 else "")
            + (":partial-fifo-epoch-v1" if partial_fifo_epoch else "")
        ).encode("ascii")
    ).hexdigest()[:16]

    @tt_lang_operation(
        operation_id=f"tt_finetune.attention_resident_backward.{variant}",
        arg_roles=("in", "in", "in", "in", "in", "out"),
        version_tag=f"attention-resident-backward-v56-{variant}",
    )
    def operation(probability, output_gradient, query, key, value, arena):
        if diagnostic_full_score_output and tuple(arena.shape) != (query_heads * sequence_length, sequence_length):
            raise ValueError("full score diagnostic output has the wrong physical shape")
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(probability, output_gradient, query, key, value, arena)
        closure = _program.__closure__ or ()
        for name, cell in zip(_program.__code__.co_freevars, closure):
            if name != "cache" or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 32:
                    raise RuntimeError(
                        f"resident attention expected 32 CBs, got {len(compiled.cb_configs)}"
                    )
                reader_indices = [
                    compiled.kernel_tensor_indices[i]
                    for i, (path, thread) in enumerate(compiled.kernel_paths)
                    if thread != "compute" and "read" in Path(path).name
                ]
                writer_indices = [
                    compiled.kernel_tensor_indices[i]
                    for i, (path, thread) in enumerate(compiled.kernel_paths)
                    if thread != "compute" and "write" in Path(path).name
                ]
                if len(reader_indices) != 1 or sorted(reader_indices[0]) != list(range(5)):
                    raise RuntimeError(f"resident attention reader ABI changed: {reader_indices!r}")
                if writer_indices != [[5]]:
                    raise RuntimeError(f"resident attention writer ABI changed: {writer_indices!r}")
                positions = {tensor: pos for pos, tensor in enumerate(reader_indices[0])}
                replacements = {
                    "@SEQ_TILES@": str(seq_tiles),
                    "@DIM_TILES@": str(dim_tiles),
                    "@QUERY_HEADS@": str(query_heads),
                    "@KV_HEADS@": str(kv_heads),
                    "@SCALE_BITS@": str(scale_bits),
                    "@DIAGNOSTIC_DS@": str(int(diagnostic_ds)),
                    "@DIAGNOSTIC_DV@": str(int(diagnostic_dv)),
                    "@DIAGNOSTIC_PT@": str(int(diagnostic_pt)),
                    "@DIAGNOSTIC_DQ@": str(int(diagnostic_dq)),
                    "@DIAGNOSTIC_DK@": str(int(diagnostic_dk)),
                    "@DIAGNOSTIC_DP@": str(int(diagnostic_dp)),
                    "@DIAGNOSTIC_PRODUCT@": str(int(diagnostic_product)),
                    "@DIAGNOSTIC_CENTERED@": str(int(diagnostic_centered)),
                    "@DIAGNOSTIC_ROWSUM@": str(int(diagnostic_rowsum)),
                    "@DIAGNOSTIC_UNSCALED_DS@": str(int(diagnostic_unscaled_ds)),
                    "@DIAGNOSTIC_DOUT_HANDOFF@": "0",
                    "@P_INPUT_BF16@": str(int(probability_bf16_input)),
                    "@TILE_BYTES@": str(tile_bytes),
                    "@P_TILE_BYTES@": str(probability_tile_bytes),
                    "@ELEMENT_BYTES@": str(element_bytes),
                    "@BF16@": str(int(dtype_name == "bfloat16")),
                    "@FP32_DEST@": str(int(fp32_destination)),
                    "@MATMUL_PHASE_TILES@": str(matmul_phase_tiles),
                    "@BANKED_VECTORS@": str(int(banked_vectors)),
                    "@VECTOR_BANK_CAPACITY@": str(vector_bank_capacity),
                    "@SEQUENCE_BANK0_ROWS@": str(sequence_bank0_rows),
                    "@DIMENSION_BANK0_ROWS@": str(dimension_bank0_rows),
                }
                cpp = Path(__file__).with_name("cpp")
                sources = {
                    "read": (cpp / "attention_resident_backward_reader.cpp").read_text(),
                    "compute": (cpp / "attention_resident_backward_compute.cpp").read_text(),
                    "write": (cpp / "attention_resident_backward_writer.cpp").read_text(),
                }
                sources["read"] = re.sub(
                    r"get_common_arg_val<uint32_t>\((\d+)\)",
                    lambda m: f"get_common_arg_val<uint32_t>({positions[int(m.group(1))]})",
                    sources["read"],
                )
                sources["read"] = re.sub(
                    r"get_tensor_accessor_args_cta_offset<(\d+), 32>\(\),\s*(\d+)",
                    lambda m: (
                        f"get_tensor_accessor_args_cta_offset<{m.group(1)}, 32>(), "
                        f"{positions[int(m.group(1))]}"
                    ),
                    sources["read"],
                )
                for kind, source in tuple(sources.items()):
                    for placeholder, value_text in replacements.items():
                        source = source.replace(placeholder, value_text)
                    if re.search(r"@[A-Z0-9_]+@", source):
                        raise RuntimeError(f"unexpanded resident attention {kind} placeholder")
                    sources[kind] = source
                if partial_fifo_epoch:
                    sources["compute"] = partial_fifo_epoch_compute(
                        sources["compute"], capacity=seq_capacity)
                if diagnostic_fp32_probability_dv:
                    sources["compute"] = fp32_probability_dv_compute(sources["compute"])
                if mixed_fp32_attention:
                    sources["compute"] = mixed_attention_compute(sources["compute"],
                        struct.unpack("<I", struct.pack("<f", math.sqrt(scale)))[0],
                        dim_tiles=dim_tiles, seq_tiles=seq_tiles)
                    sources["read"] = mixed_attention_reader(sources["read"])
                if diagnostic_full_score_output:
                    sources["write"] = full_score_diagnostic_writer(sources["write"])
                if prescaled_qk_root_scale is not None:
                    sources["compute"] = prescaled_qk_compute(sources["compute"],
                        struct.unpack("<I", struct.pack("<f", prescaled_qk_root_scale))[0],
                        dim_tiles=dim_tiles, seq_tiles=seq_tiles,query_fp32=prescaled_query_fp32)
                    # Per-head values have been rounded to BF16. Preserve
                    # that contract's ordered whole-tile GQA reduction, not
                    # the FP32 transpose(group,H) reduction tree.
                    if (sources["read"].count("if constexpr (kBf16)") != 2
                            or sources["read"].count("if constexpr (!kBf16)") != 1
                            or sources["write"].count("if constexpr (kBf16)") != 1):
                        raise ValueError("pre-scaled QK GQA reader/writer boundary changed")
                    sources["read"] = sources["read"].replace("if constexpr (kBf16)", "if constexpr (true)")
                    sources["read"] = sources["read"].replace("if constexpr (!kBf16)", "if constexpr (false)")
                    sources["write"] = sources["write"].replace("if constexpr (kBf16)", "if constexpr (true)")
                    if gqa_gather_plan is not None and gqa_gather_plan.streaming:
                        sources["read"], sources["compute"] = stream_prescaled_gqa_gather(
                            sources["read"], sources["compute"], group=group)
                if compiled_tt_fp32_contract and group == 1 and prescaled_qk_root_scale is None:
                    sources["compute"] = original_mha_identity_compute(sources["compute"])
                for path, thread in compiled.kernel_paths:
                    kind = "compute" if thread == "compute" else (
                        "read" if "read" in Path(path).name else "write"
                    )
                    Path(path).write_text(sources[kind], encoding="utf-8")
                if dtype_name == "bfloat16":
                    from ttl.dataflow_buffer import CompilerAllocatedDFBConfig

                    fp32_buffers = (
                        (12, seq_capacity),
                        (13, 1),
                        (14, seq_capacity),
                        (15, seq_capacity),
                        (18, seq_capacity),
                    )
                    if diagnostic_fp32_probability_dv:
                        fp32_buffers = (*fp32_buffers, (8, seq_capacity), (13, dim_tiles))
                    if mixed_fp32_attention:
                        fp32_buffers = (*fp32_buffers, (8, 32), (10, 32), (11, seq_capacity),
                            (13, _physical_cb_capacity(dim_tiles)),
                            (14, _physical_cb_capacity(max(dim_tiles, seq_tiles))),
                            (16, seq_capacity), (19, seq_capacity), (20, seq_capacity),
                            (21, vector_bank_capacity), (28, _physical_cb_capacity(dim_tiles)))
                    for cb_index, block_count in fp32_buffers:
                        partial_config = CompilerAllocatedDFBConfig(
                            dfb_index=cb_index,
                            num_tiles=1,
                            data_format="float32",
                            block_count=block_count,
                        )
                        partial_config._cb_index = cb_index
                        compiled.cb_configs[cb_index] = partial_config
                compiled.num_pipe_sync_semaphores = 12
                if prescaled_qk_root_scale is not None:
                    from ttl.dataflow_buffer import CompilerAllocatedDFBConfig
                    for cb_index, (tiles, capacity) in (
                            (13, (1, _physical_cb_capacity(dim_tiles))),
                            (14, (1, _physical_cb_capacity(max(dim_tiles, seq_tiles)))),
                            (25, gqa_gather_plan.geometry if gqa_gather_plan is not None
                             else prescaled_gqa_cb_geometry(2 * dim_tiles * group))):
                        replacement = CompilerAllocatedDFBConfig(dfb_index=cb_index, num_tiles=tiles,
                            data_format="float32", block_count=capacity)
                        replacement._cb_index = cb_index
                        compiled.cb_configs[cb_index] = replacement
                    bf16_gqa = CompilerAllocatedDFBConfig(dfb_index=31, num_tiles=1,
                        data_format="bfloat16", block_count=seq_capacity)
                    bf16_gqa._cb_index = 31
                    compiled.cb_configs[31] = bf16_gqa
                    if 2 * dim_tiles * group > 32:
                        from tt_torch.tt_lang import _serialize_cb_config
                        actual_cb_bytes = validate_prescaled_gqa_cb_l1([
                            _serialize_cb_config(cb) for cb in compiled.cb_configs])
                        if actual_cb_bytes != gqa_gather_plan.configured_cb_bytes:
                            raise ValueError("prescaled GQA actual CB allocation differs from its resource plan")
                for config in compiled.kernel_configs:
                    if hasattr(config, "math_fidelity"):
                        enum_type = type(config.math_fidelity)
                        config.math_fidelity = getattr(enum_type, "HiFi4")
                    if hasattr(config, "math_approx_mode"):
                        # TTNN's production large-block BMM uses APPROX=true.
                        # The softmax prefix contains only exact mul/sub/typecast
                        # SFPU operations, so it does not require an approximate
                        # transcendental; qualify both contracts together.
                        config.math_approx_mode = True
                    if hasattr(config, "fp32_dest_acc_en"):
                        config.fp32_dest_acc_en = fp32_destination
                    if hasattr(config, "unpack_to_dest_mode"):
                        import ttnn
                        if dtype_name == "bfloat16":
                            # The production graph keeps softmax probability
                            # in FP32.  TTNN's elementwise product descriptor
                            # unpacks both physical FP32 operands as Float32,
                            # not TF32.  Preserve that contract through the
                            # entire FP32 softmax-backward prefix while leaving
                            # every BF16 matmul operand on its qualified path.
                            # CB12 is the product consumed by REDUCE_ROW and
                            # must retain TTNN's normal TF32 reduction unpack.
                            # CB18 is the matmul partial-reload buffer. TTNN's
                            # BF16 BMM intentionally reloads it through the
                            # default TF32 path; marking it full-FP32 changes
                            # dV/dQ/dK bits. CB15 temporarily stages full-FP32
                            # dP before being reused for dS.
                            full_fp32 = {13, 14, 15}
                            if not probability_bf16_input:
                                full_fp32.update({0, 1})
                        else:
                            full_fp32 = {
                                # dS (CB15) and the raw vector result (CB16)
                                # return to TTNN's normal unpack path at their
                                # respective matmul/scalar boundaries.
                                0, 11, 13, 14, 15,
                            }
                        if diagnostic_fp32_probability_dv:
                            full_fp32 = {0, 11, 13, 14, 15}
                        if mixed_fp32_attention:
                            full_fp32 = {0, 11, 13, 14, 15}
                        if compiled_tt_fp32_contract:
                            full_fp32.update(original_fp32_registers(group=group,
                                terminal_bf16=prescaled_qk_root_scale is not None))
                        if (
                            len(config.unpack_to_dest_mode) == 0
                            and not probability_bf16_input
                        ):
                            for cb_index in range(64):
                                config.unpack_to_dest_mode.append(
                                    ttnn.UnpackToDestMode.UnpackToDestFp32
                                    if cb_index in full_fp32
                                    else ttnn.UnpackToDestMode.Default
                                )
            break
        return result

    operation.plan = plan
    operation.group_size = group
    operation.dtype_name = dtype_name
    operation.compiled_tt_fp32_contract = compiled_tt_fp32_contract
    operation.prescaled_query_fp32 = prescaled_query_fp32
    operation.partial_fifo_epoch_capacity = seq_capacity if partial_fifo_epoch else None
    operation.prescaled_gqa_gather_plan = gqa_gather_plan
    operation.original_register_indices = (tuple(sorted(original_fp32_registers(
        group=group, terminal_bf16=prescaled_qk_root_scale is not None)))
        if compiled_tt_fp32_contract else ())
    operation.output_tile_shape = (
        (query_heads + 2 * kv_heads) * sequence_length,
        head_dim,
    )
    operation.experimental_backend = "resident_attention_backward_v56_exact_candidate"
    return operation
