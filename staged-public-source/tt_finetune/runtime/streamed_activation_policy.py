"""Admit the original bounded-FIFO SwiGLU adjoint in a layerwise replay."""

from contextlib import contextmanager
from contextvars import ContextVar

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes


_ACTIVE = ContextVar("streamed_swiglu_backward", default=None)


def plan_streamed_swiglu_backward(memory, *, attention, norm_reserve_bytes):
    import torch

    g = memory["initial_geometry"]
    batch, sequence, width = (g[key] for key in ("batch_size", "sequence_length", "intermediate_features"))
    rows = batch * sequence
    # Keep the original local-geometry threshold. Use the full tensor only
    # when several bounded calls would otherwise slice and reassemble it.
    old_rows = (110 * 32 // (width // 32)) * 32 if width >= 32 else 0
    if (not memory.get("layerwise_local_replay") or memory["physical_sequences"] != [sequence]
            or not old_rows or rows <= 2 * old_rows or width % 32 or rows % 32
            or (rows // 32) * (width // 32) >= 2**31 or 2 * rows >= 2**31):
        return None
    # Charge the full pair seed, functional result, transport copy and two
    # split consumers on top of the legacy workspace. No alias/retirement
    # credit. Readers consume at most two tiles per input per worker.
    plane = tiled_interleaved_dram_bytes(
        (rows, width), torch.bfloat16, bank_count=8, alignment_bytes=64)
    reserve = 8 * plane
    phases = memory["estimated_phase_bytes"]
    grouped = attention["extra_replay_bytes"] if attention is not None else 0
    peak = max(memory["estimated_peak_bytes"],
               phases["local_replay_projection"] + norm_reserve_bytes + reserve,
               phases["local_replay_attention"] + norm_reserve_bytes + grouped + reserve)
    if peak > memory["guarded_dram_bytes"]:
        return None
    plan = dict(rows=rows, width=width, legacy_calls=(rows+old_rows-1)//old_rows,
                extra_reserve_bytes=reserve, estimated_peak_bytes=peak,
                guarded_dram_bytes=memory["guarded_dram_bytes"])
    from .streamed_memory_admission import PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE

    if (batch == 1 and plan["legacy_calls"] >= 8
            and memory.get("replay_memory_schedule") == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE):
        # The original composed TTNN replay uses three FP32 planes and one
        # BF16 plane. Charge three more BF16 planes for output, layout and
        # completion, in addition to existing scratch for the whole layer.
        replay_rows = rows
        replay_reserve = 10 * plane
        replay_peak = max(peak,
            phases["local_replay_projection"] + norm_reserve_bytes + reserve + replay_reserve,
            phases["local_replay_attention"] + norm_reserve_bytes + grouped + reserve + replay_reserve)
        if replay_peak <= plan["guarded_dram_bytes"]:
            plan.update(replay_product_rows=replay_rows,
                        replay_product_extra_reserve_bytes=replay_reserve,
                        estimated_peak_bytes=replay_peak)
    return plan


@contextmanager
def streamed_swiglu_backward_scope(plan):
    usage = {"selected_calls": 0, "coalesced_replay_calls": 0}
    token = _ACTIVE.set((plan, usage) if plan is not None else None)
    try:
        yield usage
    finally:
        _ACTIVE.reset(token)


def select_streamed_swiglu_backward(device, rows, width):
    state = _ACTIVE.get()
    if state is None or device.type != "xla":
        return False
    plan, usage = state
    if (rows, width) != (plan["rows"], plan["width"]):
        return False
    usage["selected_calls"] += 1
    return True


def coalesced_replay_rows(device, rows, width):
    state = _ACTIVE.get()
    if state is None or device.type != "xla":
        return None
    plan, _ = state
    if (rows, width) != (plan["rows"], plan["width"]):
        return None
    return plan.get("replay_product_rows")


def record_coalesced_replay():
    _, usage = _ACTIVE.get()
    usage["coalesced_replay_calls"] += 1


def streamed_swiglu_backward_reserve(geometry, physical_sequences):
    state = _ACTIVE.get()
    if state is None:
        return 0
    plan, _ = state
    if (list(physical_sequences) != [geometry.sequence_length]
            or (geometry.batch_size * geometry.sequence_length, geometry.intermediate_features)
               != (plan["rows"], plan["width"])):
        return 0
    return plan["extra_reserve_bytes"] + plan.get("replay_product_extra_reserve_bytes", 0)
