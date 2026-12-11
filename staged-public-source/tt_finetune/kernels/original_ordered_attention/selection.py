"""Bind grouped attention to the original layerwise replay memory phase."""

from contextlib import contextmanager
from contextvars import ContextVar

from ..tt_lang_two_axis_query_chunk import QueryChunkGeometry
from .execution import OrderedAttention, plans, tail_plan
from .group_reduction import FP32GroupReduce

_active = ContextVar("original_ordered_attention", default=None)
REPLAY_PHASE = "local_replay_attention"
REFERENCE = "unmodified_original_TT_safe_streamed_FP32_query_chunks"


def _geometry(batch, query_width, head_width, sequence, chunk):
    return [batch, query_width // head_width, sequence, head_width, chunk]


def choose(memory, norm_reserve_bytes=0):
    numerical = memory["static_numerical_selection"]
    if numerical.get("reference_family") != REFERENCE:
        return None
    observed = memory["initial_geometry"]
    batch, sequence, width, query_width = (observed[name] for name in
        ("batch_size", "sequence_length", "head_dimension", "query_features"))
    chunk = numerical["query_chunk_tokens"]
    kv_width = observed["kv_features"]
    if (type(batch) is not int or batch <= 0 or not width or query_width % width
            or sequence <= chunk or kv_width % width or not kv_width
            or memory["physical_sequences"] != [sequence]
            or (batch > 1 and numerical.get("layerwise_local_replay") is not True)):
        return None
    # The existing batched layer owns its original B-wide projection,
    # positioning and reported forward. Its local replay/adjoint delegates
    # are serial and each is physically B1.
    geometry = _geometry(1, query_width, width, sequence, chunk)
    try:
        candidate = OrderedAttention(QueryChunkGeometry(*geometry[:4], query_tokens=chunk,
                                                       score_scale=width**-0.5))
        components = plans(candidate)
        _, _, dq, _ = components
        if candidate.tail_tokens:
            for plan in (*components, tail_plan(candidate)):
                program = plan.program()
                if sum(cb["total_size"] for cb in program["cb_configs"]) + 131072 > 1395968:
                    return None
    except ValueError:
        return None
    phases = memory["estimated_phase_bytes"]
    kv_heads = kv_width // width
    group_extra = 0
    if kv_heads != geometry[1]:
        try:
            reduce = FP32GroupReduce(batch, geometry[1], kv_heads, sequence, width)
        except ValueError:
            return None
        # Two additional owners with explicit room for their layout handoffs.
        group_extra = 4 * 4 * reduce.output_shape[0] * reduce.output_shape[1]
    # Retain another complete destination bank for the device pad results.
    extra = candidate.extra_replay_reserve + candidate.extra_replay_reserve // 2 + group_extra
    from .causal_owners import qualify_dq, qualify_plans
    from .column_packet_DQ_4900 import ColumnPacketDQ
    from .streamed_bound_scan_5018 import StreamedBoundKV

    causal = causal_dq_only = False
    selected_dq = selected_kv = None
    try:
        selected_dq, selected_kv = qualify_plans(dq.geometry, candidate.geometry)
    except ValueError:
        if candidate.tail_tokens:
            try:
                selected_dq = qualify_dq(dq.geometry)
            except ValueError:
                pass
            else:
                causal_dq_only = True
    else:
        causal = True
        extra += 65536  # Original one-tile guard directory with bank/layout reserve.
    # Destination banks for completed examples can survive until the layer
    # retires. Budget each delegate's full extra reservation conservatively.
    extra *= batch
    replay = phases[REPLAY_PHASE] + extra + norm_reserve_bytes
    peak = max(memory["estimated_peak_bytes"], replay,
               phases["local_replay_projection"] + norm_reserve_bytes)
    if peak > memory["guarded_dram_bytes"]:
        return None
    correction_policy = {}
    reduction = components[0].normalization_reduction
    if (causal and candidate.tail_tokens == 0 and reduction.large
            and sequence // 32 >= 4 * reduction.pass_tiles):
        from .guarded_row_correction import DIRECTORY_RESERVE_BYTES, qualify_row_correction

        # Amortize the invocation-private V scan across long score rows.
        # Admit its directory in addition to the independent dK/dV one.
        reserve = batch * DIRECTORY_RESERVE_BYTES
        if replay + reserve <= memory["guarded_dram_bytes"]:
            try:
                qualify_row_correction(components[1].geometry, kv_heads)
            except ValueError:
                pass
            else:
                correction_policy = dict(guarded_row_correction=True,
                                         row_correction_directory_reserve_bytes=reserve)
                extra += reserve
                replay += reserve
                peak = max(peak, replay)
    dq_policy = {}
    if causal and isinstance(selected_dq, ColumnPacketDQ):
        from .guarded_column_dq import qualify_guarded_dq
        from .guarded_row_correction import DIRECTORY_RESERVE_BYTES

        reserve = batch * DIRECTORY_RESERVE_BYTES
        if replay + reserve <= memory["guarded_dram_bytes"]:
            try:
                qualify_guarded_dq(selected_dq.geometry)
            except ValueError:
                pass
            else:
                dq_policy = dict(guarded_dq_suffix=True, dq_directory_reserve_bytes=reserve)
                extra += reserve
                replay += reserve
                peak = max(peak, replay)
    expand_policy = {}
    if batch > 1 and kv_heads < geometry[1] and causal and sequence % 32 == 0 and width % 32 == 0:
        from ...runtime.streamed_memory import _destination_dram_bytes
        # Charge both K/V conversions, their raw outputs, and an additional
        # full layout owner for every tensor of an active example.
        compact = _destination_dram_bytes((kv_heads * sequence, width), "float32")
        expanded = _destination_dram_bytes((geometry[1] * sequence, width), "float32")
        expansion_reserve = batch * 4 * (compact + expanded)
        expanded_peak = max(peak, replay + expansion_reserve)
        if expanded_peak <= memory["guarded_dram_bytes"]:
            expand_policy = dict(kv_page_expansion=True, kv_page_expansion_bytes=expansion_reserve)
            extra += expansion_reserve
            peak = expanded_peak
    return dict(geometry=geometry, kv_heads=kv_heads, extra_replay_bytes=extra, causal_packets=causal,
                **({"causal_dq_only": True} if causal_dq_only else {}),
                **({"independent_column_dq": True} if isinstance(selected_dq, ColumnPacketDQ) else {}),
                **({"streamed_kv_bound_scan": True} if isinstance(selected_kv, StreamedBoundKV) else {}),
                **({"serial_example_replay_batch": batch} if batch > 1 else {}),
                **({"original_tail_query_tokens": candidate.tail_tokens} if candidate.tail_tokens else {}),
                guarded_dram_bytes=memory["guarded_dram_bytes"], estimated_peak_bytes=peak,
                **correction_policy, **dq_policy, **expand_policy)


@contextmanager
def bound_ordered_attention(selection):
    usage = {"layer_calls": 0, "tag_seed_bytes": 0, "full_seed_bytes_avoided": 0,
             "causal_packet_dq_calls": 0, "guarded_kv_calls": 0,
             "guarded_kv_noc_status": "unchecked"}
    token = _active.set((selection, usage) if selection is not None else None)
    try:
        yield usage
    finally:
        _active.reset(token)


def actual_replay_reserve(geometry, sequences, additional):
    active = _active.get()
    if active is None:
        return 0
    policy, _ = active
    sequence = geometry.sequence_length
    actual = _geometry(1, geometry.query_features, geometry.head_dimension,
                       sequence, policy["geometry"][-1])
    if (actual != policy["geometry"] or tuple(sequences) != (sequence,)
            or geometry.batch_size != policy.get("serial_example_replay_batch", 1)
            or geometry.kv_features != policy["kv_heads"] * geometry.head_dimension):
        raise ValueError("Actual ordered attention geometry differs from its replay memory plan")
    if additional + policy["extra_replay_bytes"] > policy["guarded_dram_bytes"]:
        from tt_finetune.errors import TTOutOfMemoryError
        raise TTOutOfMemoryError("Actual ordered attention exceeds its guarded replay memory")
    return policy["extra_replay_bytes"]


def resolve_attention(batch, heads, kv_heads, sequence, width, chunk, scale):
    active = _active.get()
    if active is None:
        return None
    policy, usage = active
    if [batch, heads, sequence, width, chunk] != policy["geometry"] or kv_heads != policy["kv_heads"]:
        raise ValueError("Ordered attention does not match the admitted physical replay geometry")
    execution = OrderedAttention(QueryChunkGeometry(
        batch, heads, sequence, width, query_tokens=chunk, score_scale=scale))
    usage["layer_calls"] += 1
    return execution


def use_ordered_kv_page_expansion():
    active = _active.get()
    if active is None or not active[0].get("kv_page_expansion"):
        return False
    usage = active[1]
    usage["kv_page_expansion_calls"] = usage.get("kv_page_expansion_calls", 0) + 1
    return True


def compact_attention_seed(owner, name, shape, dtype):
    active = _active.get()
    if active is None or owner.device.type != "xla" or not name.startswith("backward.safe_streamed.ordered."):
        return shape
    import torch

    _, usage = active
    if dtype != torch.float32 or len(shape) != 2 or any(side <= 0 or side % 32 for side in shape):
        raise ValueError("Ordered attention DPS seed lacks its exact FP32 tile-aligned shape")
    usage["full_seed_bytes_avoided"] += shape[0] * shape[1] * 4
    usage["tag_seed_bytes"] += 128
    return (1, 32)


def causal_packet_route(device, ready):
    active = _active.get()
    if active is None:
        return None
    selection, usage = active
    if selection.get("independent_column_dq"):
        usage["independent_column_dq_calls"] = usage.get("independent_column_dq_calls", 0) + 1
    if selection.get("causal_dq_only"):
        usage["causal_packet_dq_calls"] += 1
        return False
    if not selection["causal_packets"]:
        return None
    if usage["guarded_kv_noc_status"] == "unchecked":
        from .causal_owners import live_topology_status
        usage["guarded_kv_noc_status"] = live_topology_status(device, ready)
    guarded = usage["guarded_kv_noc_status"] == "verified_original_110_worker_map"
    usage["causal_packet_dq_calls"] += 1
    usage["guarded_kv_calls"] += int(guarded)
    return guarded


def use_guarded_row_correction(physical_topology_verified):
    active = _active.get()
    if (physical_topology_verified is not True or active is None
            or active[0].get("guarded_row_correction") is not True):
        return False
    usage = active[1]
    usage["guarded_row_correction_calls"] = usage.get("guarded_row_correction_calls", 0) + 1
    return True


def use_guarded_dq_suffix(physical_topology_verified):
    active = _active.get()
    if (not physical_topology_verified or active is None
            or active[0].get("guarded_dq_suffix") is not True):
        return False
    _, usage = active
    usage["guarded_dq_suffix_calls"] = usage.get("guarded_dq_suffix_calls", 0) + 1
    return True
