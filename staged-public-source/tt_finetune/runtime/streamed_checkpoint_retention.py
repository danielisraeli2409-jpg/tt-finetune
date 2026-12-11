"""Fit completed decoder checkpoints into the selected phase memory budget."""

from contextlib import contextmanager
from contextvars import ContextVar


_retention = ContextVar("streamed_checkpoint_retention", default=None)
PHYSICAL_CEILING_BYTES = 33_000_000_000
_PHASES = (
    "evolved_bucket_operands", "decoder_projection", "decoder_attention",
    "public_causal_loss", "public_head_logprob", "public_head_replay_backward",
    "local_replay_projection", "local_replay_attention",
)
_ATTENTION_LEAVES = (
    "input_norm", "head", "attention_residual", "q_h", "k_h", "v_h", "o_h",
)
_GATE_LEAVES = ("post_norm", "gate", "gate_h")
_UP_LEAVES = ("post_norm", "up", "up_h")
PROJECTION_PREFIX = "projection_prefix"


def _replay_graph(rows, hidden, query, kv, ff, rank, sizes, context):
    """Compare work under one explicit Blackhole cost contract, before execution."""
    from .global_memory_dataflow_planner import ReplayGraph, ReplayOperation

    # The P150a public DRAM rate is a theoretical ceiling. Matrix throughput
    # is a conservative analytical proxy for the selected HiFi4 operators.
    # Neither value is a per-request observation or a latency guarantee.
    dram_bytes_per_second = 512e9
    modeled_matmul_flops_per_second = 60e12

    def op(name, inputs, outputs, flops, traffic):
        return ReplayOperation(name, inputs, outputs, 1000 * flops / modeled_matmul_flops_per_second,
                               1000 * traffic / dram_bytes_per_second)

    def linear(name, source, out, rank_out, columns_in, columns_out):
        flops = 2 * (rows * columns_in * columns_out +
                     rows * rank * (columns_in + columns_out))
        traffic = 2 * (rows * (columns_in + columns_out + rank) +
                       columns_in * columns_out + rank * (columns_in + columns_out))
        return op(name, (source,), (out, rank_out), flops, traffic)

    causal_tile_pairs = rows * (rows + 32) // 2
    operations = (
        op("input RMS", ("input",), ("input_norm",), 5 * rows * hidden, 2 * sizes["input_norm"]),
        linear("query projection", "input_norm", "q", "q_h", hidden, query),
        linear("key projection", "input_norm", "k", "k_h", hidden, kv),
        linear("value projection", "input_norm", "v", "v_h", hidden, kv),
        op("attention input layout and position", ("q", "k", "v"), context,
           6 * rows * (query + kv), 2 * sum(sizes[name] for name in context)),
        op("causal attention", context, ("head",), 4 * query * causal_tile_pairs,
           4 * rows * (query + kv)),
        linear("attention output projection", "head", "o", "o_h", query, hidden),
        op("attention residual", ("input", "o"), ("attention_residual",),
           rows * hidden, 3 * sizes["attention_residual"]),
        op("post-attention RMS", ("attention_residual",), ("post_norm",),
           5 * rows * hidden, 2 * sizes["post_norm"]),
        linear("gate projection", "post_norm", "gate", "gate_h", hidden, ff),
        linear("up projection", "post_norm", "up", "up_h", hidden, ff),
        op("exact replay SwiGLU", ("gate", "up"), ("product",),
           8 * rows * ff, 34 * rows * ff),
        op("down projection rank", ("product",), ("down_h",),
           2 * rows * ff * rank, 2 * (rows * (ff + rank) + rank * ff)),
    )
    graph = ReplayGraph(operations, external_values=("input",), backward_reads=(
        "input", *_ATTENTION_LEAVES, *context, "post_norm", "gate", "up",
        "gate_h", "up_h", "product", "down_h",
    ))
    return graph, dram_bytes_per_second


def _plan_projection_prefix(memory, *, norm, attention, activation, transport, capacity_bytes):
    """Retain the original batched local replay's exact shared projection leaves."""
    from .streamed_compiled_replay import HEAD_RMS_SAFE_STREAMED_CONTRACT
    from .streamed_memory import _destination_dram_bytes
    from .streamed_memory_admission import PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE

    geometry = memory["initial_geometry"]
    if (not memory.get("layerwise_local_replay")
            or memory.get("replay_memory_schedule") != PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
            or memory.get("static_numerical_selection", {}).get("contract") != HEAD_RMS_SAFE_STREAMED_CONTRACT
            or geometry["batch_size"] <= 1 or not geometry["qk_norm"]
            or memory["physical_sequences"] != [geometry["sequence_length"]]):
        return None
    batch, sequence = geometry["batch_size"], geometry["sequence_length"]
    tokens = batch * sequence
    head = geometry["head_dimension"]
    query, key = geometry["query_features"], geometry["kv_features"]
    if query % head or key % head:
        return None
    shapes = {"input_norm": [tokens, geometry["hidden_features"]]}
    for role, width in (("q", query), ("k", key), ("v", key)):
        shapes[role] = [tokens, width]
        shapes[f"{role}_h"] = [tokens, geometry["physical_rank"]]
        if role != "v":
            shapes[f"{role}_norm"] = [batch, sequence, width // head, head]
    tensor_bytes = {name: _destination_dram_bytes(shape, "bfloat16") for name, shape in shapes.items()}
    reserve = geometry["layers"] * sum(tensor_bytes.values())
    phases = ["evolved_bucket_operands", "decoder_projection", "decoder_attention",
              "public_causal_loss", "local_replay_projection", "local_replay_attention"]
    totals = memory["estimated_phase_bytes"]
    phases.extend(name for name in ("public_head_logprob", "public_head_replay_backward") if name in totals)
    if not all(name in totals for name in phases):
        return None
    replay_extra = (norm.get("extra_reserve_bytes", 0) + (activation or {}).get("extra_reserve_bytes", 0)
                    + (transport or {}).get("extra_reserve_bytes", 0))
    surcharge = {
        "decoder_projection": norm.get("forward_extra_reserve_bytes", 0),
        "decoder_attention": norm.get("forward_extra_reserve_bytes", 0),
        "local_replay_projection": replay_extra,
        "local_replay_attention": replay_extra + (attention or {}).get("extra_replay_bytes", 0),
    }
    before = max(totals[name] + surcharge.get(name, 0) for name in phases)
    peak = max(memory["estimated_peak_bytes"], before + reserve)
    limit = min(capacity_bytes, memory["guarded_dram_bytes"])
    if peak > limit:
        return None
    layers = list(range(geometry["layers"]))
    return dict(kind=PROJECTION_PREFIX, layers=layers, layer_count=len(layers),
                selected={str(layer): [PROJECTION_PREFIX] for layer in layers},
                retained_leaves={str(layer): list(shapes) for layer in layers},
                shapes=shapes, bytes_per_tensor=tensor_bytes, phases=phases, reserve_bytes=reserve,
                estimated_peak_bytes=peak, capacity_bytes=limit)


def plan_checkpoint_retention(memory, *, norm, attention, activation, capacity_bytes,
                              transport=None, tail_geometries=()):
    # Retained leaves use one exact [B*S, ...] contract for every update.
    # A smaller physical batch must use the existing local recomputation.
    if tail_geometries:
        return None
    from .global_memory_dataflow_planner import Choice, Hold, Resources, plan
    from .streamed_compiled_replay import SAFE_STREAMED_CONTRACT
    from .streamed_memory import _destination_dram_bytes
    from .streamed_memory_admission import PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE

    g = memory["initial_geometry"]
    if g["batch_size"] > 1:
        return _plan_projection_prefix(memory, norm=norm, attention=attention, activation=activation,
                                       transport=transport, capacity_bytes=capacity_bytes)
    if (not memory["layerwise_local_replay"]
            or memory["replay_memory_schedule"] != PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
            or memory["static_numerical_selection"]["contract"] != SAFE_STREAMED_CONTRACT
            or g["norm_kind"] != "rms_norm" or g["qk_norm"] or g["batch_size"] != 1
            or memory["physical_sequences"] != [g["sequence_length"]]):
        return None
    if not 0 < capacity_bytes <= min(PHYSICAL_CEILING_BYTES, memory["allocatable_dram_bytes"]):
        raise ValueError("Retention budget exceeds the verified DRAM scope")
    rows, hidden, narrow = (g[name] for name in ("sequence_length", "hidden_features", "physical_rank"))
    query, kv, ff, dim = (g[name] for name in
                          ("query_features", "kv_features", "intermediate_features", "head_dimension"))
    shapes = dict(input_norm=(rows, hidden), head=(rows, query), attention_residual=(rows, hidden),
                  post_norm=(rows, hidden), gate=(rows, ff), up=(rows, ff))
    for role in ("q", "k", "v", "o", "gate", "up"):
        shapes[role + "_h"] = (rows, narrow)
    # Input and output are the existing reported checkpoint roots. The other
    # backward operands are charged as separate owners even when they alias.
    # Charge the worst rotary case for every layer, including NoPE layers.
    positional_qkv = [(1, width // dim, rows, dim) for width in (query, kv, kv)]
    # The inverse rotary destination is newly bound under the replay lease.
    rotary = [(1, 1, rows, dim)] * 2
    # Keep the separate row-major/tile layout transport in the original
    # phase estimate. No credit for the replay computation this avoids.
    phase = memory["estimated_phase_bytes"]
    baselines = {name: phase[name] for name in _PHASES if name in phase}
    for name in ("decoder_projection", "decoder_attention"):
        baselines[name] += norm.get("forward_extra_reserve_bytes", 0)
    for name in ("local_replay_projection", "local_replay_attention"):
        baselines[name] += norm.get("extra_reserve_bytes", 0) + (activation or {}).get("extra_reserve_bytes", 0)
        baselines[name] += (activation or {}).get("replay_product_extra_reserve_bytes", 0)
    baselines["local_replay_attention"] += (attention or {}).get("extra_replay_bytes", 0)
    baseline_peak = max(memory["estimated_peak_bytes"], max(baselines.values()))
    if baseline_peak >= capacity_bytes or g["layers"] <= 1:
        return None
    groups = {"attention": _ATTENTION_LEAVES, "gate": _GATE_LEAVES, "up": _UP_LEAVES}
    context = {f"attention_context_{i}": shape
               for i, shape in enumerate((*positional_qkv, *rotary))}
    groups["attention"] += tuple(context)
    owners = {**shapes, **context}
    tensor_bytes = {name: _destination_dram_bytes(shape, "bfloat16") for name, shape in owners.items()}
    graph, bandwidth = _replay_graph(rows, hidden, query, kv, ff, narrow, tensor_bytes, tuple(context))
    masks = ((), ("attention",), ("gate",), ("up",), ("gate", "up"),
             ("attention", "gate"), ("attention", "up"), ("attention", "gate", "up"))
    cuts = {}
    for selected in masks:
        values = tuple(dict.fromkeys(name for group in selected for name in groups[group]))
        operations = graph.needed(values)
        cuts["+".join(selected) or "recompute"] = (values, operations)
    layer_count = g["layers"]
    identity = memory["static_numerical_selection"]["contract"]
    choices = []
    # Layer zero retains its current independently qualified rank replay.
    for layer in range(layer_count - 1, 0, -1):
        for cut, (values, operations) in cuts.items():
            # Unchanged leaves already live on DRAM at the handoff. Allow
            # for a cold DRAM read when its later consumer uses the leaf.
            reload_ms = 1000 * sum(tensor_bytes[name] for name in values) / bandwidth
            holds = tuple(Hold(f"layer-{layer}:{name}", tensor_bytes[name],
                               layer, 2 * layer_count - layer, 0)
                          for name in values)
            choices.append(Choice(
                region=str(layer), identity=cut,
                binding_identity=identity, holds=holds,
                replay_ms=sum(max(op.device_work_ms, op.movement_ms) for op in operations),
                retained_read_write_ms=reload_ms, extra_sync_ms=sum(op.additional_sync_ms for op in operations),
                cost_is_measured=False, exact_value_generation_and_completion_proved=True,
            ))
    result = plan(Resources(capacity_bytes, baseline_peak, 8, 0, 0), choices,
                  binding_identity=identity, baseline_events=((0, baseline_peak),),
                  allow_estimated_costs=True)
    selected_rows = [row for row in result.get("selected", []) if row["holds"]]
    selected = {row["region"]: row["identity"].split("+") for row in selected_rows}
    if not selected:
        return None
    reserved = sum(value["bytes"] for row in selected_rows for value in row["holds"])
    if baseline_peak + reserved != result["memory"]["projected_peak_bytes"]:
        raise RuntimeError("Retained owners differ from the conservative common peak")
    return dict(
        layers=sorted(map(int, selected)), layer_count=layer_count, selected=selected,
        retained_leaves={row["region"]: [name for name in cuts[row["identity"]][0] if name in shapes]
                         for row in selected_rows},
        shapes={name: list(shape) for name, shape in shapes.items()},
        phases=list(baselines), bytes_per_tensor=tensor_bytes, reserve_bytes=reserved,
        estimated_peak_bytes=baseline_peak + reserved,
        capacity_bytes=capacity_bytes, base_phase_bytes=baselines,
        estimate=dict(scope="Analytical replay comparison. No per-configuration profiling.",
                      search=result["search"], replay_by_cut={
                          name: dict(retained_tensors=list(values), reachable_operations=[op.name for op in ops],
                                     estimated_replay_ms=sum(op.duration_ms for op in ops))
                          for name, (values, ops) in cuts.items()},
                      predicted_saved_region_ms=result["predicted_saved_region_ms"],
                      common_peak_conditions_proved=result["common_peak_conditions_proved"]),
    )


@contextmanager
def checkpoint_retention_scope(plan):
    usage = dict(retained=0, reused=0)
    token = _retention.set((plan, usage) if plan is not None else None)
    try:
        yield usage
    finally:
        _retention.reset(token)


def retention_plan():
    state = _retention.get()
    return None if state is None else state[0]


def retain_reported_layer(index):
    plan = retention_plan()
    return plan is not None and index in plan["layers"]


def retained_groups(index):
    plan = retention_plan()
    return () if plan is None else tuple(plan["selected"].get(str(index), ()))


def retained_leaves(index):
    plan = retention_plan()
    return () if plan is None else tuple(plan["retained_leaves"].get(str(index), ()))


def count_checkpoint(action):
    _, usage = _retention.get()
    usage[action] += 1


def checkpoint_for_retention(owner, checkpoints, context, source, output):
    """Take only the typed leaf operands required by the existing adjoints."""
    from .streamed_safe_attention import SafeStreamedCompiledAttention

    plan = retention_plan()
    if plan and plan.get("kind") == PROJECTION_PREFIX:
        prefix = {name: checkpoints[name] for name in retained_leaves(owner.state.layer)}
        validate_projection_prefix(prefix, source)
        count_checkpoint("retained")
        return {"input": source, "output": output, **prefix}, None
    if (not retain_reported_layer(owner.state.layer)
            or type(owner.compiled_attention) is not SafeStreamedCompiledAttention
            or context is None or context._compiled_replay
            or context._position_mode != owner.position_mode):
        raise RuntimeError("Retention requires the completed safe reported attention owner")
    reserved = {name: checkpoints[name] for name in retained_leaves(owner.state.layer)}
    if any(value.device != source.device or value.dtype != source.dtype
           or list(value.shape) != plan["shapes"][name] for name, value in reserved.items()):
        raise ValueError("Reported backward checkpoint changed its BF16 storage contract")
    saved = {"input": source, "output": output, **reserved}
    if "attention" not in retained_groups(owner.state.layer):
        count_checkpoint("retained")
        return saved, None
    attention = owner.shape
    s, d = attention.sequence_length, attention.head_dim
    q, k, v, *rope = context.saved_tensors
    shapes = [(1, attention.query_heads, s, d), (1, attention.kv_heads, s, d)]
    pairs = list(zip((q, k, v), (shapes[0], shapes[1], shapes[1]), strict=True))
    if owner.position_mode != "none":
        cosine, sine, arena = rope
        pairs += [(cosine, (1, 1, s, d)), (sine, (1, 1, s, d)),
                  (arena, ((attention.query_heads + attention.kv_heads) * s, d))]
    elif rope:
        raise RuntimeError("NoPE checkpoint unexpectedly owns rotary storage")
    if any(value.device != source.device or value.dtype != source.dtype or tuple(value.shape) != shape
           for value, shape in pairs):
        raise ValueError("Reported attention checkpoint exceeds its typed retention reservation")
    if rope:
        context.saved_tensors = context.saved_tensors[:-1]
    count_checkpoint("retained")
    return saved, context


def validate_projection_prefix(prefix, source):
    import torch

    plan = retention_plan()
    shapes = plan["shapes"] if plan is not None and plan.get("kind") == PROJECTION_PREFIX else {}
    if (not shapes or shapes.keys() != prefix.keys()
            or source.device.type != "xla" or source.dtype != torch.bfloat16
            or any(not isinstance(value, torch.Tensor) or value.device != source.device
                   or value.dtype != source.dtype or list(value.shape) != shapes[name]
                   for name, value in prefix.items())):
        raise ValueError("Retained projection operands differ from the selected typed geometry")
