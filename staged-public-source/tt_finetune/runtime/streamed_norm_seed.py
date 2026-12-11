"""Scope the historical tiny-tag DPS initializer to long layerwise RMSNorm VJPs."""

from contextlib import contextmanager
from contextvars import ContextVar


_SCOPE = ContextVar("original_layerwise_norm_seed", default=None)
_NORM_INPUTS = frozenset({"q", "k", "input"})
_FORWARD_HEAD_NORMS = frozenset({"q_norm", "k_norm"})
_MIN_SEED_BYTES = 128 * 1024
# Restrict the experiment to high per-layer transfer volume. Short geometry
# regressed with universal padding even though the destination words matched.
_MIN_LAYER_BYTES = 128 * 1024 * 1024
_ROWS_PER_CHUNK = 110 * 32


def plan_streamed_norm_seeds(memory):
    """Preserve the original fit guard with a separate pad-reservation estimate."""
    geometry = memory.get("initial_geometry", {})
    dimensions = tuple(geometry.get(key) for key in (
        "sequence_length", "hidden_features", "query_features", "kv_features", "head_dimension",
    ))
    qk_norm = geometry.get("qk_norm")
    batch = geometry.get("batch_size")
    if (not memory.get("layerwise_local_replay") or type(batch) is not int or batch <= 0
            or (batch > 1 and qk_norm is not True)
            or geometry.get("norm_kind") != "rms_norm" or type(qk_norm) is not bool
            or not all(type(value) is int and value > 0 and value % 32 == 0 for value in dimensions)):
        return {"selected": False, "reason": "original layerwise RMSNorm geometry required"}
    sequence, hidden, query, key, head = dimensions
    if batch > 1 and memory.get("physical_sequences") != [sequence]:
        return {"selected": False, "reason": "batched RMSNorm seed reservation needs one fixed physical bucket"}
    tokens = batch * sequence
    if qk_norm:
        if query % head or key % head:
            return {"selected": False, "reason": "Q/K norm requires complete heads"}
        norm_shapes = ((tokens * (query // head), head), (tokens * (key // head), head),
                       (tokens, hidden))
    else:
        if memory.get("physical_sequences") != [sequence]:
            return {"selected": False, "reason": "decoder RMSNorm seeds need one fixed physical bucket"}
        norm_shapes = ((sequence, hidden), (sequence, hidden))
    layer_bytes = 6 * sum(rows * width for rows, width in norm_shapes)
    if layer_bytes < _MIN_LAYER_BYTES:
        return {"selected": False, "reason": "insufficient per-layer norm seed traffic",
                "original_bytes_per_layer": layer_bytes}
    # Hold one additional full copy of the CPU-sized destinations plus a
    # separate bank-rounded allowance per pad input and destination. Do not
    # credit any physical savings from the new initialization graph.
    seed_count = 2 * sum((rows + _ROWS_PER_CHUNK - 1) // _ROWS_PER_CHUNK for rows, _ in norm_shapes)
    extra = layer_bytes + seed_count * (128 * 1024)
    phases = memory.get("estimated_phase_bytes", {})
    projection = phases.get("local_replay_projection")
    attention = phases.get("local_replay_attention")
    peak = memory.get("estimated_peak_bytes")
    guard = memory.get("guarded_dram_bytes")
    if not all(type(value) is int and value > 0 for value in (projection, attention, peak, guard)):
        return {"selected": False, "reason": "original physical phase budgets unavailable"}
    candidate_peak = max(peak, projection + extra, attention + extra)
    if candidate_peak > guard:
        return {"selected": False, "reason": "pad reserve exceeds original DRAM guard",
                "estimated_peak_bytes": candidate_peak, "guarded_dram_bytes": guard}
    plan = {"selected": True, "policy": "original_layerwise_large_norm_device_pad",
            "original_bytes_per_layer": layer_bytes, "min_destination_bytes": _MIN_SEED_BYTES,
            "extra_reserve_bytes": extra, "estimated_peak_bytes": candidate_peak,
            "guarded_dram_bytes": guard}
    from .streamed_memory_admission import PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
    forward_phases = (phases.get("decoder_projection"), phases.get("decoder_attention"))
    compact = (memory.get("replay_memory_schedule") == PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE
               and all(type(size) is int and size > 0 for size in forward_phases))
    if qk_norm and compact and memory.get("physical_sequences") == [sequence]:
        head_shapes = norm_shapes[:2]
        forward_bytes = 2 * sum(rows * width for rows, width in head_shapes)
        pads = sum((rows + _ROWS_PER_CHUNK - 1) // _ROWS_PER_CHUNK for rows, _ in head_shapes)
        forward_extra = forward_bytes + pads * (128 * 1024)
        combined_peak = max(peak, *(size + forward_extra for size in forward_phases),
                            projection + extra + forward_extra, attention + extra + forward_extra)
        if combined_peak <= guard:
            plan.update(forward_extra_reserve_bytes=forward_extra,
                        extra_reserve_bytes=extra + forward_extra,
                        estimated_peak_bytes=combined_peak)
            _plan_projection_seeds(plan, geometry, tokens, forward_phases, projection, attention)
            _plan_remaining_seeds(plan, geometry, tokens, forward_phases, projection, attention)
            _plan_activation_seeds(plan, geometry, tokens, forward_phases, projection, attention)
    if not qk_norm:
        plan["decoder_norm_seeds"] = {
            f"backward.{role}.{start}.{destination}": [min(_ROWS_PER_CHUNK, sequence - start), hidden]
            for role in ("input", "post")
            for start in range(0, sequence, _ROWS_PER_CHUNK)
            for destination in ("rstd", "dx")
        }
        if compact:
            plan["forward_extra_reserve_bytes"] = 0
            _plan_projection_seeds(plan, geometry, sequence, forward_phases, projection, attention)
            _plan_remaining_seeds(plan, geometry, sequence, forward_phases, projection, attention)
            _plan_activation_seeds(plan, geometry, sequence, forward_phases, projection, attention)
    return plan


def _plan_projection_seeds(plan, geometry, tokens, forward_phases, projection, attention):
    # Only the compact layer lifetime above can use a one-layer allowance.
    hidden, query, key, intermediate = (geometry.get(name) for name in
        ("hidden_features", "query_features", "kv_features", "intermediate_features"))
    if type(intermediate) is not int or intermediate <= 0 or intermediate % 32:
        return
    output_widths = dict(q=query, k=key, v=key, o=hidden,
                         gate=intermediate, up=intermediate, down=hidden)
    forward = {f"{role}.output": [tokens, width, 2] for role, width in output_widths.items()}
    input_widths = dict.fromkeys(output_widths, hidden)
    input_widths.update(o=query, down=intermediate)
    backward = {f"backward.{role}.dx": [tokens, width, 2] for role, width in input_widths.items()}
    backward["backward.activation_pair.streamed"] = [2 * tokens, intermediate, 2]
    forward_bytes = sum(rows * width * size for rows, width, size in forward.values())
    backward_bytes = sum(rows * width * size for rows, width, size in backward.values())
    if forward_bytes + backward_bytes < _MIN_LAYER_BYTES:
        return
    _admit_more_seeds(plan, "projection_seeds", forward, backward, forward_phases, projection, attention)


def _plan_remaining_seeds(plan, geometry, tokens, forward_phases, projection, attention):
    if "projection_seeds" not in plan:
        return
    hidden, query, key, head = (geometry[name] for name in
        ("hidden_features", "query_features", "kv_features", "head_dimension"))
    forward = {
        "attention_residual": [tokens, hidden, 2],
        "output": [tokens, hidden, 2],
    }
    if type(geometry.get("rotary_layers")) is int and geometry["rotary_layers"] > 0:
        forward["inverse_rope"] = [tokens * ((query + key) // head), head, 2]
    backward = {
        "backward.residual": [tokens, hidden, 2],
        "backward.input": [tokens, hidden, 2],
    }
    for row in range(0, tokens, _ROWS_PER_CHUNK):
        rows = min(tokens - row, _ROWS_PER_CHUNK)
        for name in ("input_norm", "post_norm"):
            forward[f"{name}.{row}"] = [rows, hidden, 2]
        backward[f"backward.post.{row}.rstd"] = [rows, hidden, 4]
        backward[f"backward.post.{row}.dx"] = [rows, hidden, 2]
    _admit_more_seeds(plan, "decoder_seeds", forward, backward, forward_phases, projection, attention)


def _plan_activation_seeds(plan, geometry, tokens, forward_phases, projection, attention):
    if "decoder_seeds" not in plan:
        return
    width = geometry["intermediate_features"]
    block_rows = (110 * 32 // (width // 32)) * 32
    if block_rows < 32:
        return
    # These chunks are shared by the reported and compiled replay paths.
    # Reserve the padded destinations for one live layer in each phase.
    forward = {f"product.{start}": [min(tokens - start, block_rows), width, 2]
               for start in range(0, tokens, block_rows)}
    _admit_more_seeds(plan, "activation_seeds", forward, {}, forward_phases, projection, attention)


def _admit_more_seeds(plan, category, forward, backward, forward_phases, projection, attention):
    forward_extra = sum(rows * width * size + 128 * 1024 for rows, width, size in forward.values())
    backward_extra = sum(rows * width * size + 128 * 1024 for rows, width, size in backward.values())
    reported = plan["forward_extra_reserve_bytes"] + forward_extra
    replay = plan["extra_reserve_bytes"] + forward_extra + backward_extra
    peak = max(plan["estimated_peak_bytes"], *(size + reported for size in forward_phases),
               projection + replay, attention + replay)
    if peak <= plan["guarded_dram_bytes"]:
        plan.update({category: {**forward, **backward}},
                    forward_extra_reserve_bytes=reported, extra_reserve_bytes=replay,
                    estimated_peak_bytes=peak)


@contextmanager
def streamed_norm_seed_scope(plan):
    usage = {"initialized": 0, "original_seed_bytes": 0, "tag_seed_bytes": 0}
    if any(f"{kind}_seeds" in plan for kind in ("projection", "decoder", "activation")):
        usage["additional_scratch_initialized"] = 0
        usage["additional_scratch_original_bytes"] = 0
    token = _SCOPE.set((plan, usage) if plan["selected"] else None)
    try:
        yield usage
    finally:
        _SCOPE.reset(token)


def streamed_norm_seed_shape(owner, name, shape, dtype):
    """Return the legacy shape or the historical 32-word tag upload shape."""
    scope = _SCOPE.get()
    if scope is None or owner.device.type != "xla":
        return shape
    import torch

    plan, usage = scope
    phase, _, suffix = name.partition(".")
    kind, _, leaf = suffix.partition(".")
    row, _, destination = leaf.partition(".")
    decoder_shapes = plan.get("decoder_norm_seeds")
    additional = next((plan[f"{owner}_seeds"][name] for owner in ("projection", "decoder", "activation")
                       if name in plan.get(f"{owner}_seeds", {})), None)
    sizes = {"rstd": (torch.float32, 4), "dx": (torch.bfloat16, 2)}
    if additional is not None:
        rows, width, word_bytes = additional
        if (rows, width) != tuple(shape):
            return shape
        typed = sizes["rstd" if word_bytes == 4 else "dx"]
    elif decoder_shapes is not None:
        if decoder_shapes.get(name) != list(shape):
            return shape
        typed = sizes.get(destination)
    elif phase in _FORWARD_HEAD_NORMS and suffix.isdecimal() and plan.get("forward_extra_reserve_bytes", 0):
        typed = sizes["dx"]
    else:
        typed = (sizes.get(destination)
                 if phase == "backward" and kind in _NORM_INPUTS and row.isdecimal() else None)
    if (typed is None or dtype != typed[0] or len(shape) != 2
            or not all(type(n) is int and n > 0 and n % 32 == 0 for n in shape)):
        return shape
    bytes_needed = shape[0] * shape[1] * typed[1]
    if bytes_needed < _MIN_SEED_BYTES:
        return shape
    usage["initialized"] += 1
    usage["original_seed_bytes"] += bytes_needed
    usage["tag_seed_bytes"] += 32 * typed[1]
    if additional is not None:
        usage["additional_scratch_initialized"] += 1
        usage["additional_scratch_original_bytes"] += bytes_needed
    return (1, 32)


def norm_seed_reserve():
    scope = _SCOPE.get()
    return scope[0]["extra_reserve_bytes"] if scope is not None else 0


def reported_norm_seed_reserve():
    scope = _SCOPE.get()
    return scope[0].get("forward_extra_reserve_bytes", 0) if scope is not None else 0
