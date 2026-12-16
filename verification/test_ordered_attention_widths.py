"""Test actual grouped training owners, shape guards and conservative width selection."""
from types import SimpleNamespace
from copy import deepcopy

import pytest

from tt_finetune.kernels.original_ordered_attention.selection import (
    REFERENCE, choose, bound_ordered_attention, actual_replay_reserve,
    width_scope, resolve_attention, causal_packet_route,
)


def memory(widths, limit=4*1024**3):
    return dict(static_numerical_selection=dict(reference_family=REFERENCE, query_chunk_tokens=128,
                layerwise_local_replay=True, physical_sequence_buckets=list(widths)),
                physical_sequences=list(widths), initial_geometry=dict(batch_size=1,
                query_features=4096, head_dimension=128, kv_features=1024,
                sequence_length=max(widths)), guarded_dram_bytes=limit, estimated_peak_bytes=512**2,
                estimated_phase_bytes=dict(local_replay_attention=256**2, local_replay_projection=512**2))


def test_fixed_policy_and_rejected_widths():
    assert choose(memory([512]))["causal_packets"]
    mixed = choose(memory([1088]))
    assert mixed["row_reduction_dispatch"] is True
    assert not mixed["causal_packets"] and not mixed.get("causal_dq_only")
    assert choose(memory([1088], mixed["estimated_peak_bytes"] - 1)) is None
    assert choose(memory([128, 512], 512**2)) is None
    for name, changed in (("reference_family", "other"), ("physical_sequence_buckets", [512])):
        request = memory([128, 512])
        request["static_numerical_selection"][name] = changed
        assert choose(request) is None


def test_aggregate_budget_and_alias_scope():
    widths = [512, 1088, 2112, 3168]
    request = memory(widths)
    original = deepcopy(request)
    full = choose(request)
    assert request == original
    assert sorted(map(int, full["by_width"])) == [512, 1088, 2112, 3168]
    assert full["extra_replay_bytes"] == sum(p["extra_replay_bytes"] for p in full["by_width"].values())
    smaller = choose(memory(widths, full["estimated_peak_bytes"]-1))
    assert sorted(map(int, smaller["by_width"])) == [1088, 2112, 3168]
    desc = SimpleNamespace(**request["initial_geometry"])
    with bound_ordered_attention(full) as counters:
        assert actual_replay_reserve(desc, widths, 256**2) == full["extra_replay_bytes"]
        with pytest.raises(ValueError):
            actual_replay_reserve(desc, widths[1:], 256**2)
        with pytest.raises(ValueError):
            with width_scope(320):
                pass
        for length in (3168, 1088, 2112, 512, 1088):
            with width_scope(length):
                ordered = resolve_attention(1, 32, 8, length, 128, 128, 128**-0.5)
                assert ordered.tail_tokens == length % 128
                assert causal_packet_route(None, None) is (None if length == 1088 else False)
                with pytest.raises(ValueError):
                    resolve_attention(1, 32, 8, length+32, 128, 128, 128**-0.5)
        assert counters["layer_calls"] == 5
        assert counters["guarded_kv_calls"] == 0
    assert resolve_attention(1, 32, 8, 512, 128, 128, 128**-0.5) is None


@pytest.mark.parametrize("tokens,heads,width", [(672,16,128), (544,16,128), (1088,32,128), (416,9,64)])
def test_mixed_epoch_dispatch_preserves_both_native_helpers(tokens, heads, width):
    from tt_finetune.kernels.original_ordered_attention.execution import (
        OrderedAttention, plans, tail_plan, TransportRowCorrection, TransportStatistics,
        ReaderTransportBackward, QueryChunkGeometry,
    )
    from tt_finetune.kernels.original_ordered_attention.partial_epoch import PrefixResidentQueryEpochKV
    from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
    from dataclasses import replace

    def helper(src, name):
        marker = "void " + name + "() {"
        assert src.count(marker) == 1
        start = src.index(marker)
        return src[start:block_end(src, start+len(marker)-1)]

    g = QueryChunkGeometry(1, heads, tokens, width, query_tokens=128, score_scale=width**-0.5)
    run = OrderedAttention(g)
    stats, corr, dq, kv = plans(run)
    assert type(kv) is PrefixResidentQueryEpochKV and kv.epochs == tokens//128
    suffix = replace(g, query_tokens=tokens%128, query_start=tokens-tokens%128)
    assert tail_plan(run).geometry == suffix
    assert g.k_phase("qk") != suffix.k_phase("qk")
    for plan, make in [(stats, TransportStatistics), (corr, lambda q: TransportRowCorrection(q,"row_correction")),
                       (dq, lambda q: ReaderTransportBackward(q, "dq"))]:
        actual = plan.program()
        src = actual["kernels"][1]["cpp_source"]
        assert f">= {(tokens-tokens%128)//32}u)" in src
        for epoch, label in [(g, ""), (suffix, "_tail")]:
            ref = make(epoch).program()["kernels"][1]["cpp_source"]
            for name in (("score_tile",) if plan is stats else ("score_tile","probability_gradient")):
                assert helper(src,name+label).replace(name+label,name) == helper(ref,name)
