"""Original bounded causal packet owners and per-process topology evidence."""

from functools import lru_cache
import json

from ..tt_lang_two_axis_query_chunk import build_query_chunk
from ..tt_lang_attention_softmax_contract import FP32AttentionSoftmaxReduction
from .causal_DQ_zero_exponential_4894 import CausalDQZeroExponential
from .column_packet_DQ_4900 import ColumnPacketDQ
from .column_packet_KV_4986 import ColumnPacketKV
from .guarded_KV_prefix_builder_4800 import build as build_guarded_kv
from .peer_L1_explicit_source_3391 import MAP
from .streamed_bound_scan_5018 import StreamedBoundKV


def _require_l1_budget(plan):
    total = sum(cb["total_size"] for cb in plan.program()["cb_configs"])
    if total + 131072 > 1395968:
        raise ValueError("Original Blackhole causal packet exceeds the L1 guard")


@lru_cache(maxsize=4)
def qualify_dq(query):
    reduction = FP32AttentionSoftmaxReduction(query.tokens)
    # The independent-column owner amortizes setup on long active rows.
    # It has the same reader, destinations and per-key rounding contract.
    columns = (reduction.large and query.tokens // 32 >= 4 * reduction.pass_tiles
               and query.dimension % 32 == 0 and 1 <= query.dimension // 32 <= 4
               and query.k_phase("dq") == 1)
    dq = (ColumnPacketDQ if columns else CausalDQZeroExponential)(query, "dq")
    _require_l1_budget(dq)
    return dq


@lru_cache(maxsize=4)
def qualify_plans(query, kv):
    dq = qualify_dq(query)
    if kv.tokens % kv.query_tokens:
        from .partial_epoch import PrefixColumnPacketKV

        packed_kv = PrefixColumnPacketKV(kv, "dkdv")
    else:
        # Restore the original direct-column scan when long attention selects
        # the complete packet layout. The guard still checks the same words.
        kv_owner = StreamedBoundKV if isinstance(dq, ColumnPacketDQ) else ColumnPacketKV
        packed_kv = kv_owner(kv, "dkdv")
    _require_l1_budget(packed_kv)
    return dq, packed_kv


@lru_cache(maxsize=4)
def causal_dq_operation(query):
    return build_query_chunk(qualify_dq(query))


@lru_cache(maxsize=4)
def causal_operations(query, kv):
    dq, packed_kv = qualify_plans(query, kv)
    return build_query_chunk(dq), build_guarded_kv(packed_kv)


def topology_rows(device, ready):
    import torch
    from .noc_topology_probe_3370 import build

    stamp, target = ready(
        torch.full((32, 32), 42., dtype=torch.float32, device=device),
        torch.zeros((110*32, 32), dtype=torch.float32, device=device),
    )
    observed, = ready(build()(stamp, target))
    return observed.cpu()[::32, :11].tolist()


def live_topology_status(device, ready):
    return topology_status(topology_rows(device, ready))


def topology_status(rows):
    authority = json.loads(MAP.read_text())
    if authority["status"] != "ACTUAL110_LOGICAL_WORKER_VIRTUAL_NOC_MAP_PASS":
        raise ValueError("Original guarded KV topology authority is invalid")
    expected = authority["workers"]
    matches = True
    for index, (values, worker) in enumerate(zip(rows, expected, strict=True)):
        if not all(float(int(value)) == value for value in values):
            raise ValueError("Live guarded KV topology returned invalid words")
        marker, ordinal, x, y, x0, y0, x1, y1, seen0, seen1, check = map(int, values)
        if (marker, ordinal, x, y, seen0, seen1, check) != (3341000, index, index%11, index//11, 1, 1, 42):
            raise ValueError("Live guarded KV topology returned an invalid worker receipt")
        if ([x0,y0], [x1,y1]) != (worker["NoC0"], worker["NoC1"]):
            matches = False
    return "verified_original_110_worker_map" if matches else "different_live_map_using_original_ordered_kv"
