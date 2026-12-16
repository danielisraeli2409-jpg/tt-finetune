import json

from native_engine.structural import pin
from native_engine.stock_metadata_workspace import RESHAPE_CACHE_LIBRARIES, _add_cached_reshape_headroom
from tt_finetune.runtime.native_literal_constants import cached_host_literal_functions


def test_stock_metadata_keeps_independently_loaded_optimizer_literals(tmp_path):
    function_hash = "a" * 64
    port = {"global_id": 1, "desc": {"layout": {"memory_desc": {"storage_type": "Device"}}}}
    counter = tmp_path / "counter.json"
    counter.write_text(json.dumps({"programs": [
        {"operations": [{"type_type": "LoadCachedOp", "type": {
            "program_idx": 1, "program_hash": function_hash, "inputs": [], "outputs": [port],
        }}]},
        {"inputs": [], "outputs": [port], "operations": [
            {"type_type": "NamedFullOp", "type": {"out": port}},
        ]},
    ]}))
    module = tmp_path / "module.json"
    module.write_text(json.dumps({"programs": [{"operations": []}]}))
    image = {"binary_id": 8}
    program = {
        "blocks": {"first": [{"kind": "submit", "binary_id": 8, "program": 0}]},
        "modules": [{"image": image, "metadata": pin(module)}],
        "scalar_module": {"definition": {"reusable_variant": {
            "binary": image, "metadata": pin(counter), "program": 0,
        }}},
    }

    assert cached_host_literal_functions(program) == [function_hash]
    program["scalar_module"]["contract"] = "NO_EXTERNAL_OPTIMIZER_SCALARS_V1"
    assert cached_host_literal_functions(program) == []


def test_workspace_keeps_cached_reshape_maps_outside_the_scratch_budget(tmp_path):
    def port(shape, dtype):
        return {"desc": {
            "shape": shape, "local_shape": shape, "mesh_shape": [1, 1], "shard_status": "Unsharded",
            "layout": {"memory_desc": {
                "storage_type": "Device", "tile_shape": {"x": 32, "y": 32}, "data_type": dtype,
                "memory_config": {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"},
            }},
        }}

    def reshape(source, target, dtype="BFloat16"):
        return {"type_type": "ReshapeOp", "type": {
            "in": port(source, dtype), "out": port(target, dtype), "shape": target,
            "memory_config": {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"},
        }}

    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"programs": [{"operations": [
        reshape([2, 1375, 100352], [2750, 100352]),
        reshape([2750, 100352], [2, 1375, 100352]),
        reshape([2, 1376, 100352], [2752, 100352]),
        reshape([2, 1375, 100352], [2750, 100352], "Float32"),
    ]}]}))
    submit = {"kind": "submit", "binary_id": 1, "program": 0}
    program = {"blocks": {"first": [submit, submit], "body": [submit]},
               "modules": [{"image": {"binary_id": 1, "sha256": "a" * 64}, "metadata": pin(metadata)}]}
    bodies = (("first", 2), ("body", 1))
    result = _add_cached_reshape_headroom({"slot_count": 2}, program, bodies, 8, {})
    assert result["slot_count"] == 2
    assert result["cached_reshape_headroom"]["map_classes"] == [[73357312, 9]]
    assert result["cached_reshape_headroom"]["upper_bound_per_bank_bytes"] == 9 * 73357312
    shared = _add_cached_reshape_headroom({}, program, bodies, 8, {},
                                         sdk_libraries=RESHAPE_CACHE_LIBRARIES)
    assert shared["cached_reshape_headroom"]["map_classes"] == [[73357312, 6]]
    assert shared["cached_reshape_headroom"]["upper_bound_per_bank_bytes"] == 6 * 73357312
    assert shared["cached_reshape_headroom"]["shared_calls_proved_by_pinned_SDK_cache"] == 3
    from native_engine.stock_metadata_workspace import (
        DEFERRED_RESHAPE_LIBRARIES, FIELD, refresh_cached_reshape_bound,
    )
    reused = dict(program, completion_indices={"first": 2},
                  variant_schedule={"cycle": [{"block": "body", "completion_index": 1}]},
                  **{FIELD: dict(result, banks=8)})
    libraries = DEFERRED_RESHAPE_LIBRARIES
    for name in libraries:
        assert refresh_cached_reshape_bound(reused, 8, dict(libraries, **{name: "0"*64})) is reused
    assert refresh_cached_reshape_bound(reused, 12, libraries) is reused
    rebound = refresh_cached_reshape_bound(reused, 8, libraries)
    assert rebound[FIELD] == dict(shared, banks=8, slot_count=2)
    assert refresh_cached_reshape_bound(rebound, 8, libraries) is rebound
    assert reused[FIELD]["cached_reshape_headroom"]["map_classes"] == [[73357312, 9]]
    from native_engine.recording_retirement import reconsider_unbound_program
    job = dict(reused, device_schedule={"mode":"full_step_resident"}, direct_placement_scope={},
               trace_replay=False, experimental_owned_forward={"training_steps":5})
    pressure = dict(contract="UNBOUND_RECORDED_DEMAND_V1", physical_admission=False,
                    unsupported=[], steps=5, decision="CHANGE_METADATA_LIFETIMES_REQUIRED",
                    metadata_shortfall_per_bank=64, domains={"dram":{"banks":8}},
                    recording=dict(peak_per_bank=256, capacity_per_bank=256), pending_bytes=0,
                    command_bytes=8192, metadata=[dict(peak_per_bank=320, capacity_per_bank=256)])

    def refresh(p):
        return reconsider_unbound_program(job, p, runtime_contract={}, directory=tmp_path,
                                          sdk_libraries=libraries)

    candidate, evidence = refresh(pressure)
    assert candidate == dict(job, **{FIELD: rebound[FIELD]})
    assert evidence["physical_admission"] is False
    assert refresh(dict(pressure, metadata_shortfall_per_bank=32)) is None
    assert refresh(dict(pressure, recording=dict(peak_per_bank=320, capacity_per_bank=256))) is None
    assert refresh(dict(pressure, unsupported=["global circular buffer"])) is None
    reused["completion_indices"]["first"] = 1
    assert refresh_cached_reshape_bound(reused, 8, libraries) is reused


def test_stock_loss_capacity_only_selects_the_actual_bf16_head_submit(tmp_path):
    from native_engine.stock_metadata_workspace import COMPLETE_CONTRACT, FIELD, public_bf16_loss_capacity_pressure

    desc = {"shape": [2, 128, 512], "layout": {"memory_desc": {"data_type": "BFloat16"}}}
    metadata = tmp_path / "head.json"
    metadata.write_text(json.dumps({"programs": [{"operations": [
        {"type_type": "MatmulOp", "type": {"out": {"desc": desc}}},
    ]}]}))
    phase = tmp_path / "phase.json"
    phase.write_text(json.dumps({"phase_partitions": {"first": [
        {"phase": "head_loss_and_top_gradient", "start_event": 0, "end_event_exclusive": 1},
    ]}}))
    program = {
        "device_schedule": {"mode": "full_step_resident"},
        "geometry": {"B": 2, "S": 128},
        "blocks": {"first": [{"kind": "submit", "binary_id": 8, "program": 0}]},
        "layouts": [],
        "modules": [{"image": {"binary_id": 8, "sha256": "a" * 64}, "metadata": pin(metadata)}],
        "experimental_owned_forward": {"phase_plan": pin(phase)},
        FIELD: {"contract": COMPLETE_CONTRACT, "sites": [{"block": "first", "event": 0, "binary": 8}]},
    }
    observed = {
        "status": "FAILED", "device_close_failure_owners_quarantined": False, "phase": "step_1_first_0",
        "error": "OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;",
        "compile_load_failure": {"contract": "ORIGINAL_STOCK_METADATA_PREPARATION_BOUNDARY_V1",
                                 "genuine_CQ_drain": True, "numerical_submissions": 0, "phase": "step_1_first_0"},
    }
    capacity = {"kind": "total_capacity", "allocator": {"banks": 8, "requested_aligned_per_bank": 32768},
                "deficit_all_banks_bytes": 32768}
    assert public_bf16_loss_capacity_pressure(program, observed, capacity) == {
        "batch_size": 2, "sequence_length": 128, "vocabulary_size": 512,
        "unplaceable_stock_plane_per_bank_bytes": 32768, "deficit_all_banks_bytes": 32768,
    }
    assert public_bf16_loss_capacity_pressure(program, observed, dict(capacity, kind="fragmentation")) is None
    assert public_bf16_loss_capacity_pressure(program, observed, dict(capacity, memory_domain="L1")) is None
    assert public_bf16_loss_capacity_pressure(program, dict(observed, phase="step_1_first_1"), capacity) is None
    short_plane = dict(capacity, allocator=dict(capacity["allocator"], requested_aligned_per_bank=16384))
    assert public_bf16_loss_capacity_pressure(program, observed, short_plane) is None
