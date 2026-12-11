import json

from native_engine.structural import pin
from native_engine.stock_metadata_workspace import _add_cached_reshape_headroom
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
    def port(shape):
        return {"desc": {
            "shape": shape, "local_shape": shape, "mesh_shape": [1, 1], "shard_status": "Unsharded",
            "layout": {"memory_desc": {
                "storage_type": "Device", "tile_shape": {"x": 32, "y": 32}, "data_type": "BFloat16",
                "memory_config": {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"},
            }},
        }}

    def reshape(source, target):
        return {"type_type": "ReshapeOp", "type": {"in": port(source), "out": port(target), "shape": target}}

    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"programs": [{"operations": [
        reshape([2, 1375, 100352], [2750, 100352]),
        reshape([2750, 100352], [2, 1375, 100352]),
        reshape([2, 1376, 100352], [2752, 100352]),
    ]}]}))
    submit = {"kind": "submit", "binary_id": 1, "program": 0}
    program = {"blocks": {"first": [submit], "body": [submit]},
               "modules": [{"image": {"binary_id": 1}, "metadata": pin(metadata)}]}
    result = _add_cached_reshape_headroom({"slot_count": 2}, program, (("first", 1), ("body", 1)), 8, {})
    assert result["slot_count"] == 2
    assert result["cached_reshape_headroom"]["map_classes"] == [[73357312, 4]]
    assert result["cached_reshape_headroom"]["upper_bound_per_bank_bytes"] == 4 * 73357312
