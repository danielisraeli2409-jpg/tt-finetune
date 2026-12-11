import json
from math import prod

import pytest

from native_engine.bf16_loss_layout import PROOF
from native_engine.source_prefix_initialization import _direct_dense_prefix_sites
from native_engine.structural import pin


@pytest.mark.parametrize(
    "owners,shape,expected_threshold",
    [
        (["projection_to_compaction"], [2, 32, 512], 32 << 10),
        (["projection_to_compaction", "compaction_to_softmax"], [2, 32, 512], 32 << 10),
        (["compaction_to_softmax"], [2, 32, 512], 4 << 20),
        (["projection_to_compaction"], [32, 1 << 25], 4 << 20),
    ],
)
def test_prefix_selection_uses_typed_loss_and_storage_bounds(tmp_path, owners, shape,
                                                        expected_threshold):
    receipt = tmp_path / "loss-layout.json"
    receipt.write_text(json.dumps({
        "changes": [{"proof": {"linker": {"owner": owner}}} for owner in owners],
    }))
    events = []
    initializers = {}
    for cell, geometry in ((1, [2048, 2048]), (2, shape)):
        key = str(cell)
        initializers[key] = {"kind": "source_defined_dense_identity_v1"}
        events.extend([
            {"kind": "create_borrowed_host", "inputs": [], "outputs": [cell],
             "initializer": key, "shape": geometry, "data_type_enum": 2,
             "bytes": 2 * prod(geometry)},
            {"kind": "toLayout", "inputs": [cell], "outputs": [cell + 2]},
        ])
    program = {PROOF: pin(receipt), "blocks": {"first": events}, "initializers": initializers}
    capacity = {"command_budget_bytes": 7 << 20, "aligned_command_bytes": 1 << 20}

    threshold, _ = _direct_dense_prefix_sites(
        program, program, None, repetitions={"first": 1}, capacity=capacity,
    )

    assert threshold == expected_threshold
