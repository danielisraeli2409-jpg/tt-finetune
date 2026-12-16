"""The calibration witness and a forecast for new holds have different placements."""
from copy import deepcopy

import pytest

from native_engine.direct_retention_planning import _recorded_workspace_replay
from native_engine.segmented_workspace import verify_segmented_plan


def witness():
    # A legal mid-span placement would not be reproduced by a high-end pack.
    workspace = dict(
        physical_segments_base_and_per_bank_bytes=[[4096, 1024]],
        reserved_global_bytes=2048, SDK_allocations_routed=1, SDK_logical_retirements=1,
        fixed_offset_matched_requests=1, fixed_offset_prefix_requests=1,
        fixed_offsets_change_retirement=False,
        peak_live_routed_workspace_bytes_NOT_total_device_peak=256,
        allocation_receipts=[
            [0, 1, 1, 3, 5, 8, 1, 4352, 128, 100, 64, 0, 12],
            [2, 1, 1, 3, 5, 8, 1, 4416, 64, 64, 64, 0, 12],
            [1, 1, 1, 4, 5, 8, 1, 4352, 128, 100, 64, 0, 13],
        ])
    offsets = dict(contract="SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1",
                   exact_SDK_free_sequence_retained=True, segments_per_bank=[1024],
                   requests=[dict(generation=1, segment=0, offset_per_bank=256,
                                  bytes_per_bank=128, alignment=64)])
    approval = dict(contract="INTERLEAVED_RECORDING_PLACEMENT_V1", domains=dict(dram=dict(banks=2)),
                    segments=deepcopy(workspace["physical_segments_base_and_per_bank_bytes"]),
                    receipts=deepcopy(workspace["allocation_receipts"]), workspace=offsets,
                    workspace_proof=verify_segmented_plan(workspace, offsets))
    return dict(physical_workspace=workspace), approval


def test_mid_span_calibration():
    result = _recorded_workspace_replay(*witness(), 2)
    assert result["all_original_addresses_reproduced"]
    assert result["peak_live_global_bytes"] == 256
    assert result["proof"]["final_live_per_bank"] == 0


@pytest.mark.parametrize("row,column", [(0, 7), (1, 6), (2, 12)])
def test_changed_address_alias_or_retirement(row, column):
    observed, approved = witness()
    observed["physical_workspace"]["allocation_receipts"][row][column] += 1
    with pytest.raises(ValueError, match="approved recording"):
        _recorded_workspace_replay(observed, approved, 2)


def test_different_lifetime_proof():
    observed, approved = witness()
    approved["workspace_proof"]["peak_per_bank"] += 64
    with pytest.raises(ValueError, match="lifetime proof"):
        _recorded_workspace_replay(observed, approved, 2)


def test_incomplete_physical_match():
    observed, approved = witness()
    observed["physical_workspace"]["fixed_offset_matched_requests"] = 0
    with pytest.raises(ValueError, match="fixed prefix"):
        _recorded_workspace_replay(observed, approved, 2)
