"""Unbound descriptors can change a candidate, never authorize execution."""

from copy import deepcopy

import pytest

from native_engine.recorded_command_reservation import RESERVATION, before_materialization


def fixture():
    unit = 8 * 4096
    p = {
        "direct_placement_scope": {}, "trace_replay": False,
        "experimental_owned_forward": {"training_steps": 5, RESERVATION: 2*unit},
        "device_schedule": {"mode": "full_step_resident", "regions": {"first": [{}], "cycle": [{}]}},
    }
    demand = dict(contract="UNBOUND_RECORDED_DEMAND_V1", physical_admission=False, unsupported=[],
                  domains={"dram": {"banks": 8}}, recorded_blocks=["first","cycle"],
                  commands=[dict(block="first", command_bytes=unit), dict(block="cycle", command_bytes=unit+4096)],
                  steps=5, pending_bytes=2*unit+4096, command_bytes=2*unit+4096, command_reserved_bytes=2*unit,
                  command_required_bytes=3*unit, recording=dict(capacity_per_bank=8192, peak_per_bank=4096))
    return p, demand


def test_charge_complete_bodies_with_physical_workspace():
    program, demand = fixture()
    original = deepcopy(program)
    candidate, change = before_materialization(program, demand, {})
    assert program == original
    assert change["physical_admission"] is False
    assert candidate["experimental_owned_forward"][RESERVATION] == 3*8*4096
    assert change["expected_combined_bytes"] == change["previous_combined_capacity_bytes"]
    demand["recording"]["peak_per_bank"] += 64
    assert before_materialization(program, demand, {}) is None


def test_reclaim_command_slack_only_for_proved_workspace_pressure():
    program, demand = fixture()
    program["experimental_owned_forward"][RESERVATION] = demand["command_reserved_bytes"] = 4*8*4096
    assert before_materialization(program, demand, {}) is None
    demand["recording"]["peak_per_bank"] = 12288
    assert before_materialization(program, demand, {})[1]["revised_bytes"] == 3*8*4096


@pytest.mark.parametrize("changed", [dict(physical_admission=True), dict(pending_bytes=4096),
                                      dict(unsupported=["global circular buffer"])])
def test_no_cross_contract_repricing(changed):
    program, demand = fixture()
    assert before_materialization(program, dict(demand, **changed), {}) is None


@pytest.mark.parametrize("changed", [dict(steps=1), dict(command_reserved_bytes=0),
                                      dict(command_required_bytes=1), dict(recorded_blocks=["first"])])
def test_reject_mismatched_receipts(changed):
    program, demand = fixture()
    with pytest.raises(ValueError):
        before_materialization(program, dict(demand, **changed), {})


@pytest.mark.parametrize("relocated,interrupted", [(False, False), (True, False), (False, True)])
def test_final_cache_walk_only_borrows_slack_from_the_same_live_roots(relocated, interrupted):
    from native_engine.deferred_resource_planning import recording_demand

    program, _ = fixture()
    unit = 8 * 4096
    owner = program["experimental_owned_forward"]
    owner[RESERVATION] = 3 * unit

    def workspace(base, size):
        alloc = [0, 1, 1, 0, 0, 0, 1, 0, size, size, 4096, 0, 0]
        return dict(physical_segments_base_and_per_bank_bytes=[[base, 8192]],
                    allocation_receipts=[alloc, [1] + alloc[1:]],
                    SDK_allocations_routed=1, SDK_logical_retirements=1)

    def body(block):
        return dict(block=block, command_bytes=unit, unbound_storage=dict(
            page_bytes=4096, unpadded_bytes=unit, padded_bytes=unit, required_per_bank=4096,
            deferred_storage=True, pool="DRAM", banks=8, alignment_bytes=64))

    observation = dict(
        contract="SDK_MOCK_SYMBOLIC_DEMAND_ONLY", status="MOCK_RECORDING_ONLY", device_closed=True,
        device_close_failure_owners_quarantined=False, physical_devices_opened=0, completed_updates=0,
        admission=False, physical_transfer_proof_pending=True, symbolic_addresses_are_not_storage=True,
        observed_planned_steps=5, recorded_bodies=2, physical_workspace=workspace(65536, 4096),
        private_L1_workspace=dict(enabled=False), private_L1_allocation_receipts={},
        actual_region_command_bytes=[body("first"), body("cycle")], command_buffer_bytes=2*unit,
        command_storage_pending_bytes=2*unit, passive_allocator_observation=dict(
            enabled=True, original_failed_allocations=0, original_allocation_samples=0,
            routed_arena_view_allocations_NOT_new_physical_owners=2))
    domains = dict(dram=dict(banks=8, alignment=64), l1=dict(base=0, capacity=1024))
    metadata = workspace(131072 if relocated else 65536, 12288)

    def stage(name):
        return dict(op="stage", name=name)

    allocation = dict(op="allocate", pool=0, layout=0)
    events = [stage("metadata_begin/1"), allocation, stage("metadata_end/1")]
    if interrupted:
        events.append(dict(op="retire"))
    events.extend([stage("recording_workspace_begin"), stage("record/first"), allocation,
                   {"op": "cb", "global": False, "address": 0, "bytes": 64},
                   stage("trace_sealed/first"), stage("record/cycle"),
                   stage("trace_sealed/cycle"), stage("before_first_replay")])
    demand = recording_demand(observation, owner, domains, [metadata],
                              (dict(e, seq=i) for i, e in enumerate(events)), place=False)
    demand["steps"] = observation["observed_planned_steps"]  # attached by recording_evidence.collect
    proposal = before_materialization(program, demand, {})
    if interrupted or relocated:
        assert demand["decision"] == "CHANGE_METADATA_LIFETIMES_REQUIRED"
        assert proposal is None
    else:
        assert demand["decision"] == "COMMAND_AND_ARENA_REBIND_REQUIRED"
        candidate, proof = proposal
        assert candidate["experimental_owned_forward"][RESERVATION] == 2*unit
        assert proof["physical_admission"] is False
        assert proof["expected_combined_bytes"] == proof["previous_combined_capacity_bytes"]
        demand["metadata"][0]["final_live_per_bank"] = 4096
        with pytest.raises(ValueError, match="handoff"):
            before_materialization(program, demand, {})
