"""Mixed-domain recording must prove roots and their private journal independently."""
import pytest
from native_engine.deferred_resource_planning import verify_recorded_placement


def recording():
    domains = dict(grid=[2,1], dram=dict(base=1024, capacity=2048, banks=2, alignment=64),
                   l1=dict(base=1024, capacity=2048, banks=2, alignment=16))
    def allocation(key, pool, addr, size):
        return dict(op='allocate', id=key, device=1, address=addr, pool=pool, layout=0,
                    page=size, per_bank=size, bytes=size*2, alignment=16 if pool else 64,
                    bottom_up=False)
    events = [
        allocation(1, 1, 2048, 256),
        allocation(2, 0, 2048, 256),
        dict(op='stage', name='record/first'),
        dict(op='cb', address=1024, bytes=1024, cores=[[0,0,1,0]], **{'global':False}),
        allocation(3, 1, 2048, 16),
        dict(op='retire', id=3, address=2048),
        allocation(4, 1, 2048, 16),
        dict(op='retire', id=4, address=2048),
        allocation(5, 0, 1024, 128),
        dict(op='stage', name='trace_sealed/first'),
        dict(op='stage', name='before_first_replay'),
    ]
    journal=[[kind,0,0,0,0,0,gen,2048,64,16,64 if kind==0 else 0,0,0]
             for gen in (1,2) for kind in (0,1)]
    arena = dict(enabled=True, memory_domain="L1", physical_segments_base_and_per_core_bytes=[[2048,256]],
                 real_MeshBuffer_roots_retained_until_terminal_close=True, reserved_global_bytes=512)
    observation = dict(contract="SDK_MOCK_ENCODED_PRELAUNCH_ONLY", status="MOCK_RECORDING_ONLY",
        device_closed=True, physical_devices_opened=0, admission=False, completed_updates=0,
        physical_data_checks_pending=True, recorded_bodies=1,
        actual_region_command_bytes=[dict(block="first",command_bytes=256)],command_buffer_bytes=256,
        private_L1_workspace=dict(arena, actual_L1_banks=2, allocation_receipts=[], SDK_allocations_routed=0),
        private_L1_allocation_receipts=dict(arena, allocation_receipts=journal, SDK_allocations_routed=2,
                                            SDK_logical_retirements=2,peak_live_routed_bytes=128),
        physical_workspace=dict(physical_segments_base_and_per_bank_bytes=[[2048,256]], reserved_global_bytes=512,
                                peak_live_routed_workspace_bytes_NOT_total_device_peak=0, allocation_receipts=[]),
        passive_allocator_observation=dict(enabled=True, original_allocation_samples=3,
            routed_arena_view_allocations_NOT_new_physical_owners=2, original_failed_allocations=0,
            maximum_observed_registered_mesh_DRAM_allocated_bytes=768))
    return observation, [dict(e,seq=i) for i,e in enumerate(events)], domains


def test_private_views_count_once_and_can_reuse_after_retirement():
    result = verify_recorded_placement(*recording())
    assert result["private_l1"]["proof"]["peak_per_bank"] == 64
    assert result["peak_per_bank"] == [384,256]
    assert len(result["roots"]) == 3
    assert not result["physical_admission"]


@pytest.mark.parametrize("mutation",["cb","free","address","owner","count","domain","live_overlap"])
def test_invalid_private_recording_never_reaches_replay(mutation):
    obs, events, domains = recording()
    rows = obs["private_L1_allocation_receipts"]["allocation_receipts"]
    if mutation == "cb":
        events[3]["bytes"] += 16
    elif mutation == "free":
        rows[1][7] += 16
    elif mutation == "address":
        events[4]["address"] += 16
    elif mutation == "owner":
        events[0]["address"] += 256
    elif mutation == "count":
        obs["passive_allocator_observation"]["routed_arena_view_allocations_NOT_new_physical_owners"] = 1
    elif mutation == "domain":
        events[0]["pool"] = 2
    else:
        rows[1], rows[2] = rows[2], rows[1]
    with pytest.raises(ValueError):
        verify_recorded_placement(obs, events, domains)


def test_bound_demand_checks_private_l1_in_its_own_domain():
    from native_engine.deferred_resource_planning import compare_bound_demand
    from native_engine.segmented_workspace import complete_workspace_placement

    obs, events, domains = recording()
    proof = verify_recorded_placement(obs, events, domains)
    obs["physical_workspace"].update(SDK_allocations_routed=0, SDK_logical_retirements=0)
    proposal = dict(contract="UNBOUND_RECORDED_DEMAND_V1", physical_admission=False,
                    domains=domains, private_l1=proof["private_l1"], metadata=[],
                    recording=complete_workspace_placement(obs["physical_workspace"], place=False),
                    commands=obs["actual_region_command_bytes"], command_bytes=obs["command_buffer_bytes"])
    assert compare_bound_demand(proposal, obs, [])["matched_phases"] == 1
    obs["private_L1_workspace"]["actual_L1_banks"] += 1
    with pytest.raises(ValueError):
        compare_bound_demand(proposal, obs, [])


def test_private_journal_survives_temporary_metadata_dram():
    # One L1 parent serves both the final-domain metadata walk and recording.
    # DRAM has a separate generation sequence for each of those scopes.
    obs, events, domains = recording()
    metadata = dict(physical_segments_base_and_per_bank_bytes=[[2048,256]],
                    allocation_receipts=[[kind,0,0,0,0,0,1,2048,64,64,64 if not kind else 0,0,0]
                                         for kind in (0,1)],
                    peak_live_routed_workspace_bytes_NOT_total_device_peak=128,
                    reserved_global_bytes=512)
    obs["passive_allocator_observation"]["routed_arena_view_allocations_NOT_new_physical_owners"] += 1
    stream = [*events[:2], dict(op="stage",name="metadata_begin/1"),
              dict(events[1], id=6, per_bank=64, bytes=128, page=64),
              *events[4:6], dict(op="retire", id=6, address=2048),
              dict(op="stage",name="metadata_end/1"), *events[2:4], *events[6:]]
    stream = [dict(row,seq=i) for i,row in enumerate(stream)]
    proof = verify_recorded_placement(obs, stream, domains, [metadata])
    assert proof["private_l1"]["proof"]["requests"] == 2
    assert len(proof["metadata"]) == 1
    # The old counter reset made the independent all-thread inventory larger
    # than the controller journal. It must still fail, even for equal extents.
    receipt = obs["private_L1_allocation_receipts"]
    receipt.update(SDK_allocations_routed=1, SDK_logical_retirements=1,
                   allocation_receipts=receipt["allocation_receipts"][:2])
    with pytest.raises(ValueError, match="suballocation"):
        verify_recorded_placement(obs, stream, domains, [metadata])


def test_private_l1_cell_observation_does_not_retire_storage():
    obs, events, domains = recording()
    journal = obs["private_L1_allocation_receipts"]["allocation_receipts"]
    journal.insert(1, [2,0,0,0,0,141,1,2064,16,16,16,0,0])
    result = verify_recorded_placement(obs, events, domains)["private_l1"]
    assert result["journal"]["allocation_receipts"] == journal
    assert result["proof"]["requests"] == 2
    assert result["proof"]["peak_per_bank"] == 64
    assert result["proof"]["final_live_per_bank"] == 0


@pytest.mark.parametrize("field,wrong", [(6,0),(6,2),(7,2112),(7,2049),(9,32),(10,0),(11,1),(12,2)])
def test_private_l1_cell_needs_an_exact_live_owner(field, wrong):
    obs, events, domains = recording()
    journal = obs["private_L1_allocation_receipts"]["allocation_receipts"]
    journal[0][-1] = journal[1][-1] = 3
    view = [2,0,0,0,0,141,1,2064,16,16,16,0,3]
    view[field] = wrong
    journal.insert(1, view)
    with pytest.raises(ValueError):
        verify_recorded_placement(obs, events, domains)


def test_private_l1_cell_cannot_bind_an_old_generation_at_a_reused_address():
    obs, events, domains = recording()
    journal = obs["private_L1_allocation_receipts"]["allocation_receipts"]
    journal.insert(3, [2,0,0,0,0,141,1,2048,16,16,16,0,0])
    with pytest.raises(ValueError):
        verify_recorded_placement(obs, events, domains)


def _shared_dram_preparation():
    # Generation one crosses the prepare/record boundary. Its address becomes
    # reusable in the first recorded block only after its actual retirement.
    obs, events, domains = recording()
    workspace = obs["physical_workspace"]
    workspace["allocation_receipts"] = [
        [kind, block, 0, 0, 0, 0, gen, 2048, 64, 64, 64 if kind == 0 else 0, 0, 0]
        for kind, block, gen in ((0, 0, 1), (1, 1, 1), (0, 1, 2), (1, 1, 2))]
    workspace["peak_live_routed_workspace_bytes_NOT_total_device_peak"] = 128
    obs["passive_allocator_observation"]["routed_arena_view_allocations_NOT_new_physical_owners"] += 2
    allocation = dict(events[1], id=6, per_bank=64, bytes=128, page=64)
    retire = dict(op="retire", id=6, address=2048)
    stream = [*events[:2], dict(op="stage", name="recording_workspace_begin"),
              dict(op="stage", name="prepare/first"), allocation, events[2], retire,
              dict(allocation, id=7), dict(retire, id=7), *events[3:]]
    return obs, [dict(row, seq=i) for i, row in enumerate(stream)], domains


def test_recorded_arena_includes_preparation_and_keeps_live_views():
    proof = verify_recorded_placement(*_shared_dram_preparation())
    assert len(proof["roots"]) == 3
    assert proof["recorded_blocks"] == ["first"]
    assert proof["workspace_proof"]["requests"] == 2
    assert proof["workspace_proof"]["final_live_per_bank"] == 0
    assert proof["peak_per_bank"] == [384, 256]


@pytest.mark.parametrize("change", ["missing", "duplicate", "late", "wrong_owner", "early_free", "unknown_view"])
def test_invalid_shared_recording_scope_fails_closed(change):
    obs, events, domains = _shared_dram_preparation()
    if change == "missing":
        del events[2]
    elif change == "duplicate":
        events.insert(3, events[2])
    elif change == "late":
        events.insert(6, events.pop(2))
    elif change == "wrong_owner":
        events[1]["per_bank"] = 128
        events[1]["bytes"] = 256
        events[1]["page"] = 128
    elif change == "early_free":
        events[6]["id"] = 2
    else:
        events[4]["address"] += 64
    with pytest.raises(ValueError):
        verify_recorded_placement(obs, [dict(row, seq=i) for i, row in enumerate(events)], domains)
