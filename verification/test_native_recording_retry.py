import json
from pathlib import Path

import pytest

from native_engine import planning, recording_retirement, stock_metadata_workspace
from native_engine.original_optimizer_loader import original_module
from native_engine.original_optimizer_resources import BUNDLE
from native_engine.original_resource_retirement import select_resource_retirement


from native_engine.interval_workspace import _observed_invocation_roots
from native_engine.ownership import _owned_arena_boundary
from native_engine.structural import pin, read
from tt_finetune.runtime.native_training_program import prepare_training_program


def test_recording_retry_binds_after_complete_metadata_lifetime(tmp_path, monkeypatch):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return pin(path)

    phases = write("phase_plan.json", {"phase_partitions": {}})
    emission = write("compiled_module.json", {"programs": [{"operations": []}]})
    monkeypatch.setattr(planning, "verify_direct_placement", lambda *_: "compiled")
    monkeypatch.setattr(planning, "verify_direct_attention_images", lambda *_: None)
    monkeypatch.setattr(stock_metadata_workspace, "select", lambda program, *, complete, sdk_libraries=None: {
        "contract": stock_metadata_workspace.COMPLETE_CONTRACT,
        "slot_count": 1,
    } if complete and "experimental_compiled_workspace_offsets" not in program else None)
    monkeypatch.setattr(recording_retirement, "_select",
                        lambda program, _: (program, {"fixture_placement_verified": True}))

    cycle = dict(block="cycle", completion_index=0, entry_bindings=[])
    point = dict(block="cycle", before_event=0, keep_cells=[1, 2])
    submit = dict(kind="submit", inputs=[1], outputs=[2], binary_id=1, program=0)
    template = write("template.json", {
        "trace_replay": False,
        "all_submit_inputs_MAY_READ_WRITE": True,
        "direct_placement_scope": {"period": 1},
        "device_schedule": dict(mode="full_step_resident", ordered_blocks_sha256="compiled",
                                regions=["first", "cycle"]),
        "variant_schedule": {"startup": [], "cycle": [cycle]},
        "direct_physical_boundaries": {"terminal_optimizer_cells": {"cycle": 2}},
        "experimental_owned_forward": dict(phase_plan=phases, final_optimizer_state_cells=[2]),
        "modules": [{"image": {"binary_id": 1}, "metadata": emission}],
        "blocks": {"first": [submit], "cycle": [submit]},
        "bootstrap_cache_input_cells_retained_through_device_close": [],
        "pre_backward_completion_retirement": {"points": []},
        "experimental_compile_load_lifetimes": dict(
            owner_policy={"points": [point]}, first_completion_keep_cells=[1],
            variant_completion_keep_cells={"cycle": [2]}),
    })
    initial = tmp_path / "PROGRAM.json"
    prepare_training_program(template, steps=2, output=initial)
    original = read(initial)
    lifetimes = original["experimental_compile_load_lifetimes"]
    assert lifetimes["finite_terminal_metadata"] == {"block": "cycle", "completion_keep_cells": []}
    assert lifetimes["owner_policy"]["points"][0]["add_keep_cells"] == [1]

    empty = tmp_path / "NATIVE_STEP_WORDS.bin"
    empty.touch()
    log = tmp_path / "runtime.log"
    log.touch()
    snapshot = write("snapshot.json", {})
    receipt = write("RECORDING_COMPLETION_RETRY.json", dict(
        template=template, contract=recording_retirement.CONTRACT, failed_program=pin(initial),
        failed_execution=write("failed.json", {
            "prepared_program_worker": {"program": dict(template=template, sha256=pin(initial)["sha256"])},
            "device_close_failure_owners_quarantined": False, "allocator_failure_snapshot": snapshot,
        }),
        original_supervision=write("supervision.json", {"returncode": 1, "safety_event": None}),
        empty_observation=pin(empty), snapshot=snapshot, observed_runtime_log=pin(log),
        proof={"fixture_placement_verified": True},
    ))
    retry = tmp_path / "RETRY_PROGRAM.json"
    prepare_training_program(template, steps=2, output=retry, observed_workspace_retry=receipt)
    assert read(retry) == dict(original, observed_workspace_retry=receipt)

    empty.write_bytes(b"committed")
    with pytest.raises(ValueError, match="lost its exact terminal zero-update witness"):
        prepare_training_program(template, steps=2, output=tmp_path / "invalid.json",
                                 observed_workspace_retry=receipt)
    assert not (tmp_path / "invalid.json").exists()


@pytest.fixture
def recording_pressure(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BUNDLE / "originals"))

    def write(path, value):
        path.write_text(json.dumps(value))
        return pin(path)

    page, banks = 4096, 8
    labels = [100, 210, 320, 420, 520, 620, 730, 830, 940, 950, 960]
    projected = dict(desc=dict(
        shape=[64, 256], local_shape=[64, 256],
        layout=dict(memory_desc=dict(
            storage_type="Device", data_type="BFloat16", tile_shape=dict(x=32, y=32),
            memory_config=dict(buffer_type="DRAM", tensor_memory_layout="Interleaved"),
        )),
    ))
    metadata = write(tmp_path / "module.json", {
        "programs": [
            {"inputs": [projected], "outputs": [projected] * 5},
            {"inputs": [projected] * 3, "outputs": [projected]},
        ],
    })

    def body(host, reset):
        return [
            dict(kind="create_owned_host", inputs=[], outputs=[host], initializer="reset",
                 shape=[64, 256], stride=[256, 1], data_type_enum=2, itemsize=2, bytes=32768),
            dict(kind="toLayout", inputs=[host], outputs=[reset], layout="reset"),
            dict(kind="submit", inputs=[100, reset], outputs=labels[1:6], binary_id=1, program=0),
            dict(kind="submit", inputs=labels[3:6], outputs=[730], binary_id=1, program=1),
            dict(kind="to_host", inputs=[730], outputs=[830], blocking=True),
        ]

    cycle = dict(block="cycle_0", completion_index=4, completion_keep_cells=[100],
                 dynamic_scalar=True, entry_bindings=[], bindings=[], final_bindings=[])
    program = dict(
        trace_replay=False, all_submit_inputs_MAY_READ_WRITE=True,
        no_physical_alias_or_readonly_credit=True, direct_placement_scope={},
        device_schedule={"mode": "full_step_resident"},
        cell_labels=labels, completion_indices={"first": 4}, completion_keep_cells={"first": [100]},
        blocks={"initialization": [dict(kind="create_owned_host", inputs=[], outputs=[100])],
                "first": body(940, 950), "cycle_0": body(940, 960), "finalization": []},
        modules=[dict(image={"binary_id": 1}, metadata=metadata)],
        layouts=[dict(label="reset", binary_id=1, program=0, port=0)],
        initializers={"reset": {"kind": "source_defined_dense_identity_v1"}},
        scalar_module=dict(definition=dict(reusable_variant=dict(metadata=metadata, program=1))),
        variant_schedule={"startup": [], "cycle": [cycle], "startup_final_bindings": []},
        experimental_compact_source_identity_resets=True,
        bootstrap_cache_input_cells_retained_through_device_close=[100],
        owner_completion_retirement={"points": []},
        pre_backward_completion_retirement={"points": []},
        experimental_owned_forward=dict(training_steps=2, actual_allocator_safety_reserve_bytes=0),
        **{recording_retirement.STOCK_LIFETIMES: dict(
            contract="COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1",
            initialization_observer_roots=[100],
        )},
    )
    planner = original_module("plan_full_reset_epoch_targets9418")
    policy = planner.compile_policy(program)
    program["experimental_epoch_disjoint_reset_targets"] = policy
    program["original_epoch_disjoint_reset_policy_proof"] = write(tmp_path / "epoch_reuse.json", {
        "planner": pin(Path(planner.__file__)),
        "pairs": len(policy["pairs"]),
        "predicted_avoided_target_bytes": policy["predicted_avoided_target_bytes"],
    })

    def stage(*, split, total_capacity=False):
        # Each row is (observed offset, size, bound SDK slots), in pages.
        # In the split case, the live cells 420/520/620 separate the two
        # retiring owners and every free interval remains too small.
        spans = ([(0, 2, (1,)), (2, 1, (3,)), (7, 2, (2,)), (6, 1, (4,)), (9, 1, (5,))]
                 if split else [(0, 4, (1, 2)), (4, 1, (3,)), (8, 1, (4,)), (11, 1, (5,))])
        base, reserved = 32 * page, (10 if total_capacity else 12) * page
        available = banks * reserved
        _, _, selection = select_resource_retirement(program, {}, available)
        assert {cut["event"] for cut in selection["additional_cuts"]} == {2, 3}
        if total_capacity:
            # That path must still reconstruct pressure cuts from the compiler metadata.
            selection["additional_cuts"] = []
        program["original_prelaunch_resource_retirement"] = write(tmp_path / "selection.json", {
            "selection": dict(
                typed_resource_selection=selection,
                allocator_preflight=write(tmp_path / "allocator.json", {
                    "actual_allocator_observation": dict(available_bytes=available, bank_count=banks),
                }),
            ),
        })
        live = sum(size for _, size, _ in spans) * page
        allocs, bindings = [], []
        for generation, (offset, size, slots) in enumerate(spans, start=1):
            extent = [generation, base + offset * page, size * page, size * page, page, 0, 0]
            allocs.append([0, 1, 1, 2, 1, 0, *extent])
            bindings.extend([2, 1, 1, 2, 1, slot, *extent] for slot in slots)
        roots = [[base, reserved]]
        output = tmp_path / "output"
        execution = output / "execution"
        execution.mkdir(parents=True)
        (execution / "NATIVE_STEP_WORDS.bin").touch()
        template = write(tmp_path / "template.json", program)
        failed_program = write(output / "PROGRAM.json", program)
        snapshot = write(execution / "ALLOCATION_FAILURE_SNAPSHOT.json", dict(
            allocation_receipts=allocs + bindings,
            allocation_receipt_columns=["kind", "block", "step", "event", "binary", "cell",
                "generation", "address_per_bank", "bytes_per_bank", "requested_SDK_per_bank",
                "alignment", "segment", "serial_epoch"],
            allocation_receipt_kind=dict(allocate=0, retire=1, bind_cell=2),
            allocation_receipt_blocks={"first": 1}, memory_domain="DRAM",
            SDK_allocations_routed=len(allocs), physical_segments_base_and_per_bank_bytes=roots,
            reserved_global_bytes=available, peak_live_routed_workspace_bytes_NOT_total_device_peak=banks * live,
        ))
        runtime = write(tmp_path / "runtime.json", {})
        leases = [dict(mode="READ", path="reset", inherited_fd=11),
                  dict(mode="WRITE", path="card", inherited_fd=12)]
        error = dict(requested_aligned_per_bank=4 * page, alignment=page, reserved_per_bank=reserved,
                     free_per_bank=reserved - live, largest_free_per_bank=3 * page,
                     live_per_bank=live, banks=banks, segments=1, live_buffers=len(spans))
        write(execution / "native_program_metrics.json", dict(
            status="FAILED", worker_status="failed", device_close_failure_owners_quarantined=False,
            phase="step_1_first_3", allocator_failure_snapshot=snapshot,
            error="OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;"
                  + ";".join(f"{name}={value}" for name, value in error.items()),
            prepared_program_worker=dict(runtime=runtime, program=dict(failed_program, template=template),
                                         inherited_hardware_leases=leases),
        ))
        job = tmp_path / "job"
        job.mkdir()
        write(job / "request.json", {"context": dict(device="fixture-device",
              lease_paths=[lease["path"] for lease in leases],
              lease_descriptors=[lease["inherited_fd"] for lease in leases])})
        write(job / "supervision.json", dict(returncode=1, safety_event=None, device="fixture-device"))
        facts = dict(banks=banks, safety_reserve_global_bytes=0, free_per_bank=reserved,
                     largest_free_per_bank=reserved, owned_arena_per_bank=reserved)
        (job / "runtime.log").write_text(f"PRELAUNCH_MEMORY {json.dumps(facts)}\n")
        return program, template, runtime, output, job, page, len(allocs)

    return stage


@pytest.mark.parametrize(("case", "split", "total_capacity"), [
    ("contiguous", False, False),
    ("offsets", True, False),
    ("total_capacity", True, True),
])
def test_recording_pressure_prefers_only_a_contiguous_dead_generation(
    tmp_path, recording_pressure, case, split, total_capacity,
):
    program, template, runtime, output, job, page, allocations = recording_pressure(
        split=split, total_capacity=total_capacity,
    )
    retained = tmp_path / "retained"
    receipt = recording_retirement.prepare(
        program, template=template, output=output, retained_output=retained,
        job=job, manifest={"runtime": runtime},
    )
    output.rename(retained)
    candidate = recording_retirement.bind(program, template, receipt)
    proof = read(receipt["path"])["proof"]
    if case == "offsets":
        assert proof["independent_interval_check"]["no_overlapping_live_intervals"]
        assert candidate[recording_retirement.OFFSETS]["planned_requests"] == allocations + 1
        assert candidate == dict(program, observed_workspace_retry=receipt,
                                  **{recording_retirement.OFFSETS: candidate[recording_retirement.OFFSETS]})
    else:
        attribution = dict(before_event=3, attributed_per_bank=4 * page)
        if case == "contiguous":
            attribution.update(contiguous_generation=1, contiguous_bytes_per_bank=4 * page)
        assert proof["measured_retirement_attribution"] == attribution
        assert proof["required_future_input_negative_control"] == ["cycle_0", 3, 420]
        assert proof["actual_release_or_physical_fit_verified"] is False
        assert candidate == dict(program, observed_workspace_retry=receipt,
                                  owner_completion_retirement=candidate["owner_completion_retirement"])


def test_metadata_fragmentation_uses_the_stock_arena_before_recording(tmp_path):
    event = "step_1_first_0"
    program = {
        "blocks": {"first": [{"kind": "submit"}]},
        stock_metadata_workspace.FIELD: {"contract": stock_metadata_workspace.COMPLETE_CONTRACT},
        "experimental_owned_forward": {"actual_allocator_safety_reserve_bytes": 4096},
    }
    failure = dict(status="FAILED", phase=event, device_close_failure_owners_quarantined=False,
        error="OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;",
        compile_load_failure=dict(contract="ORIGINAL_STOCK_METADATA_PREPARATION_BOUNDARY_V1",
                                  genuine_CQ_drain=True, numerical_submissions=0, phase=event))
    assert _owned_arena_boundary(program, failure) is None
    assert _owned_arena_boundary(program, failure, metadata=True) == ("first", 0)
    failure["compile_load_failure"]["numerical_submissions"] = 1
    assert _owned_arena_boundary(program, failure, metadata=True) is None

    roots = [[20480, 16384], [4096, 4096]]
    view = dict(banks=1, safety_reserve_global_bytes=4096, free_per_bank=24576,
                largest_free_per_bank=16384, per_bank_bytes=16384, reserved=True,
                all_owned_interleaved_DRAM_in_both_bodies=True)
    layout = dict(physical_segments_base_and_per_bank_bytes=roots, reserved_global_bytes=20480,
                  SDK_allocations_routed=0, SDK_logical_retirements=0, allocation_receipts=[])
    log = tmp_path / "runtime.log"
    log.write_text(f"METADATA_DRAM_SEGMENT_RESERVATIONS {json.dumps(layout)}\n"
                   f"STOCK_LOSS_METADATA_WORKSPACE {json.dumps(view)}\n")
    assert _observed_invocation_roots(program, log, roots) is None
    assert _observed_invocation_roots(program, log, roots, metadata=True) == roots


def test_metadata_placement_extends_only_after_matching_a_distinct_body(tmp_path):
    def write(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return pin(path)

    def failed(phase):
        return dict(status="FAILED", phase=phase, device_close_failure_owners_quarantined=False,
            error="OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;",
            compile_load_failure=dict(contract="ORIGINAL_STOCK_METADATA_PREPARATION_BOUNDARY_V1",
                                      genuine_CQ_drain=True, numerical_submissions=0, phase=phase))

    program = {
        "blocks": {"first": [{"kind": "submit"}], "cycle_0": [{"kind": "submit"}]},
        "variant_schedule": {"startup": [], "cycle": [{"block": "cycle_0"}]},
        stock_metadata_workspace.FIELD: {"contract": stock_metadata_workspace.COMPLETE_CONTRACT},
    }
    startup = failed("step_1_first_0")
    recurrent = failed("step_2_cycle_0_0")
    previous = write("startup-retry.json", dict(contract=recording_retirement.CONTRACT,
        observed_fragmentation_offsets={}, failed_execution=write("startup-failure.json", startup)))
    placed = dict(program, observed_workspace_retry=previous,
                  **{recording_retirement.METADATA_OFFSETS: {"planned_requests": 12}})
    request = {"context": {"observed_workspace_retry": previous}}
    matching = write("matched.json", {"fixed_offset_matched_requests": 12,
        "fixed_offset_prefix_requests": 12, "SDK_allocations_routed": 27})
    partial = write("partially-matched.json", {"fixed_offset_matched_requests": 11,
        "fixed_offset_prefix_requests": 12, "SDK_allocations_routed": 27})
    select = recording_retirement._later_metadata_preparation
    assert select(program, placed, recurrent, matching, request) == previous
    assert select(program, placed, startup, matching, request) is None
    assert select(program, placed, recurrent, partial, request) is None
    assert select(program, placed, recurrent, matching, {"context": {}}) is None
