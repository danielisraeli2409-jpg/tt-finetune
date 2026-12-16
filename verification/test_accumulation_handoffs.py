"""Regression checks for optimizer vs. frame ownership at accumulation boundaries."""
from types import SimpleNamespace

import pytest
import torch

from native_engine.deferred_sdk import FIELD, recording_scope
from tt_finetune.runtime.dense_compiled_dropout import pack_threefry_state
from tt_finetune.runtime.dense_phased_dropout import (
    PhasedDropoutController, PhasedDropoutPlan, PhasedDropoutSite, SeedPhase,
)
from tt_finetune.runtime.native_gradient_window import PackedGradientWindow
from tt_finetune.runtime.native_threefry_inputs import attach_threefry_auxiliary, direct_threefry_inputs
from tt_finetune.runtime.native_update_contract import NativeUpdateContracts
from tt_finetune.runtime.streamed_training_engine import StreamedTrainingEngine


def test_geometry_handoff_does_not_authorize_checkpoint_or_cross_generation():
    engine = StreamedTrainingEngine.__new__(StreamedTrainingEngine)
    engine.packed = object()
    engine.update_engine = SimpleNamespace(optimizer_state=object())
    engine._pending_shape = engine._pending_gradients = None
    window = PackedGradientWindow(engine, microbatches=3)
    engine.validate_geometry_boundary()
    window.completed, window.arena = 1, object()
    engine.validate_geometry_boundary()
    with pytest.raises(RuntimeError, match="complete accumulated"):
        engine.validate_checkpoint_boundary()
    for obj, key, value in (
            (window, "failed", True), (window, "bound", True), (window, "completed", 3),
            (window, "arena", None), (window, "optimizer_consumed", True),
            (engine, "_pending_gradients", object()), (engine, "_pending_shape", (2, 192)),
            (engine.update_engine, "optimizer_state", object())):
        old = getattr(obj, key)
        setattr(obj, key, value)
        with pytest.raises(RuntimeError):
            engine.validate_geometry_boundary()
        setattr(obj, key, old)


def test_discarded_prefix_uses_physical_planner_only_for_owned_fresh_tape():
    manifest = dict(source_free_preparation=True, execution_scope="full_step_resident")
    profile = {FIELD: {}}
    args = dict(auto_smoke=False, runtime_mode="isolated", save_strategy="none")
    request = dict(stop_after=2, args=args, context=dict(discarded_smoke_steps=2))
    assert recording_scope(profile, manifest, request) is None
    for ctx in ({}, {"discarded_smoke_steps": 1}, {"discarded_smoke_steps": True},
                {"discarded_smoke_steps": 2, "direct_training_only_smoke": True}):
        assert recording_scope(profile, manifest, dict(request, context=ctx)) == "checkpoint_cadence"
    args["save_strategy"] = "steps"
    assert recording_scope(profile, manifest, request) == "checkpoint_cadence"


def test_three_fry_matches_original_keys_across_short_epoch_and_repeated_consumers():
    site = PhasedDropoutSite("input", "start", 0, 0.1, (1, 64, 64), "bf16")
    plan = PhasedDropoutPlan(1234, 2, (SeedPhase("start", 0),), (site,))
    controller = PhasedDropoutController(plan, model_seed=44)
    doc = direct_threefry_inputs(controller.provenance(), ["input", "input"], dict(B=1, S=64))
    ports = [(f"threefry_state_{i:06d}", 12, 4, (32, 32), (32, 1), 4096) for i in range(2)]
    active = SimpleNamespace(batch_size=1, sequence_length=64, ports=ports)
    program = {"original_compiled_threefry_inputs": doc, "geometry": doc["geometry"]}
    owner = attach_threefry_auxiliary(program, lambda batch: {}, NativeUpdateContracts(1, 64, 3, ()))
    clock = 0
    for step, count in enumerate((3, 1, 3)):
        for index in range(count):
            controller.set_microstep(clock)
            expected = pack_threefry_state(controller.frame().key(site))
            values = owner.for_microbatch(None, active, optimizer_update=step, microbatch_index=index,
                                          completed_microbatches=clock)
            assert len(values) == 2 and all(torch.equal(value, expected) for value in values.values())
            clock += 1
    with pytest.raises(ValueError, match="clock"):
        owner.for_microbatch(None, active, optimizer_update=2, microbatch_index=1, completed_microbatches=2)


def _direct_window(count):
    from native_engine.planning import DIRECT_FIXED_GEOMETRY_CONTRACT, _ordered_blocks_identity
    from tt_finetune.runtime.native_update_contract import microbatch_role

    geo = dict(R=7, B=2, S=96)
    ports = [dict(role=microbatch_role(i, "labels")) for i in range(count)]
    blocks = {"first": [], "body": []}
    phases = {k: [] for k in blocks}
    schedule = dict(version=1, minimum_runtime_steps=1, startup=[],
                    cycle=[dict(block="body", entry_bindings=[], bindings=[])],
                    retention="COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT")
    scope = dict(contract=DIRECT_FIXED_GEOMETRY_CONTRACT, prefix=1, period=1,
                 observed_symbolic_updates=4, verified_operand_joins=1, optimizer_state_owners=[1],
                 variant_schedule_sha256=_ordered_blocks_identity(schedule),
                 phase_partitions_sha256=_ordered_blocks_identity(phases),
                 ordered_blocks_sha256=_ordered_blocks_identity(blocks))
    lifetime = dict(contract="COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1",
                    genuine_CQ_completion_before_release=True,
                    initial_snapshot_and_all_opaque_cache_pins_still_owned=True,
                    owner_policy=dict(selection="ACTUAL_MODULE_DEPENDENCY_GRAPH;NO_SOURCE_LAYER_TAG_ASSUMPTION"))
    window = dict(microbatch_geometries=[geo] * count, ports=list(ports))
    program = dict(blocks=blocks, geometry=geo, body_geometry={k: geo for k in blocks},
                   ports=ports, trace_replay=False, all_submit_inputs_MAY_READ_WRITE=True,
                   no_physical_alias_or_readonly_credit=True, variant_schedule=schedule,
                   direct_placement_scope=scope, direct_physical_boundaries=dict(phase_partitions=phases),
                   experimental_owned_forward=dict(contract=DIRECT_FIXED_GEOMETRY_CONTRACT,
                                                   optimizer_state_cells=[1]),
                   gradient_accumulation_steps=count, device_schedule=dict(mode="full_step_resident"),
                   experimental_compile_load_lifetimes=lifetime,
                   source_phase_label_contract="ORDERED_MICROBATCH_SOURCE_REGIONS_V1",
                   input_window_variants=[window], body_input_window_variant={k: 0 for k in blocks})
    return program


@pytest.mark.parametrize("count", [2, 3, 4])
def test_retirement_uses_verified_window_ports_only(count):
    from native_engine.interface_owner_retirement import _retirement_inputs

    program = _direct_window(count)
    window, = program["input_window_variants"]
    assert _retirement_inputs(program) is None
    assert _retirement_inputs(program, module_dependency_only=True) is not None
    for field in ("evaluation_schedule", "geometry_variants", "checkpoint_schedule"):
        assert _retirement_inputs({**program, field: {}}, module_dependency_only=True) is None
    window["ports"].reverse()
    with pytest.raises(ValueError, match="ordered typed ports"):
        _retirement_inputs(program, module_dependency_only=True)


@pytest.mark.parametrize("count", [2, 3, 4])
def test_packed_rng_preserves_frame_ports_and_excludes_transport_images(count):
    from native_engine.stochastic_attention import ordered_stochastic_window, phased_standalone_modules
    from tt_finetune.runtime.native_update_contract import microbatch_role

    program = _direct_window(count)
    assert not ordered_stochastic_window(program)
    sites = (
        PhasedDropoutSite("input", "input", 0, 0.1, (2, 96, 64), "bf16", "functional_dropout"),
        PhasedDropoutSite("layer0.probability", "decoder", 0, 0.1, (4, 96, 96), "f32"),
        PhasedDropoutSite("layer0.attention_residual", "decoder", 1, 0.1, (2, 96, 64), "f32"),
        PhasedDropoutSite("layer0.mlp_residual", "decoder", 2, 0.1, (2, 96, 64), "bf16"),
    )
    plan = PhasedDropoutPlan(1234, 2, (SeedPhase("input", 0), SeedPhase("decoder", 1)), sites)
    key = PhasedDropoutController(plan, model_seed=44)
    program["original_compiled_threefry_inputs"] = direct_threefry_inputs(
        key.provenance(), [site.identity for site in sites], program["geometry"])
    program["modules"] = [dict(image=dict(binary_id=i)) for i in range(3)]
    ports = [dict(role=microbatch_role(i, f"threefry_state_{j:06d}"), data_type_enum=12,
                  itemsize=4, shape=[32, 32], stride=[32, 1], bytes=4096)
             for i in range(count) for j in range(len(sites))]
    program["ports"].extend(ports)
    program["input_window_variants"][0]["ports"].extend(ports)
    assert ordered_stochastic_window(program)
    assert phased_standalone_modules(program, {1}) == program["modules"][::2]
    ports[-1]["role"] = ports[-2]["role"]
    with pytest.raises(ValueError, match="ordered ThreeFry"):
        phased_standalone_modules(program, {1})


def test_direct_loader_requires_verified_update_cadence():
    from native_engine.direct_inputs import bind_update_cadence
    config = SimpleNamespace(gradient_accumulation_steps=3)
    cadence = dict(contract="OBSERVED_OPTIMIZER_UPDATE_CADENCE_V1", scope="observed_period",
                   windows=[dict(divisor=d, geometries=[[2, 256]] * d) for d in (3, 1)])
    with pytest.raises(ValueError, match="differ"):
        bind_update_cadence(config, cadence, 2, dict(B=2, S=256), 5)
    with pytest.raises(ValueError, match="proven"):
        bind_update_cadence(config, cadence, 3, dict(B=2, S=224), 5)
    assert not hasattr(config, "_tt_native_accumulation_candidate")
    assert bind_update_cadence(config, cadence, 3, dict(B=2, S=256), 5) == (3, 1)
    assert config._tt_native_accumulation_candidate is True


def test_dense_window_checks_actual_padded_abi_and_worker_budget():
    from native_engine.layerwise_worker import bind_gradient_window
    from tt_finetune.runtime.streamed_memory import dense_gradient_window, verify_dense_gradient_window
    from tt_finetune.runtime.dense_packed_state import DenseGradientLayout
    from tt_finetune.kernels.optimizer_gradient_arena_planner import GradientArenaSlice

    shapes = [(33, 64), (160, 33)]
    reserve = dense_gradient_window(shapes, 3)
    assert reserve["storage"] == dense_gradient_window(shapes, 8)["storage"]
    assert reserve["padded_matrices"] == [[64, 64, 1], [160, 64, 1]]
    limit = reserve["reserve_bytes"] + 4096
    memory = dict(gradient_window=reserve, guarded_dram_bytes=limit, estimated_peak_bytes=4097,
                  dense_layerwise=dict(guarded_dram_bytes=limit))
    config = SimpleNamespace(gradient_accumulation_steps=3)
    with pytest.raises(ValueError, match="exceeds"):
        bind_gradient_window(config, memory, 3)
    assert not hasattr(config, "_tt_native_accumulation_candidate")
    memory["estimated_peak_bytes"] = 4096
    bind_gradient_window(config, memory, 3)
    slices = (GradientArenaSlice("a", 0, 4, (64, 64)), GradientArenaSlice("b", 4, 10, (160, 64)))
    packed = SimpleNamespace(abi_version="dense_adapters_v1", trainable_pages=torch.empty(448,32,dtype=torch.bfloat16),
                             gradient_plan=DenseGradientLayout(slices, 14))
    verify_dense_gradient_window(config, packed)
    packed.gradient_plan = DenseGradientLayout((slices[0], GradientArenaSlice("b",4,10,(64,160))),14)
    with pytest.raises(ValueError, match="differ"):
        verify_dense_gradient_window(config, packed)


def test_postnorm_splitmix_preserves_frame_stream_after_short_window():
    from tt_finetune.runtime import native_splitmix_inputs as sm
    from tt_finetune.runtime.dense_dropout import DenseDropoutFrame, DenseDropoutSite, RNG_CONTRACT

    site = DenseDropoutSite("residual", 0.2)
    identity = dict(seed=1234, microstep_contract=sm.BATCHED_CLOCK,
                    rng_contract=RNG_CONTRACT, sites=[site.provenance()],
                    physical_sequence_buckets=[32], physical_batch_size=2)
    doc = dict(contract=sm.DIRECT_CONTRACT, identity=identity, matrix_shape=[64, 32],
               ordered_site_slices=[[0, 0], [0, 32], [0, 0], [0, 32]],
               accumulation=3, bytes_per_frame=4*2048, verified_compiled_updates=5,
               frame_clock="completed_microbatches")
    program = dict(geometry=dict(B=2, S=32), original_splitmix_inputs=doc, gradient_accumulation_steps=3)
    specs = sm.direct_splitmix_port_specs(doc)
    active = SimpleNamespace(batch_size=2, sequence_length=32, ports=tuple(
        (name, s["data_type_enum"], s["itemsize"], s["shape"], s["stride"], s["bytes"])
        for name, s in specs.items()))
    generate = sm.attach_auxiliary(program, lambda _: {}).for_microbatch
    for update, micro, clock in [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3), (1, 2, 4)]:
        values = generate(None, active, optimizer_update=update, microbatch_index=micro,
                          completed_microbatches=clock)
        reference = DenseDropoutFrame(1234, clock)
        for i, name in enumerate(specs):
            expected = reference.binary_mask(site, full_shape=(64, 32), row_start=i % 2 * 32, rows=32)
            assert torch.equal(values[name], expected)
    with pytest.raises(ValueError, match="clock"):
        generate(None, active, optimizer_update=1, microbatch_index=0, completed_microbatches=4)
    assert tuple(sm._frame_roles(["labels", "micro1.labels"], 3)) == (0, 1)
    with pytest.raises(ValueError, match="ordered"):
        sm._frame_roles(["labels", "micro2.labels"], 3)


def test_single_phase_compiled_accumulation_checks_key_schedule_and_sites():
    from tt_finetune.runtime.dense_compiled_dropout import (
        CompiledTTDropoutController, CompiledTTDropoutSchedule,
    )
    from tt_finetune.runtime.dense_dropout import DenseDropoutSite
    from tt_finetune.runtime.dense_training_engine import DenseTrainingEngine

    site = DenseDropoutSite("hidden", 0.1)
    controller = CompiledTTDropoutController(
        seed=77, schedule=CompiledTTDropoutSchedule(23, 1, 4), sites=(site,))
    doc = direct_threefry_inputs(dict(controller.provenance(), seed=77),
                                 ["hidden", "hidden"], dict(B=1, S=96))
    active = SimpleNamespace(batch_size=1, sequence_length=96, ports=[
        (f"threefry_state_{i:06d}", 12, 4, (32, 32), (32, 1), 4096) for i in range(2)])
    program = {"original_compiled_threefry_inputs": doc, "geometry": doc["geometry"]}
    owner = attach_threefry_auxiliary(program, lambda batch: {}, NativeUpdateContracts(1, 96, 3, ()))
    engine = DenseTrainingEngine.__new__(DenseTrainingEngine)
    engine.dropout_controller = controller
    engine.chain = SimpleNamespace(_pending=False, _failed=False)
    controller.set_microstep(2)
    lifetime = engine.validate_accumulation_window()
    for micro in range(3):
        controller.set_microstep(2 + micro)
        expected = pack_threefry_state(controller.frame().key(site))
        values = owner.for_microbatch(None, active, optimizer_update=1, microbatch_index=micro,
                                      completed_microbatches=2 + micro)
        assert len(values) == 2 and all(torch.equal(value, expected) for value in values.values())
    window = SimpleNamespace(microbatch_lifetime=lifetime, completed=3)
    controller.schedule = CompiledTTDropoutSchedule(23, 1, 5)
    with pytest.raises(RuntimeError, match="stochastic microbatch"):
        engine.retire_accumulation_microbatch(None, window)
    engine.chain._pending = True
    with pytest.raises(RuntimeError, match="pending decoder"):
        engine.validate_accumulation_window()
