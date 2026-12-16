from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from native_engine import NativeEngine, direct_fit, launch, layerwise, request
from native_engine.memory_policy import FullResidentMemoryDeclined
from native_engine.training import DIRECT_BINDING_STATUS, NativePublicBinding
from tt_finetune import FastTTModel, SFTTrainer
from tt_finetune.errors import TTCompileError, TTDependencyError, TTOutOfMemoryError
from tt_finetune.runtime import native_resume


def test_compile_cache_lists_native_artifacts_without_initializing_backend(tmp_path, monkeypatch):
    from tt_finetune import TrainingArguments

    args = TrainingArguments(output_dir=tmp_path / "output", compile_cache_dir=str(tmp_path / "cache"))
    model = FastTTModel.from_pretrained("fixture/checkpoint", max_seq_length=128)
    trainer = SFTTrainer(model=model, args=args, train_dataset=[{"text": "prepared later"}])
    root = Path(args.compile_cache_dir).resolve() / "native"
    expected = {
        "prepared_requests": ("compilations/direct-fit-one/binding.json",
                              "compilations/direct-fit-one/retained-binding.json"),
        "numerical_graphs": ("direct-numerical-graphs/graph.json",),
        "optimized_logical_programs": ("direct-linked-programs/linked.json",),
        "runtime_builds": ("runtimes/runtime/build.json",),
    }
    for paths in expected.values():
        for name in paths:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")

    def unexpected():
        pytest.fail("compile cache inventory initialized the compatibility backend")

    monkeypatch.setattr(trainer, "_prepare_engine_data", unexpected)
    report = trainer.compile_cache()
    assert trainer._backend is None
    assert report["cache_kind"] == "native_execution_artifacts"
    assert report["cache_path"] == str(root / "autotune-profiles.json")
    assert report["profile_count"] == 0
    assert report["artifact_listing_is_not_integrity_or_hardware_acceptance"]
    for key, names in expected.items():
        assert report[key] == [str(root / name) for name in names]

    trainer.backend = SimpleNamespace(profile_cache_inventory=lambda: {"legacy": True})
    assert trainer.compile_cache() == {"legacy": True}


def test_public_failure_report_retains_typed_candidate_evidence(monkeypatch):
    model = FastTTModel.from_pretrained("fixture/checkpoint", max_seq_length=128)
    trainer = SFTTrainer(model=model, train_dataset=[{"text": "test"}])
    decline = request.CandidateDeclined(
        "full_step_resident", "placement", "capacity", "over budget",
        evidence={"available_bytes": 10, "required_bytes": 11})
    failure = request.unrepresented_request([decline])

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(NativeEngine, "_fit_context", fail)
    with pytest.raises(TTOutOfMemoryError) as raised:
        trainer.train()
    assert raised.value is failure
    report = trainer.execution_report()
    assert report["status"] == "failed"
    assert report["error_type"] == "TTOutOfMemoryError"
    assert report["candidate_declines"] == [decline.to_dict()]


def test_packaged_compiler_helpers_use_the_original_linker_reference(monkeypatch, tmp_path):
    from native_engine.optimization import pin
    from tt_finetune.runtime import native_compiler_tools, native_creator_tools, native_prebuilt

    document = {"files": {}, "runtime_build": {}}
    for name in native_prebuilt.FILES:
        path = tmp_path / name
        path.write_text(name)
        path.chmod(0o755)
        document["files"][name] = {"bytes": path.stat().st_size, "sha256": pin(path)["sha256"]}
    provenance = tmp_path / "PROVENANCE.json"
    provenance.write_text("{}")
    metadata_source = tmp_path / "program_metadata.cpp"
    metadata_source.touch()
    document["metadata_sources"] = dict(
        provenance_sha256=pin(provenance)["sha256"], source_sha256=pin(metadata_source)["sha256"])
    document["creator_sources"] = {name: {} for name in native_prebuilt.FILES if "." not in name}
    monkeypatch.setattr(native_prebuilt, "asset_directory", lambda: tmp_path)
    monkeypatch.setattr(native_prebuilt, "package_manifest", lambda *_: (document, {}))
    monkeypatch.setattr(native_compiler_tools, "compiler_resources", lambda: tmp_path)
    monkeypatch.setattr(native_creator_tools, "creator_source_inputs", lambda **_: ({}, None, None))
    monkeypatch.setattr(native_creator_tools, "_retention_source_inputs", lambda _: ({}, None, None))

    tools, _, runtime, _ = native_prebuilt.load_packaged_components(object(), {})
    assert tools["helpers"]["metadata"] == pin(tmp_path / "metadata.so")
    assert tools["helpers"]["source_creators"] == pin(tmp_path / "source-creator-ports")
    assert all(helper == pin(tmp_path / name) for name, (helper, _) in tools["retention_tools"].items())
    assert runtime["bytes"] == (tmp_path / "unified_native.so").stat().st_size
    document["files"]["metadata.so"]["bytes"] += 1
    with pytest.raises(ValueError, match="Packaged Native HOST artifact differs"):
        native_prebuilt.load_packaged_components(object(), {})


@pytest.fixture
def normalized_request(monkeypatch):
    # The explicit-mask candidate inspects the adapter before dispatch.
    model = FastTTModel.from_pretrained("fixture/checkpoint", max_seq_length=128)
    context = SimpleNamespace(args=object(), data_config=SimpleNamespace(), model=model)
    plan = SimpleNamespace(batch_size=1)
    monkeypatch.delenv("TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE", raising=False)
    monkeypatch.setattr(launch, "launch_profile", lambda args: {"allow_integration_candidates": False})
    monkeypatch.setattr(native_resume, "prepare_resume_request", lambda *a: False)
    monkeypatch.setattr(request, "prepare_context_data", lambda *a, **k: plan)
    monkeypatch.setattr(request, "selected_layerwise", lambda *a, **kw: None)
    return context, plan


def test_training_dispatches_direct_without_candidate_flag(monkeypatch, normalized_request):
    context, plan = normalized_request
    selected, result = (None,) * 8, object()

    def run(actual_context, actual_plan, choice, *, fit_started_ns, resume, stop_after, layerwise_alternate):
        assert (actual_context, actual_plan, choice) == (context, plan, selected)
        assert (fit_started_ns, resume, stop_after) == (10, False, 4)
        assert layerwise_alternate is None
        return result

    monkeypatch.setattr(direct_fit, "direct_request", lambda *a, **k: selected)
    monkeypatch.setattr(direct_fit, "run_direct_fit", run)
    assert request.train_context(context, stop_after=4, fit_started_ns=10) is result


def test_training_dispatches_original_layerwise(monkeypatch, normalized_request):
    context, _ = normalized_request
    result = object()

    def train(*, resume, stop_after):
        assert (resume, stop_after) == (False, 2)
        return result

    monkeypatch.setattr(request, "selected_layerwise", lambda *a, **kw: SimpleNamespace(train=train))
    assert request.train_context(context, stop_after=2) is result


def test_preupdate_layerwise_decline_preserves_the_direct_candidate(
        monkeypatch, normalized_request, tmp_path):
    from tt_finetune.errors import classify_runtime_error

    context, plan = normalized_request
    selection = (None, None, None, None, None, {"policy": "original_loss"}, False, 5)
    decline = request.CandidateDeclined(
        "layerwise", "loaded_numerical_contract", "numerical_contract", "owner declined",
        evidence={"path": "LAYERWISE_NUMERICAL_DECLINE.json"})
    result = SimpleNamespace(output_dir=tmp_path, artifacts={})
    calls = []

    def train(*, resume, stop_after):
        calls.append("layerwise")
        assert (resume, stop_after) == (False, 5)
        raise classify_runtime_error(decline)

    rejected = SimpleNamespace(train=train, numerical_candidate=lambda: {"owner": "same"})

    def run(actual_context, actual_plan, choice, **kwargs):
        calls.append("direct")
        assert (actual_context, actual_plan, choice) == (context, plan, selection)
        assert kwargs["layerwise_alternate"] is None
        return result

    monkeypatch.setattr(request, "selected_layerwise", lambda *a, **kw: rejected)
    monkeypatch.setattr(layerwise, "prepare_original_layerwise", lambda *a, **kw: rejected)
    monkeypatch.setattr(direct_fit, "direct_request", lambda *a, **kw: selection)
    monkeypatch.setattr(direct_fit, "run_direct_fit", run)
    assert request.train_context(context, stop_after=5) is result
    assert calls == ["layerwise", "direct"]
    path = tmp_path / "NATIVE_CANDIDATE_DECLINES.json"
    assert json.loads(path.read_bytes()) == [decline.to_dict()]


@pytest.mark.parametrize("tail,grouped,decline,expected", [
    (32, True, False, ["layerwise"]),
    (96, True, True, ["layerwise", "direct"]),
    (0, True, False, ["direct"]),
    (32, False, False, ["direct"]),
])
def test_plain_batched_prefers_only_a_complete_ordered_tail(
        monkeypatch, normalized_request, tmp_path, tail, grouped, decline, expected):
    context, plan = normalized_request
    plan.batch_size = 3
    selection = (None, None, None, None, SimpleNamespace(norm_kind="rms_norm"), None, True, 5)
    calls = []
    result = SimpleNamespace(output_dir=tmp_path, artifacts={})
    owners = dict(ordered_attention=dict(serial_example_replay_batch=3, causal_packets=True,
                                        original_tail_query_tokens=tail),
                  batch_attention_grouped_transport=dict(tiled_projection_adjoint=grouped))
    alternate = layerwise.OriginalLayerwiseExecution.__new__(layerwise.OriginalLayerwiseExecution)
    alternate._layerwise_loss = dict(batch=3)
    alternate._layerwise_tail_geometries = alternate._layerwise_physical_sequences = ()
    alternate._phase_owners = lambda: (False, None, owners)
    alternate.numerical_candidate = lambda: owners

    def train(**kwargs):
        calls.append("layerwise")
        if decline:
            raise request.CandidateDeclined("layerwise", "preparation", "capacity", "does not fit")
        return result

    def run(*args, **kwargs):
        calls.append("direct")
        assert kwargs["layerwise_alternate"] is (None if decline else alternate)
        return result

    alternate.train = train
    monkeypatch.setattr(layerwise, "prepare_original_layerwise", lambda *a, **kw: alternate)
    monkeypatch.setattr(direct_fit, "direct_request", lambda *a, **kw: selection)
    monkeypatch.setattr(direct_fit, "run_direct_fit", run)
    assert request.train_context(context, stop_after=5) is result
    assert calls == expected


def test_layerwise_runtime_failure_stops_without_trying_direct(monkeypatch, normalized_request):
    context, _ = normalized_request

    def fail(**kwargs):
        raise RuntimeError("unverified Layerwise execution failure")

    def unexpected(*args, **kwargs):
        pytest.fail("Direct was selected after an unverified Layerwise failure")

    monkeypatch.setattr(request, "selected_layerwise", lambda *a, **kw: SimpleNamespace(train=fail))
    monkeypatch.setattr(direct_fit, "direct_request", unexpected)
    with pytest.raises(RuntimeError, match="unverified Layerwise execution failure"):
        request.train_context(context)


@pytest.mark.parametrize("verified", [True, False])
def test_smoke_recovers_only_from_a_verified_layerwise_decline(monkeypatch, normalized_request, verified):
    from tt_finetune.runtime import native_smoke

    context, plan = normalized_request
    decline = request.CandidateDeclined("layerwise", "loaded_numerical_contract", "numerical_contract",
                                       "loaded owner declined before training")
    failure = decline if verified else TTOutOfMemoryError("allocation failed during smoke")
    selected, backend, result = object(), SimpleNamespace(binding=object(), tokenizer=object()), object()
    calls = []

    def layerwise_smoke(steps):
        assert steps == 2
        calls.append("layerwise")
        raise failure

    @contextmanager
    def prepare(actual_context, actual_plan, choice, *, fit_started_ns, stop_after):
        assert (actual_context, actual_plan, choice, stop_after) == (context, plan, selected, 2)
        calls.append("direct")
        yield backend, None, None, None

    def direct_smoke(owner, *, binding, prepared_data, tokenizer, steps, launch):
        assert (owner, binding, prepared_data, tokenizer, steps) == (backend, backend.binding, plan, backend.tokenizer, 2)
        return result

    monkeypatch.setattr(request, "selected_layerwise", lambda *a, **kw: SimpleNamespace(smoke=layerwise_smoke))
    monkeypatch.setattr(direct_fit, "direct_request", lambda *a, **kw: selected)
    monkeypatch.setattr(direct_fit, "prepare_direct_fit", prepare)
    monkeypatch.setattr(native_smoke, "run_native_smoke", direct_smoke)
    if verified:
        assert request.inspect_context(context, "smoke", steps=2) is result
        assert calls == ["layerwise", "direct"]
    else:
        with pytest.raises(TTOutOfMemoryError) as raised:
            request.inspect_context(context, "smoke", steps=2)
        assert raised.value is failure
        assert calls == ["layerwise"]


@pytest.mark.parametrize("decline_kind", ["analytical_estimate", "capacity", "verified_recording"])
def test_compatible_layerwise_can_follow_a_preupdate_direct_decline(
        monkeypatch, normalized_request, tmp_path, decline_kind):
    context, plan = normalized_request
    plan.fingerprint = "same-prepared-inputs"
    selection = (None, None, None, None, None, {"policy": "original_loss"}, False, 5)
    monkeypatch.setattr(direct_fit, "direct_request", lambda *a, **kw: selection)
    result = SimpleNamespace(output_dir=tmp_path, artifacts={})
    calls = []

    def train(*, resume, stop_after):
        assert not resume and stop_after == 5
        calls.append("layerwise")
        return result

    alternate = SimpleNamespace(train=train)

    def prepare(*args, **kwargs):
        assert args == (context, plan)
        assert kwargs["direct_bounded_loss"] == selection[5]
        return alternate

    def run(*args, **kwargs):
        assert kwargs["layerwise_alternate"] is alternate
        calls.append("direct")
        if decline_kind == "verified_recording":
            decline = FullResidentMemoryDeclined({"reason": "verified preupdate recording decline"}, plan.fingerprint)
            decline.preparation_phases = {"compile_seconds": 1}
            raise decline
        raise request.CandidateDeclined("direct", "preparation", decline_kind, "resource plan declined")

    monkeypatch.setattr(layerwise, "prepare_original_layerwise", prepare)
    monkeypatch.setattr(direct_fit, "run_direct_fit", run)
    assert request.train_context(context, stop_after=5) is result
    assert calls == ["direct", "layerwise"]
    assert list(result.artifacts) == (["full_resident_workspace_admission"] if decline_kind == "verified_recording"
                                     else ["native_candidate_declines"])


def test_native_execution_failure_does_not_fall_through_to_another_candidate(
        monkeypatch, normalized_request):
    context, _ = normalized_request
    selection = (None, None, None, None, None, {"policy": "original_loss"}, False, 5)
    monkeypatch.setattr(direct_fit, "direct_request", lambda *a, **kw: selection)

    def unexpected(**kwargs):
        pytest.fail("Selected a different training strategy after an unverified runtime failure")

    def fail(*args, **kwargs):
        raise RuntimeError("unverified runtime failure")

    monkeypatch.setattr(layerwise, "prepare_original_layerwise",
                        lambda *a, **kw: SimpleNamespace(train=unexpected))
    monkeypatch.setattr(direct_fit, "run_direct_fit", fail)
    with pytest.raises(RuntimeError, match="unverified runtime failure"):
        request.train_context(context)


def test_unrepresented_training_and_inspection_fail_before_source(monkeypatch, normalized_request):
    context, _ = normalized_request
    monkeypatch.setattr(direct_fit, "direct_request", lambda *a, **k: None)
    with pytest.raises(TTCompileError, match="could not represent"):
        request.train_context(context)
    for method in ("preflight", "compile_profile", "smoke"):
        with pytest.raises(TTCompileError, match="could not represent"):
            request.inspect_context(context, method)


@pytest.mark.parametrize(("kind", "error_type"), [
    ("analytical_estimate", TTCompileError),
    ("command_storage", TTCompileError),
    ("capacity", TTOutOfMemoryError),
])
def test_exhausted_candidate_is_a_public_error_with_its_proof(
        monkeypatch, normalized_request, kind, error_type):
    context, _ = normalized_request
    evidence = {"bytes": 10, "required": 11}
    monkeypatch.setattr(direct_fit, "direct_request", lambda *a, **k: (None,) * 8)

    def decline(*args, **kwargs):
        raise request.CandidateDeclined("full_step_resident", "placement", kind, "over budget", evidence=evidence)

    @contextmanager
    def prepare(*args, **kwargs):
        yield decline()

    monkeypatch.setattr(direct_fit, "run_direct_fit", decline)
    monkeypatch.setattr(direct_fit, "prepare_direct_fit", prepare)
    for inspect in (False, True):
        with pytest.raises(error_type, match="placement: over budget") as error:
            if inspect:
                request.inspect_context(context, "preflight")
            else:
                request.train_context(context)
        assert error.value.candidate_declines[0]["evidence"] == evidence
        assert error.value.candidate_declines[0]["kind"] == kind


def test_missing_runtime_fails_before_data_preparation(monkeypatch):
    monkeypatch.setattr(launch, "launch_profile", lambda args: None)

    def unexpected(*args, **kwargs):
        pytest.fail("Data preparation started without a Native runtime")

    monkeypatch.setattr(request, "prepare_context_data", unexpected)
    with pytest.raises(TTDependencyError, match="Run tt-finetune doctor"):
        request.train_context(SimpleNamespace(args=object()))


def test_native_fit_uses_shared_engine_dispatch(monkeypatch):
    observed = {}

    def train(engine, fit_request, *, stop_after):
        observed["request"] = fit_request
        observed["stop_after"] = stop_after

    monkeypatch.setattr(request, "train_request", train)
    NativeEngine().fit(model="test/model", train_dataset=[], args={"max_steps": 2}, stop_after=2)
    assert observed["request"].model == "test/model"
    assert observed["stop_after"] == 2


def test_fresh_direct_binding_requires_no_experimental_environment(monkeypatch, tmp_path):
    from hashlib import sha256

    monkeypatch.delenv("TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE", raising=False)
    runtime = tmp_path / "unified_native.so"
    runtime.write_bytes(b"test runtime")
    manifest = dict(
        schema="tt-finetune-public-native-binding-v1",
        status=DIRECT_BINDING_STATUS,
        trace_replay_allowed=False,
        runtime=dict(path=str(runtime), sha256=sha256(runtime.read_bytes()).hexdigest()),
        source_free_preparation=True,
        source_optimizer_updates=0,
        execution_scope="full_step_resident",
    )
    binding = NativePublicBinding(tmp_path / "binding.json", manifest)
    binding.verify_runtime()
    monkeypatch.setattr(launch, "guarded_worker_environment", lambda *a, **kw: {})
    environment = launch.worker_environment(binding, {}, {}, job=tmp_path)
    assert "TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE" not in environment
    assert environment["LD_PRELOAD"] == str(runtime)
    runtime.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        binding.verify_runtime()


@pytest.mark.parametrize(
    "provenance",
    [
        {"source_free_preparation": False},
        {"source_optimizer_updates": False},
        {"source_optimizer_updates": 1},
        {"compilation_capture": {}},
        {"execution_scope": "layerwise"},
        {"request": {"experimental_sdk_descriptor_repair": {}}},
    ],
)
def test_direct_status_rejects_binding_without_fresh_provenance(provenance, tmp_path):
    manifest = dict(
        schema="tt-finetune-public-native-binding-v1",
        status=DIRECT_BINDING_STATUS,
        source_free_preparation=True,
        source_optimizer_updates=0,
        execution_scope="bounded_resident_regions",
    )
    manifest.update(provenance)
    with pytest.raises(ValueError, match="requires fresh compiler provenance"):
        NativePublicBinding(tmp_path / "binding.json", manifest).verify_runtime()


def unexpected(*args, **kwargs):
    pytest.fail("The implicit public path entered legacy preparation")


@pytest.mark.parametrize("method", ["train", "compile", "preflight", "smoke"])
def test_implicit_public_dispatch_reports_missing_native_runtime(monkeypatch, method):
    trainer = SFTTrainer(
        model=FastTTModel.from_pretrained("unused/checkpoint", max_seq_length=128),
        train_dataset=[{"text": "A local test document"}],
    )
    monkeypatch.setattr(launch, "launch_profile", lambda args: None)
    monkeypatch.setattr(trainer, "_prepare_engine_data", unexpected)
    monkeypatch.setattr(NativeEngine, "prepare_training", unexpected)
    with pytest.raises(TTDependencyError, match="Run tt-finetune doctor"):
        getattr(trainer, method)()
    assert trainer._backend is None


def test_public_call_passes_its_entry_clock_to_fit(monkeypatch):
    trainer = SFTTrainer(
        model=FastTTModel.from_pretrained("unused/checkpoint", max_seq_length=128),
        train_dataset=[{"text": "A local test document"}],
    )
    calls = []

    def fit(self, context, **kwargs):
        calls.append((context, kwargs))
        return {"execution": {"actual_executor": "native_device_owned", "fallback": None}}

    monkeypatch.setattr(NativeEngine, "_fit_context", fit)
    monkeypatch.setattr(trainer, "_prepare_engine_data", unexpected)
    monkeypatch.setattr("time.monotonic_ns", lambda: 10)
    trainer.train(stop_after=2)
    assert calls == [(trainer, dict(
        resume_from_checkpoint=False, stop_after=2, fit_started_ns=10,
    ))]
    assert trainer.execution_report()["selected_path"] == "native_device_owned"


def test_explicit_backend_keeps_existing_train_contract(monkeypatch):
    trainer = SFTTrainer(
        model=FastTTModel.from_pretrained("unused/checkpoint", max_seq_length=128),
        train_dataset=[{"text": "A local test document"}],
    )
    calls = []

    def train(**kwargs):
        calls.append(kwargs)
        return {"execution": {"actual_executor": "explicit", "fallback": None}}

    trainer.backend = SimpleNamespace(train=train)
    monkeypatch.setattr(trainer, "_prepare_engine_data", lambda: None)
    monkeypatch.setattr(NativeEngine, "_fit_context", unexpected)
    monkeypatch.setattr(native_resume, "prepare_resume_request", lambda context, value: value)
    trainer.train(resume_from_checkpoint="/checkpoint", stop_after=2)
    assert calls == [dict(resume="/checkpoint", stop_after=2)]
    assert trainer.execution_report()["selected_path"] == "explicit"


@pytest.mark.parametrize("width", [225, 512])
def test_single_bucket_requires_the_actual_full_training_geometry(width):
    physical = (width + 31) // 32 * 32
    padded = physical != width
    requirements = ("physical_geometry_variants_v1",) if padded else ()
    cadence = dict(scope="finite_prefix", shapes=[[1, physical]]) if padded else None
    data = SimpleNamespace(_native_physical_geometries=((1, physical),))
    context = SimpleNamespace(data_config=data, eval_dataset=None,
        args=SimpleNamespace(eval_strategy="none", audit_training_state=False, experimental_fx_fusion=False),
        model=SimpleNamespace(adapter_path=None, attn_implementation=None))
    plan = SimpleNamespace(batch_size=1, max_seq_length=width, config=SimpleNamespace(pad_to_multiple_of=1))

    def choose():
        return layerwise._single_training_bucket(context, plan, requirements, cadence)

    assert choose() == (physical,)
    context.eval_dataset = [object()]
    assert not choose()
    context.eval_dataset = None
    assert not layerwise._single_training_bucket(context, plan, ("custom_positions",), cadence)
    if padded:
        assert not layerwise._single_training_bucket(context, plan, requirements, None)
        assert not layerwise._single_training_bucket(context, plan, requirements,
            dict(scope="finite_prefix", shapes=[[1, physical], [1, 128]]))
    for shapes in ((), ((1, 128), (1, physical)), ((2, physical),), ((1, physical - 32),)):
        data._native_physical_geometries = shapes
        assert not choose()
