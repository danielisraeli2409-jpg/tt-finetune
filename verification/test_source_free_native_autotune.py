import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from native_engine import direct_fit, launch, request
from native_engine.training import DIRECT_BINDING_STATUS, invocation_steps
from tt_finetune import DataConfig, TrainingArguments
from tt_finetune.errors import TTUnsupportedGeometryError
from tt_finetune.runtime import native_autotune
from tt_finetune.runtime.native_input_tape import NativeInputTape, digest, write_input_tape
from tt_finetune.runtime import native_resume
from tt_finetune.text_data import prepare_data


class Tokenizer:
    name_or_path = "native-autotune-fixture"
    pad_token_id = 0
    eos_token_id = 1

    def get_vocab(self):
        return {"<pad>": 0, "<eos>": 1}


@pytest.fixture
def prepared_request(tmp_path, monkeypatch):
    args = TrainingArguments(output_dir=str(tmp_path / "user-output"),
        compile_cache_dir=str(tmp_path / "cache"), max_steps=17, max_seq_length=128,
        lr_scheduler_type="cosine", auto_tune=True, auto_tune_warmup_steps=1,
        auto_tune_measurement_steps=2, auto_smoke=True, smoke_steps=2, save_optimizer_state=False)
    config = DataConfig(format="pretokenized", append_eos_token=False, tokenization_workers=0)
    plan = prepare_data([dict(input_ids=[token] * 128, labels=[token] * 128) for token in range(2, 8)],
        Tokenizer(), config, batch_size=1, max_seq_length=128)
    ports = [dict(role=role, data_type_enum=14, itemsize=8, shape=[1, 128], stride=[128, 1], bytes=1024)
             for role in ("input_ids", "attention_mask", "labels")]
    program = dict(geometry=dict(R=8, B=1, S=128), ports=ports)
    semantics = dict(attention_mask="right_padding_causal")
    binding = SimpleNamespace(path=tmp_path / "binding.json", manifest={
        "source_free_preparation": True, "execution_scope": "full_step_resident", "status": DIRECT_BINDING_STATUS,
        "runtime": {"sha256": "runtime"}, "source_files": {}, "runtime_build": {},
        "request": {"training": args.to_dict(), "data": {}},
    })
    binding.path.write_text(json.dumps(binding.manifest))
    profile = dict(profile_path="fixture", profile_sha256="profile", lock_state=str(tmp_path))
    lease = ({"index": 0}, (), ("reset", "card"))

    def unexpected(*args, **kwargs):
        pytest.fail("Source-free tuning must reuse the prepared lease and binding")

    monkeypatch.setattr(launch, "launch_profile", lambda _: profile)
    monkeypatch.setattr(launch, "card_lease", unexpected)
    monkeypatch.setattr(native_autotune, "qualified_portfolio", unexpected)
    return SimpleNamespace(args=args), binding, plan, config, program, semantics, lease


@pytest.mark.parametrize(("stop_after", "prefix"), [(2, 2), (5, 3)])
def test_disposable_autotune_matches_actual_data_on_the_prepared_lease(prepared_request, stop_after, prefix):
    backend, binding, plan, config, program, semantics, lease = prepared_request
    invocations = []

    def launch_once(*, backend, binding, prepared_data, tokenizer, resume, stop_after, inherited_lease):
        assert inherited_lease is lease
        initial, _, steps = invocation_steps(backend, binding, stop_after, prepared_data)
        assert initial == 0 and backend.args.max_steps == 17
        output = Path(backend.args.output_dir)
        if invocations:
            assert output.name == "user-output"
            assert isinstance(prepared_data, native_autotune.MatchedNativePrefix)
            assert not backend.args.save_optimizer_state
        else:
            assert output.name == "output"
            assert prepared_data is plan
            assert backend.args.save_optimizer_state and backend.args.profile_product_boundaries
        assert not backend.args.auto_smoke
        invocations.append(steps)
        tape = write_input_tape(prepared_data, program, semantics, steps=steps, directory=output / "inputs")
        cursor = NativeInputTape(tape).metadata["speculative_terminal_state"]
        request = dict(binding=dict(path=str(binding.path), sha256=digest(binding.path)), resume=resume,
                       inputs=tape, args=backend.args.to_dict(), stop_after=stop_after)
        (output / "request.json").write_text(json.dumps(request))
        physical = output / "physical.bin"
        physical.write_bytes(bytes(2048))
        checkpoint = output / "checkpoint.pth"
        torch.save(dict(step=steps, optimizer_state_dict=dict(optimizer_step=steps, learning_rate_index=steps,
            optimizer_state=torch.zeros((32, 32), dtype=torch.bfloat16)),
            metrics=dict(trainer_state=dict(prepared_data=cursor))), checkpoint)
        metrics = dict(status="completed", invocation_steps=steps, optimizer_step=steps,
            train_losses=[1.0] * steps, step_seconds=[0.1] * steps,
            step_timing_scope="DEVICE_FULL_STEP_BOUNDARY_ENVELOPES;DIAGNOSTIC_MARKERS_INCLUDED",
            device_closed=True, physical_state=dict(path=str(physical), sha256=digest(physical),
                receipt=dict(bytes=2048, shape=[32, 32], data_type_enum=2, layout="TILE32_FACE16_BF16_WORDS",
                    steps=steps, all_physical_words_finite=True, observed_after_real_terminal_CQ_completion=True)),
            prepared_data_state=cursor, checkpoint=str(checkpoint), execution=dict(fallback=None,
                actual_executor="native_device_owned", all_evolving_updates_complete=True))
        path = output / "training_metrics.json"
        path.write_text(json.dumps(metrics))
        return SimpleNamespace(metrics_path=path, run_log=output / "runtime.log", artifacts={})

    result = native_autotune.train_with_native_autotune(backend, binding=binding, prepared_data=plan,
        tokenizer=Tokenizer(), data_config=config, resume=False, stop_after=stop_after,
        inherited_lease=lease, launch=launch_once)
    assert invocations == [prefix, stop_after]
    assert backend.args.auto_tune and backend.args.auto_smoke
    report = json.loads(Path(result.artifacts["native_autotune"]).read_text())
    assert report["search_scope"] == "BASELINE_ONLY_MEASURED_NOT_COMPARATIVE_TUNING"
    window = report["request_contract"]["measurement_window"]
    assert (window["updates"], window["remaining_training_horizon"], window["remaining_invocation_updates"]) == (
        prefix, 17, stop_after)
    assert report["measurements"][0]["completed_optimizer_step"] == prefix
    assert not report["training_state_reused"]


@pytest.mark.parametrize("incompatible", ["bounded", "persistent", "evaluation", "resume"])
def test_unsupported_tuning_declines_before_a_device_invocation(prepared_request, incompatible):
    from dataclasses import replace

    backend, binding, plan, config, _, _, lease = prepared_request
    if incompatible == "bounded":
        binding.manifest["execution_scope"] = "bounded_regions"
    elif incompatible == "persistent":
        backend.args = replace(backend.args, runtime_mode="persistent")
    elif incompatible == "evaluation":
        binding.manifest["request"]["data"]["native_evaluation_descriptor"] = {}
    with pytest.raises(TTUnsupportedGeometryError, match="fresh isolated Full Resident"):
        native_autotune.run_native_autotune(backend, binding=binding, prepared_data=plan, tokenizer=Tokenizer(),
            data_config=config, resume=incompatible == "resume", inherited_lease=lease,
            launch=lambda **kwargs: pytest.fail("Unsupported tuning reached hardware"))


def test_native_tuning_keeps_the_regular_layerwise_decision(monkeypatch, prepared_request):
    backend, _, plan, config, _, _, _ = prepared_request
    context = SimpleNamespace(args=backend.args, data_config=config)
    monkeypatch.setattr(request, "require_runtime", lambda args: None)
    monkeypatch.setattr(native_resume, "prepare_resume_request", lambda trainer, resume: False)
    monkeypatch.setattr(request, "prepare_context_data", lambda trainer, **kwargs: plan)
    monkeypatch.setattr(request, "selected_layerwise",
        lambda *args, **kwargs: SimpleNamespace(train=lambda **kw: pytest.fail("Tuning did not reject Layerwise")))
    monkeypatch.setattr(direct_fit, "direct_request",
        lambda *args, **kwargs: pytest.fail("Tuning forced another execution strategy"))
    with pytest.raises(TTUnsupportedGeometryError, match="selected Layerwise strategy"):
        request.train_context(context)


def test_public_compile_tunes_the_current_direct_binding_with_its_lease(monkeypatch, prepared_request):
    backend, binding, plan, config, _, _, lease = prepared_request
    backend.binding = binding
    backend.tokenizer = Tokenizer()
    context = SimpleNamespace(args=backend.args, data_config=config)
    selection = object()

    @contextmanager
    def prepare(context_arg, plan_arg, selection_arg, **kwargs):
        assert (context_arg, plan_arg, selection_arg) == (context, plan, selection)
        yield backend, lease, None, {}

    def measure(backend_arg, **kwargs):
        assert backend_arg is backend
        assert kwargs["binding"] is binding
        assert kwargs["prepared_data"] is plan
        assert kwargs["inherited_lease"] is lease
        return SimpleNamespace(profile={"search_scope": "BASELINE_ONLY"}, profile_path="report")

    monkeypatch.setattr(request, "_prepared_routes", lambda *args, **kw: iter([(None, selection)]))
    monkeypatch.setattr(request, "require_runtime", lambda args: None)
    monkeypatch.setattr(native_resume, "prepare_resume_request", lambda trainer, resume: False)
    monkeypatch.setattr(request, "prepare_context_data", lambda trainer: plan)
    monkeypatch.setattr(direct_fit, "prepare_direct_fit", prepare)
    monkeypatch.setattr(native_autotune, "run_native_autotune", measure)
    report = request.inspect_context(context, "compile_profile")
    assert report["search_scope"] == "BASELINE_ONLY"
    assert report["profile_path"] == "report"
    assert report["source_optimizer_updates"] == 0
