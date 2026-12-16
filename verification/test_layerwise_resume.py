from dataclasses import replace
from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch

from native_engine.layerwise import OriginalLayerwiseExecution
from native_engine.layerwise_worker import prepared_checkpoints, prepared_dataset_factory
from tt_finetune import DataConfig, LoRAConfig, TrainingArguments
from tt_finetune.runtime.dense_packed_state import DensePackedAdapters
from tt_finetune.runtime.native_input_tape import digest
from tt_finetune.runtime.packed_state import PackedStateRegion
from tt_finetune.text_data import prepare_data


class Tokenizer:
    name_or_path = "fixture"
    pad_token_id = 0
    eos_token_id = 1

    def get_vocab(self):
        return {"<pad>": 0, "<eos>": 1}


@pytest.mark.parametrize("batch, heads, expected_grid", [(3, 32, (11, 9)), (1, 1, (1, 1))])
def test_mixed_layerwise_scheduler_preserves_typed_attention_contract(batch, heads, expected_grid):
    from tt_finetune.kernels import tt_lang_two_axis_head_parallel_typed as parallel
    from tt_finetune.kernels import tt_lang_two_axis_typed_attention as typed
    from tt_finetune.kernels.tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan

    geometry = TwoAxisEagerPlan(batch, heads, 928, 96, mask_fill=torch.finfo(torch.bfloat16).min)
    for scalar in ("BF16", "FP32"):
        for phase in ("forward", "row_correction", "dq", "dkdv"):
            direction = "Forward" if phase == "forward" else "Backward"
            owner = f"Typed{scalar}{direction}"
            args = {} if phase == "forward" else {"phase": phase}
            original = getattr(typed, owner)(geometry, alpha=80**-.5, **args)
            scheduled = getattr(parallel, "WholeHead" + owner)(geometry, alpha=80**-.5, **args)
            reference, candidate = original.program(), scheduled.program()
            assert native_attention_core_grid(candidate) == expected_grid
            assert reference["cb_configs"] == candidate["cb_configs"]
            assert reference["num_tensors"] == candidate["num_tensors"]
            if phase != "forward":
                assert original.arg_roles == scheduled.arg_roles
            for old, new in zip(reference["kernels"], candidate["kernels"], strict=True):
                assert {k: v for k, v in old.items() if k != "cpp_source"} == {
                    k: v for k, v in new.items() if k != "cpp_source"}
                if heads == 1:
                    assert new["cpp_source"] == old["cpp_source"]
                else:
                    assert "attention_head_worker" in new["cpp_source"]


def test_layerwise_parameter_reads_preserve_odd_rank_and_signed_zero():
    pages = torch.arange(9 * 32 * 32, dtype=torch.int16).reshape(-1, 32)
    pages[3 * 32, 0] = -32768
    pages = pages.view(torch.bfloat16)
    region = PackedStateRegion(0, "q_a", "lora", (23, 47), (32, 64), 3, 2)
    packed = DensePackedAdapters(None, pages, (region,), None)
    state = torch.cat((pages, torch.zeros_like(pages), torch.ones_like(pages)))
    expected = packed.logical_state(state[:len(pages)])["lora"]
    actual = packed.logical_optimizer_parameters(state)["lora"]
    assert actual.shape == (23, 47)
    expected_words = expected.contiguous().view(torch.int16)
    actual_words = actual.contiguous().view(torch.int16)
    assert actual_words[0, 0] == -32768
    assert torch.equal(actual_words, expected_words)
    with pytest.raises(ValueError, match="parameter and moment planes"):
        packed.logical_optimizer_parameters(state[:2 * len(pages)])


@pytest.mark.parametrize("cut", [1, 2])
def test_layerwise_resume_binds_exact_frames_and_absolute_clocks(tmp_path, cut):
    data = [dict(input_ids=[n, n + 1], labels=[-100, n + 1]) for n in (10, 20, 30)]
    plan = prepare_data(data, Tokenizer(), DataConfig(format="pretokenized", padding="fixed",
        append_eos_token=False, sequence_bucketing=False, tokenization_workers=0),
        batch_size=1, max_seq_length=32, gradient_accumulation_steps=2)
    args = TrainingArguments(output_dir=str(tmp_path), max_steps=3, gradient_accumulation_steps=2)
    execution = SimpleNamespace(args=args, model=SimpleNamespace(name_or_path="fixture/model",
        revision="pinned", adapter_config=LoRAConfig(r=8)), _layerwise_prepared_data=plan,
        _layerwise_resume_identity=None, _layerwise_prepared_evaluation=None,
        _layerwise_loss={"policy": "fixture", "batch": 1, "sequence": 32}, _layerwise_options={}, _layerwise_physical_sequences=(),
        _layerwise_tail_geometries=())

    def stage(name, stop):
        directory = tmp_path / name
        directory.mkdir()
        selection = OriginalLayerwiseExecution._stage_prepared_inputs(
            execution, directory, ["--stop-after", str(stop)])
        _, windows, _ = prepared_dataset_factory(selection, None)
        return selection, prepared_checkpoints(selection, windows)

    full, reference = stage("full", 3)
    _, prefix = stage("prefix", cut)
    assert prefix[cut] == reference[cut]
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"sealed checkpoint fixture")
    execution._layerwise_resume_identity = dict(
        checkpoint=dict(path=str(checkpoint), sha256=digest(checkpoint)),
        prepared_data=prefix[cut], initial_optimizer_step=cut,
        initial_micro_step=prefix[cut]["completed_microbatches"])
    suffix, resumed = stage("resume", 3)
    assert resumed == {step: reference[step] for step in range(cut + 1, 4)}
    frames = torch.load(full["staged_batches"]["path"], weights_only=True)
    actual = torch.load(suffix["staged_batches"]["path"], weights_only=True)
    expected = frames[prefix[cut]["completed_microbatches"]:]
    assert len(actual) == len(expected)
    assert all(torch.equal(frame[key], control[key]) for frame, control in
               zip(actual, expected, strict=True) for key in control)

    receipt = Path(suffix["checkpoint_cursors"]["path"])
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="input changed"):
        prepared_dataset_factory(suffix, None)
    execution.args = replace(args, learning_rate=args.learning_rate * 2)
    with pytest.raises(ValueError, match="schedule contract"):
        stage("changed-rate", 3)


@pytest.mark.parametrize("batch", [1, 2])
def test_layerwise_bucket_plan_survives_literal_prefix_and_rejects_unplanned_shape(tmp_path, batch):
    data = [dict(input_ids=[10] * count, labels=[10] * count) for count in (128,) * batch + (256,)]
    plan = prepare_data(data, Tokenizer(), DataConfig(format="pretokenized",
        append_eos_token=False, sequence_bucketing=True, sequence_buckets=(128, 256),
        tokenization_workers=0), batch_size=batch, max_seq_length=256)
    args = TrainingArguments(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=batch)
    tails = ((1, 256),) if batch > 1 else ()
    execution = SimpleNamespace(args=args, model=SimpleNamespace(name_or_path="fixture/model",
        revision="pinned", adapter_config=LoRAConfig(r=8)), _layerwise_prepared_data=plan,
        _layerwise_resume_identity=None, _layerwise_prepared_evaluation=None,
        _layerwise_loss={"policy": "fixture", "batch": batch, "sequence": 256},
        _layerwise_options={}, _layerwise_physical_sequences=(128, 256), _layerwise_tail_geometries=tails)
    selection = OriginalLayerwiseExecution._stage_prepared_inputs(
        execution, tmp_path, ["--stop-after", str(batch)])
    selection.update(physical_sequences=[128, 256], memory={"physical_sequences": [128, 256]},
                     loss=execution._layerwise_loss, tail_geometries=tails)
    base = SimpleNamespace(pipeline_report=lambda **_: {"bucketing": {"boundaries": [256]}})
    bind, _, _ = prepared_dataset_factory(selection, lambda **_: base)
    dataset = bind()
    assert dataset.pipeline_report()["bucketing"]["planned_physical_sequence_buckets"] == [128, 256]
    frames = list(dataset.get_dataloader())
    assert frames[0]["input_ids"].shape == (batch, 128)
    if batch > 1:
        assert frames[1]["input_ids"].shape == (1, 256)
        with pytest.raises(ValueError, match="geometry roster"):
            prepared_dataset_factory(dict(selection, tail_geometries=[]), lambda **_: base)
    invalid = deepcopy(selection)
    invalid["physical_sequences"] = invalid["memory"]["physical_sequences"] = [160, 256]
    with pytest.raises(ValueError, match="geometry roster"):
        prepared_dataset_factory(invalid, lambda **_: base)


@pytest.mark.parametrize("outcome", ["loader_decline", "decline", "admit", "concurrent_output"])
def test_layerwise_worker_defers_real_output_until_loaded_owner(tmp_path, monkeypatch, outcome):
    from blacksmith.experiments.torch.qwen.configs import TrainingConfig
    from blacksmith.models.torch.huggingface import hf_models
    from tt_finetune import worker
    from tt_finetune.errors import NativeNumericalOwnerDeclined
    from tt_finetune.integration.streamed_public import STREAMED_IMPLEMENTATION
    from tt_finetune.runtime.streamed_memory_admission import require_streamed_memory_owner

    public = tmp_path / "public"
    job = tmp_path / "job"
    job.mkdir()
    startup = job / "startup"
    config = TrainingConfig(project_dir=str(public), use_wandb=False, use_tt=False)
    scratch = startup / "host_frozen_base" / "fixture.bin"

    def load(config, device, *, compile_model):
        assert compile_model and device.type == "cpu"
        assert Path(config.project_dir) == startup
        assert not public.exists()
        scratch.parent.mkdir()
        scratch.write_bytes(b"immutable model storage")
        if outcome == "loader_decline":
            require_streamed_memory_owner(None)
        model = torch.nn.Linear(1, 1)
        if outcome != "decline":
            plan = SimpleNamespace(
                selection=lambda role: SimpleNamespace(implementation=STREAMED_IMPLEMENTATION),
                architecture=SimpleNamespace(norm_kind="rms_norm"))
            model._tt_architecture_report = SimpleNamespace(
                executor_backend="resident_exact", executor_fallback_reason=None, plan=plan,
                to_dict=lambda: {})
            model._tt_public_resident_admission = SimpleNamespace(admitted=True)
        if outcome == "concurrent_output":
            public.mkdir()
            (public / "external.txt").write_text("another writer owns this directory")
        return model

    class ReachedTrainingSetup(Exception):
        pass

    def after_admission(*args):
        assert Path(config.project_dir) == public
        assert (public / "checkpoints").is_dir()
        assert (public / "training_metrics.json").is_file()
        raise ReachedTrainingSetup()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("XLA_REGISTER_INSTALLED_PLUGINS", "0")
    monkeypatch.setattr(hf_models, "get_model", load)
    monkeypatch.setattr(worker, "_logical_memory_accounting", after_admission)
    expected = {"loader_decline": NativeNumericalOwnerDeclined, "decline": NativeNumericalOwnerDeclined,
                "admit": ReachedTrainingSetup,
                "concurrent_output": FileExistsError}[outcome]
    with pytest.raises(expected):
        worker.run(config, require_streamed_memory_contract=True, startup_output=startup)
    assert Path(config.project_dir) == public
    assert scratch.read_bytes() == b"immutable model storage"
    startup_metrics = json.loads((startup / "training_metrics.json").read_text())
    if outcome in ("loader_decline", "decline"):
        assert not public.exists()
        assert startup_metrics["status"] == "failed"
        stage = "model_loading" if outcome == "loader_decline" else "optimizer_setup"
        assert startup_metrics["startup_profile"]["events"][-1]["stage"] == stage
    elif outcome == "admit":
        assert json.loads((public / "training_metrics.json").read_text())["status"] == "failed"
        assert startup_metrics["status"] == "running"
    else:
        assert sorted(path.name for path in public.iterdir()) == ["external.txt"]
        assert startup_metrics["status"] == "failed"


@pytest.mark.parametrize("boundary", ["fresh", "existing", "occupied", "resume", "profiled", "tampered", "unsafe"])
def test_layerwise_only_verified_fresh_decline_can_leave_public_boundary(tmp_path, monkeypatch, boundary):
    from native_engine import bindings, launch
    from native_engine.request import CandidateDeclined
    from native_engine.structural import pin
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    public = tmp_path / "public"
    config = tmp_path / "config.yaml"
    config.write_text("model_name: test-owner\n")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    if boundary == "existing":
        public.mkdir()
    prior = "prepared-data-fingerprint"
    # Exercise the production ownership and decline methods together. Only
    # the external launch and input staging boundaries are substituted.
    execution = object.__new__(OriginalLayerwiseExecution)
    execution.__dict__.update(
        args=SimpleNamespace(profile_device_memory=boundary == "profiled"),
        _engine=SimpleNamespace(public_output_dir=public, execution_output_dir=public,
                                local_execution=True, generated_dir=tmp_path),
        _layerwise_profile={}, _layerwise_support=SimpleNamespace(
            memory_breakdown={"allocatable_dram_bytes": 8 * 1024**3, "dense_layerwise": {}}),
        _layerwise_prepared_data=SimpleNamespace(fingerprint=prior), _layerwise_resume_identity=None,
        _layerwise_loss={"batch": 1, "sequence": 128}, _layerwise_options={},
        _layerwise_preserve_model_const_eval=False, _layerwise_physical_sequences=(),
        _layerwise_tail_geometries=(), _layerwise_clip_l1_source=None,
        model=SimpleNamespace(name_or_path=str(checkpoint), adapter_config=LoRAConfig(r=8)),
        _stage_prepared_inputs=lambda *_: dict(data_plan=prior, initial_step=0, resume=None))

    @contextmanager
    def lease(profile):
        yield {}, (), ()

    requested_threads = {"OMP_NUM_THREADS": "1"} if boundary == "profiled" else {}
    def supervise(command, *, environment, descriptors, job, lane, profile):
        team = {k: environment[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS") if k in environment}
        assert team == (requested_threads or {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
        selected = job / "selection.json"
        decision = json.loads(selected.read_text())
        should_defer = boundary not in ("existing", "resume", "profiled")
        assert decision.get("pre_admission_public_output") == (str(public) if should_defer else None)
        metrics_dir = job / "startup" if should_defer else public
        metrics_dir.mkdir(exist_ok=True)
        metrics = metrics_dir / "training_metrics.json"
        metrics.write_text('{"status": "failed"}')
        (job / "runtime.log").write_text("controlled worker failure")
        (job / "supervision.json").write_text(json.dumps(dict(returncode=1,
            safety_event="device close unverified" if boundary == "unsafe" else None)))
        (job / "LAYERWISE_NUMERICAL_DECLINE.json").write_text(json.dumps(dict(
            selection=pin(selected), initial_step=0, reason="owner declined", data_plan=prior,
            worker_metrics=pin(metrics))))
        if boundary == "occupied":
            public.mkdir()
        if boundary == "tampered":
            metrics.write_text("{}")
        return 1

    monkeypatch.setattr(bindings, "source_fingerprint", lambda: "fixture")
    monkeypatch.setattr(launch, "card_lease", lease)
    monkeypatch.setattr(launch, "guarded_worker_environment", lambda *args, **kwargs: requested_threads.copy())
    monkeypatch.setattr(launch, "supervise", supervise)
    # The source checkout can run this boundary test without a bundled SDK.
    # Installed wheels must resolve and validate their real relocation pins.
    from tt_finetune.runtime.native_portable_elf import bindings as elf_bindings
    if elf_bindings() is None:
        monkeypatch.setattr(NativeRuntimeSource, "packaged", lambda: SimpleNamespace(
            runtime_root=tmp_path, manifest=lambda: {"qualified_pjrt_sha256": "fixture"}))
    arguments = ["python", "-m", "tt_finetune.worker", "--config", str(config)]
    if boundary == "resume":
        arguments.append("--resume-from-checkpoint")
    if boundary == "fresh":
        with pytest.raises(CandidateDeclined, match="owner declined"):
            OriginalLayerwiseExecution._run_local(execution, device=True, arguments=arguments)
        assert not public.exists()
    elif boundary in ("tampered", "unsafe"):
        with pytest.raises(ValueError, match="does not match the active prepared request"):
            OriginalLayerwiseExecution._run_local(execution, device=True, arguments=arguments)
    else:
        with pytest.raises(subprocess.CalledProcessError):
            OriginalLayerwiseExecution._run_local(execution, device=True, arguments=arguments)
