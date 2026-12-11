from types import SimpleNamespace

import pytest

from tt_finetune import DataConfig, TrainingArguments
from tt_finetune.runtime import native_launch
from tt_finetune.runtime.native_batch_context import prepare_input_requirements
from tt_finetune.text_data import prepare_data


def test_direct_frontier_uses_bound_owners_after_scratch_restoration():
    from native_engine.direct_preparation import _external_inputs

    descriptor = {"shape": [32, 32]}

    def region(port, owner, output):
        return {
            "inputs": {port: owner},
            "outputs": {"output_port": output},
            "interface": {"port_bindings": {"inputs": [
                {"name": port, "logical_dtype": "torch.float32", "descriptor": descriptor},
            ]}},
        }

    compiled = {
        "first": region("evaluation_output_port", "original_scratch", "forward.owner"),
        "second": region("forward_result_port", "forward.owner", "loss.owner"),
    }
    assert _external_inputs(compiled) == {
        "original_scratch": {"shape": [32, 32], "dtype": "torch.float32", "descriptor": descriptor},
    }


class Tokenizer:
    name_or_path = "evaluation-interval-fixture"
    pad_token_id = 0
    eos_token_id = 1

    def get_vocab(self):
        return {"<pad>": 0, "<eos>": 1}


@pytest.mark.parametrize("corruption", [None, "labels", "attention_mask", "position_ids", "segment_ids"])
def test_public_static_causal_evaluation_validates_actual_heldout_ports(tmp_path, corruption):
    from contextlib import nullcontext
    from dataclasses import replace
    from pathlib import Path
    from struct import unpack_from

    from native_engine.direct_evaluation import CAUSAL_HELDOUT_INPUTS
    from tt_finetune.runtime.native_evaluation import verify_evaluation_tape, write_prepared_evaluation_tape
    from tt_finetune.text_data.core import EngineIntegrationError

    logical_tokens = 95
    labels = [-100] * 10 + [2] * (logical_tokens - 10)
    prepared = prepare_data(
        [dict(input_ids=[2] * logical_tokens, labels=labels)],
        Tokenizer(), DataConfig(format="pretokenized", padding="fixed", append_eos_token=False),
        batch_size=1, max_seq_length=128,
    )
    with prepared.batches(epoch=0) as cursor:
        batch = next(cursor)
    if corruption is not None:
        replacement = [list(getattr(batch, corruption)[0])]
        index = {"labels": 100, "attention_mask": 4, "position_ids": 4, "segment_ids": 4}[corruption]
        replacement[0][index] = {"labels": 2, "attention_mask": 0, "position_ids": 8, "segment_ids": 2}[corruption]
        batch = replace(batch, **{corruption: replacement})
    plan = SimpleNamespace(
        tokenizer=prepared.tokenizer, max_seq_length=128, fingerprint=prepared.fingerprint,
        dataset=prepared.dataset, batches=lambda *, epoch: nullcontext(iter([batch])),
    )
    ports = [
        dict(role=name, shape=[1, 128], stride=[128, 1], bytes=1024, itemsize=8, data_type_enum=14)
        for name in ("input_ids", "attention_mask", "labels")
    ]
    program = dict(terminal_evaluation=dict(
        input_semantics=CAUSAL_HELDOUT_INPUTS,
        frames=[dict(frame=0, geometry=dict(B=1, S=128), ports=ports)],
    ))
    kwargs = dict(directory=tmp_path / "heldout", max_batches=1)
    if corruption is not None:
        with pytest.raises(EngineIntegrationError):
            write_prepared_evaluation_tape(plan, program, dict(attention_mask="all_tokens"), **kwargs)
        return
    identity = write_prepared_evaluation_tape(plan, program, dict(attention_mask="all_tokens"), **kwargs)
    frame, = verify_evaluation_tape(identity, program)["frames"]
    assert frame["supervised_tokens"] == logical_tokens - 10
    raw = Path(frame["input_tape"]["path"]).read_bytes()
    assert unpack_from("<128q", raw, 1024) == (1,) * logical_tokens + (0,) * (128 - logical_tokens)
    assert unpack_from("<128q", raw, 2048) == tuple(labels) + (-100,) * (128 - logical_tokens)


@pytest.mark.parametrize(("options", "stop_after", "expected"), [
    ({"eval_strategy": "steps", "eval_steps": 6}, None, False),
    ({"eval_strategy": "steps", "eval_steps": 4}, None, True),
    ({"eval_strategy": "steps", "eval_steps": 5}, None, True),
    ({"eval_strategy": "steps", "eval_steps": 5}, 1, False),
    ({"eval_strategy": "epoch", "max_steps": 4}, None, False),
    ({"eval_strategy": "epoch"}, None, True),
    ({"eval_strategy": "epoch"}, 1, False),
    ({"eval_strategy": "steps", "eval_steps": 6, "eval_on_end": True}, 1, True),
])
def test_held_out_preparation_uses_the_remaining_optimizer_interval(
        monkeypatch, tmp_path, options, stop_after, expected):
    monkeypatch.setattr(native_launch, "launch_profile", lambda args: {})
    # Profile is tested against None. No hardware initialization is involved.
    monkeypatch.setattr(native_launch, "candidate_allowed", lambda args: True)
    values = dict(max_steps=5, eval_on_start=False, eval_on_end=False) | options
    args = TrainingArguments(output_dir=str(tmp_path), **values)
    config = DataConfig(format="pretokenized", append_eos_token=False,
                        sequence_bucketing=True, sequence_buckets=(128, 256),
                        packing_buffer_size=1, tokenization_workers=0)
    data = [{"input_ids": [i] * size, "labels": [i] * size}
            for i, size in enumerate((256, 128, 128, 128, 128), start=2)]
    tokenizer = Tokenizer()
    plan = prepare_data(data, tokenizer, config, batch_size=1, max_seq_length=256)
    dev = prepare_data(data[1:2], tokenizer, config, batch_size=1, max_seq_length=256)
    calls = []

    def prepare_eval(split):
        calls.append(split)
        return dev

    trainer = SimpleNamespace(args=args, data_config=config, _backend_name="auto",
                              eval_dataset=data[1:2], prepare_data=prepare_eval)
    object.__setattr__(config, "_native_resume_identity", {"initial_optimizer_step": 3})
    prepare_input_requirements(trainer, plan, stop_after=stop_after)

    assert config._native_physical_geometries == ((1, 128), (1, 256))
    assert calls == (["eval"] if expected else [])
    assert (config._native_evaluation_descriptor is not None) == expected


@pytest.mark.parametrize(("epochs", "initial"), [(1, 0), (4, 0), (4, 6)])
def test_direct_fit_selects_the_epoch_horizon_from_real_optimizer_windows(monkeypatch, tmp_path, epochs, initial):
    from transformers import AutoConfig, BloomConfig
    from native_engine import launch
    from native_engine.direct_fit import direct_request
    from tt_finetune import FastTTModel, LoRAConfig
    from tt_finetune.runtime import native_source_capture

    monkeypatch.setattr(native_launch, "launch_profile", lambda args: {})
    monkeypatch.setattr(native_launch, "candidate_allowed", lambda args: True)
    monkeypatch.setattr(launch, "launch_profile", lambda args: {})
    monkeypatch.setattr(launch, "candidate_allowed", lambda args: True)
    monkeypatch.setattr(native_source_capture, "pinned_checkpoint", lambda model, profile: (
        tmp_path, model.revision,
    ))
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: BloomConfig(
        hidden_size=64, n_layer=2, n_head=4, vocab_size=256,
    ))
    args = TrainingArguments(output_dir=str(tmp_path / "train"), max_steps=None, num_train_epochs=epochs,
                             max_seq_length=128, per_device_train_batch_size=1,
                             gradient_accumulation_steps=2, eval_strategy="none")
    config = DataConfig(format="pretokenized", append_eos_token=False, tokenization_workers=0)
    plan = prepare_data(
        [dict(input_ids=[token] * 128, labels=[token] * 128) for token in (2, 3, 4)],
        Tokenizer(), config, batch_size=1, max_seq_length=128, gradient_accumulation_steps=2,
    )
    model = FastTTModel.from_pretrained("fixture/model", max_seq_length=128)
    model = model.add_adapter("default", adapter_config=LoRAConfig(), activate=True)
    context = SimpleNamespace(args=args, data_config=config, _backend_name="auto",
                              eval_dataset=None, model=model)
    if initial:
        object.__setattr__(config, "_native_resume_identity", {
            "initial_optimizer_step": initial,
            "initial_micro_step": 3 * (initial // 2),
            "prepared_data": {"data_plan": plan.fingerprint},
            "native_packed_resume_digest": "a" * 64,
            "physical_optimizer_dtype": "BF16",
            "dropout_state": None,
        })
    prepare_input_requirements(context, plan, stop_after=5)

    selection = direct_request(context, plan, resume=bool(initial))
    assert selection is not None and selection[-1] == 2 * epochs
    assert args.max_steps is None and args.num_train_epochs == epochs
    assert [row["divisor"] for row in config._native_update_cadence["windows"]] == [2, 1]
    if epochs == 1:
        from native_engine.direct_inputs import update_window_counts

        cadence = config._native_update_cadence
        geometry = {"B": 1, "S": 128}
        assert cadence["scope"] == "finite_prefix"
        assert update_window_counts(cadence, 2, geometry, finite_horizon=2) == (2, 1)
        assert update_window_counts(cadence, 2, geometry, finite_horizon=3) == ()


@pytest.mark.parametrize("evaluation_block", [None, "terminal_evaluation", "evaluation_schedule"])
def test_allocation_observation_uses_the_verified_evaluation_plan(monkeypatch, tmp_path, evaluation_block):
    from native_engine import launch
    from tt_finetune.runtime import native_resume

    class ReachedResumeGuard(Exception):
        pass

    def verify_resume(identity):
        raise ReachedResumeGuard

    monkeypatch.setattr(launch, "launch_profile", lambda args: {})
    monkeypatch.setattr(native_resume, "validate_resume", verify_resume)
    program = {} if evaluation_block is None else {evaluation_block: {}}
    binding = SimpleNamespace(verify=lambda: program, manifest={})
    backend = SimpleNamespace(args=TrainingArguments(
        output_dir=str(tmp_path), eval_strategy="steps", eval_steps=24, eval_on_end=False,
        runtime_mode="isolated", save_strategy="none",
    ))
    expected = ReachedResumeGuard if evaluation_block is None else ValueError
    with pytest.raises(expected):
        launch.launch_training(
            backend, binding=binding, prepared_data=None, tokenizer=None, resume=False, stop_after=None,
            inherited_lease=object(), observe_prelaunch_allocations=True,
        )


@pytest.mark.parametrize(("initial", "expected"), [
    (0, [(5, 5, "steps"), (10, 10, "steps"), (12, 12, "end")]),
    (12, [(3, 15, "steps"), (8, 20, "steps"), (12, 24, "end")]),
])
def test_periodic_resident_events_use_the_absolute_optimizer_clock(initial, expected):
    from native_engine.direct_evaluation import bind_periodic_events

    evaluation = dict(entry_body="cycle_0",
                      periodic_policy=dict(strategy="steps", steps=5, on_start=False, on_end=True))
    cycle = [{"block": "cycle_0"}]
    metadata = {
        "initial_state": dict(completed_optimizer_updates=initial, completed_microbatches=initial),
        "speculative_terminal_state": dict(
            completed_optimizer_updates=initial + 12, completed_microbatches=initial + 12),
    }
    events = bind_periodic_events(evaluation, metadata, steps=12, initial=initial, prefix=2, cycle=cycle)

    assert events == [
        dict(event_id=event_id, after_local_updates=update, absolute_optimizer_step=absolute,
             absolute_micro_step=absolute, reason=reason)
        for event_id, (update, absolute, reason) in enumerate(expected)
    ]
    with pytest.raises(ValueError, match="no compiled completed optimizer owner"):
        bind_periodic_events(evaluation, metadata, steps=12, initial=initial, prefix=expected[0][0], cycle=cycle)

    metadata["speculative_terminal_state"]["completed_microbatches"] += 1
    with pytest.raises(ValueError, match="typed input prefix"):
        bind_periodic_events(evaluation, metadata, steps=12, initial=initial, prefix=2, cycle=cycle)


def test_periodic_resident_events_select_each_completed_optimizer_body():
    from native_engine.direct_evaluation import bind_periodic_events

    counts = [2, 2, 1] * 4
    cycle = [{"block": f"cycle_{index}"} for index in range(3)]
    metadata = dict(
        initial_state=dict(completed_optimizer_updates=0, completed_microbatches=0),
        speculative_terminal_state=dict(completed_optimizer_updates=12, completed_microbatches=20),
        framing="VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1",
        frames=[dict(geometries=[[1, 128]] * count) for count in counts],
    )
    evaluation = dict(
        entry_body="cycle_0",
        periodic_policy=dict(strategy="steps", steps=4, on_start=False, on_end=False),
        additional_recordings={"cycle_1": {}, "cycle_2": {}},
    )
    invoke = dict(steps=12, initial=0, prefix=2, cycle=cycle, accumulation=2)

    events = bind_periodic_events(evaluation, metadata, **invoke)
    assert [(row["absolute_optimizer_step"], row["absolute_micro_step"], row["entry_body"]) for row in events] == [
        (4, 7, "cycle_1"), (8, 14, "cycle_2"), (12, 20, "cycle_0"),
    ]

    del evaluation["additional_recordings"]["cycle_1"]
    with pytest.raises(ValueError, match="no compiled completed optimizer owner"):
        bind_periodic_events(evaluation, metadata, **invoke)


def test_resident_start_evaluation_uses_the_initialized_resume_frontier():
    from native_engine.direct_evaluation import bind_periodic_events

    cycle = [{"block": "cycle_0"}]
    evaluation = dict(
        entry_body="cycle_0",
        additional_recordings={"initialization": {}},
        periodic_policy=dict(strategy="steps", steps=5, on_start=True, on_end=True),
    )
    metadata = dict(
        initial_state=dict(completed_optimizer_updates=12, completed_microbatches=20),
        speculative_terminal_state=dict(completed_optimizer_updates=16, completed_microbatches=27),
        framing="VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1",
        frames=[dict(geometries=[[1, 128]] * count) for count in (2, 1, 2, 2)],
    )
    kwargs = dict(steps=4, initial=12, prefix=2, cycle=cycle, accumulation=2, resume_micro=20)

    events = bind_periodic_events(evaluation, metadata, **kwargs)
    assert events == [
        dict(event_id=0, after_local_updates=0, absolute_optimizer_step=12,
             absolute_micro_step=20, reason="start", entry_body="initialization"),
        dict(event_id=1, after_local_updates=3, absolute_optimizer_step=15,
             absolute_micro_step=25, reason="steps", entry_body="cycle_0"),
        dict(event_id=2, after_local_updates=4, absolute_optimizer_step=16,
             absolute_micro_step=27, reason="end", entry_body="cycle_0"),
    ]
    del evaluation["additional_recordings"]["initialization"]
    with pytest.raises(ValueError, match="no compiled completed optimizer owner"):
        bind_periodic_events(evaluation, metadata, **kwargs)


def test_resident_epoch_evaluation_follows_the_real_tape_cursor(tmp_path):
    from native_engine.direct_evaluation import bind_periodic_events
    from tt_finetune.runtime.native_input_tape import NativeInputTape, write_input_tape

    evaluation = dict(entry_body="cycle_0",
                      periodic_policy=dict(strategy="epoch", steps=0, on_start=False, on_end=False))
    cycle = [{"block": "cycle_0"}]
    ports = [
        dict(role=role, data_type_enum=14, itemsize=8,
             shape=[1, 128], stride=[128, 1], bytes=1024)
        for role in ("input_ids", "attention_mask", "labels")
    ]
    program = dict(geometry=dict(R=8, B=1, S=128), ports=ports, terminal_evaluation=evaluation)
    config = DataConfig(format="pretokenized", append_eos_token=False, tokenization_workers=0)
    data = prepare_data(
        [dict(input_ids=[token] * 128, labels=[token] * 128) for token in (2, 3, 4)],
        Tokenizer(), config, batch_size=1, max_seq_length=128,
    )
    identity = write_input_tape(
        data, program, dict(attention_mask="right_padding_causal"), steps=8, directory=tmp_path / "tape",
    )
    metadata = NativeInputTape(identity).metadata
    events = bind_periodic_events(evaluation, metadata, steps=8, initial=0, prefix=1, cycle=cycle)

    assert metadata["optimizer_update_epochs"] == [0, 0, 0, 1, 1, 1, 2, 2]
    assert [(event["absolute_optimizer_step"], event["reason"]) for event in events] == [
        (3, "epoch"), (6, "epoch"),
    ]
    metadata.pop("epoch_boundaries")
    with pytest.raises(ValueError, match="actual prepared cursor epoch-boundary"):
        bind_periodic_events(evaluation, metadata, steps=8, initial=0, prefix=1, cycle=cycle)


@pytest.mark.parametrize("last_window", [(), (2,)])
def test_resident_epoch_evaluation_binds_the_completed_short_optimizer_window(last_window):
    from native_engine.direct_evaluation import bind_periodic_events
    from tt_finetune.runtime.native_epoch_boundaries import document

    evaluation = dict(entry_body="cycle_0",
                      periodic_policy=dict(strategy="epoch", steps=0, on_start=False, on_end=False))
    cycle = [{"block": f"cycle_{index}"} for index in range(3)]
    counts = (2, 2, 1) * 3 + last_window
    tail_epochs = [4] * len(last_window)
    metadata = dict(initial_state=dict(completed_optimizer_updates=3, completed_microbatches=5),
                    speculative_terminal_state=dict(completed_optimizer_updates=3 + len(counts),
                                                    completed_microbatches=5 + sum(counts)),
                    framing="VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1",
                    frames=[dict(geometries=[[1, 128]] * count) for count in counts],
                    optimizer_update_epochs=[1, 1, 1, 2, 2, 2, 3, 3, 3] + tail_epochs,
                    epoch_boundaries=document([False, False, True] * 3 + [False] * len(last_window)))
    invoke = dict(steps=len(counts), initial=3, prefix=2, cycle=cycle, accumulation=2, resume_micro=5)
    events = bind_periodic_events(evaluation, metadata, **invoke)
    assert [(event["absolute_optimizer_step"], event["absolute_micro_step"]) for event in events] == [
        (6, 10), (9, 15), (12, 20),
    ]
    with pytest.raises(ValueError, match="no compiled completed optimizer owner"):
        bind_periodic_events(dict(evaluation, entry_body="cycle_1"), metadata, **invoke)
    with pytest.raises(ValueError, match="typed input clock"):
        bind_periodic_events(evaluation, metadata, **dict(invoke, resume_micro=6))
    with pytest.raises(ValueError, match="typed input prefix"):
        bind_periodic_events(evaluation, dict(metadata, speculative_terminal_state={
            "completed_optimizer_updates": 3 + len(counts), "completed_microbatches": 6 + sum(counts),
        }), **invoke)
