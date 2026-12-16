"""Public reporting only. Never acquire hardware to exercise the renderer."""
import io
import json
import re
import sys
from types import SimpleNamespace

import pytest

from tt_finetune import FastTTModel, SFTTrainer, TrainingArguments, cli
from tt_finetune._diagnostics import describe
from tt_finetune._terminal import TrainingDisplay, current, diagnostic_run, training_display
from tt_finetune.errors import TTOutOfMemoryError, classify_runtime_error
from tt_finetune.runtime.native_progress import NativeProgressReader, SCHEMA


def trainer(tmp_path, *, evaluate=False, dataset=None, **options):
    args = TrainingArguments(output_dir=str(tmp_path), max_steps=100,
                             gradient_accumulation_steps=4, per_device_train_batch_size=3,
                             logging_steps=5, **options)
    return SFTTrainer(model=FastTTModel.from_pretrained("fixture/model", max_seq_length=1024),
                      train_dataset=dataset if dataset is not None else [{"text": "example"}],
                      eval_dataset=[{"text": "held out"}] if evaluate else None, args=args)


def test_default_and_explicit_smoke(tmp_path, monkeypatch):
    from tt_finetune.runtime import native_smoke
    request = trainer(tmp_path)
    assert request.args.auto_smoke is False
    assert trainer(tmp_path, auto_smoke=True).args.auto_smoke is True
    monkeypatch.setattr(request, "_inspect_native", lambda method, steps: (method, steps))
    assert request.smoke() == ("smoke", 2)
    monkeypatch.setattr(native_smoke, "_steps", lambda *a: 100)
    calls = []
    monkeypatch.setattr(native_smoke, "run_native_smoke", lambda *a, **kw: pytest.fail("automatic smoke"))
    native_smoke.train_with_native_smoke(
        request, binding=None, prepared_data=None, tokenizer=None, resume=False, stop_after=None,
        launch=lambda **kw: calls.append(kw))
    assert len(calls) == 1 and calls[0]["stop_after"] is None


def test_resident_output_needs_completed_boundary(tmp_path, capsys):
    path = tmp_path / "progress"
    row = dict(schema=SCHEMA, local_step=1, optimizer_step=1, total_optimizer_steps=1,
               completion_proof="EXISTING_CQ_FINISH_AND_EXACT_DEVICE_EPOCH_COUNTER",
               observation_boundary="TERMINAL_CQ_COMPLETION", checkpoint_published=False,
               invocation_checkpoint_acceptance=False, additional_device_reads_or_synchronizations=0,
               completed_window_first_local_step=1, completed_window_last_local_step=1,
               device_step_marker_ms=200, source_microbatch_mean=True,
               loss_observations=[dict(micro=0, word=0x3f80, itemsize=2, data_type_enum=2)])
    with training_display(trainer(tmp_path)) as screen:
        reader = NativeProgressReader(path, initial=0, total=1, steps=1, logging_steps=1)
        with pytest.raises(ValueError, match="completion|completed"):
            reader._display(dict(row, completion_proof="missing"))
        assert screen.last_step == 0
        path.write_text(json.dumps(row)+"\n")
        assert reader.finish() == 1 and screen.last_step == 1
        with diagnostic_run("Probe"):
            assert current() is None
        assert current() is screen
        screen.finish(None, {})
    assert current() is None
    out = capsys.readouterr()
    assert not out.out and "\x1b" not in out.err
    assert "1.0000" in out.err and "Effective batch 12" in out.err


class TTY(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("color", [True, False])
def test_terminal_five_rows(monkeypatch, tmp_path, color):
    monkeypatch.setenv("TERM", "xterm-256color")
    if color:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", "1")
    stream = TTY()
    screen = TrainingDisplay(trainer(tmp_path, evaluate=True, eval_steps=10), stream=stream)
    screen.start()
    screen.selection("bounded_resident_regions", 100)
    for step in range(5, 41, 5):
        screen.update(step, 100, 1.25, 2.15, evaluation=1.3 if step % 10 == 0 else None,
                      norm=0.42, lr=0.00014, tokens=5715)
    screen.eval(40, 1.3, 2.8)
    text = stream.getvalue()
    assert ("38;2;" in text) == color
    last = text.rsplit("\033[J", 1)[1]
    assert "Bounded Resident" in text
    assert "15/100" not in last and "20/100" in last and "40/100" in last
    assert "0.4200" in last and "1.40e-4" in last and "5,715 input tokens/s" in last
    assert "Last evaluation" in last and "2.8s" in last and "ETA 02:09" in last
    lines = re.sub(r"\033\[[\d;]*m", "", last).splitlines()
    assert lines[0].startswith("╭") and lines[8].endswith("╯")
    assert "Eval loss" in lines[1] and "1.3000" in lines[3] and "—" in lines[4]
    assert all(len(row) == screen.console.size()[0] for row in lines[:9])
    assert len([line for line in lines if line.startswith("│")]) == 6


def test_resolved_targets_and_actual_input_rows(tmp_path):
    data = tmp_path / "samples.jsonl"
    data.write_text('{"text":"one"}\n\n {"text":"two"}\n{"text":"three"}')
    stream = io.StringIO()
    screen = TrainingDisplay(trainer(tmp_path, dataset=str(data)), stream=stream)
    screen.start()
    layout = tmp_path / "state.json"
    layout.write_text(json.dumps({"regions": [
        {"parameter_name": f"layers.{layer}.{name}.lora_A.default.weight", "logical_shape": [3, 4]}
        for layer in range(2) for name in ("q_proj", "k_proj")
    ]}))
    screen.binding({"state_layout": {"path": str(layout)}})
    screen.selection("full_step_resident", 100)
    screen.update(5, 100, 2.5, 0.23)
    screen.finish(None, {})
    out = stream.getvalue()
    assert "3 examples  ·  samples.jsonl  |  100 updates" in out
    assert "Targets       q_proj, k_proj\n" in out and "48 parameters" in out
    assert "Eval loss" not in out and "Last evaluation" not in out
    assert out.count("╭") == out.count("╯") == 1 and "\033" not in out


def test_display_does_not_consume_stream_or_count_its_update_limit(tmp_path):
    def rows():
        yield {"text": "first"}
        pytest.fail("display iterated a one-shot dataset")
    request = trainer(tmp_path, dataset=rows())
    screen = TrainingDisplay(request)
    assert screen.fields["Dataset"] == "Iterable dataset  |  100 updates"
    assert next(iter(request.train_dataset)) == {"text": "first"}


def test_late_eval_results_and_no_stale_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    for live in (False, True):
        stream = TTY() if live else io.StringIO()
        screen = TrainingDisplay(trainer(tmp_path, evaluate=True), stream=stream)
        screen.console.size = lambda: (64, 30)
        screen.update(5, 100, 2.4, 0.6)
        screen.update(10, 100, 2.2, 0.7)
        late = {"evaluation_events": [{"step": 5, "loss": 2.321}, {"step": 10, "loss": 2.123}]}
        screen.observe(late)
        screen.observe(late)
        screen.finish(None, {})
        out = stream.getvalue().rsplit("\033[J", 1)[-1]
        assert "Eval loss" in out and "2.3210" in out and "2.1230" in out
        assert out.count("╭") == out.count("╯") == 1
        if live:
            assert all(len(s) <= 64 for s in out.splitlines())
    screen = TrainingDisplay(trainer(tmp_path, evaluate=True, eval_strategy="none"), stream=TTY())
    screen.update(5, 100, 2.4, 0.6)
    assert "Eval loss" not in screen.console.stream.getvalue()


def test_layerwise_progress_is_scoped_and_deduplicated(tmp_path):
    stream = io.StringIO()
    screen = TrainingDisplay(trainer(tmp_path, evaluate=True, eval_steps=10), stream=stream)
    path = tmp_path / "training_metrics.json"
    path.write_text("stale")
    screen.watch_layerwise(tmp_path, tmp_path, 5)
    path.write_text('{"training_progress":')
    screen.poll(tmp_path)
    assert not screen.rows
    metrics = dict(architecture={"selected_lora_paths": ["a.q_proj", "a.v_proj", "b.q_proj"]},
                   training_progress=dict(step=15, total_steps=100, train_loss=1.4, seconds=2.0),
                   step_losses=[2.0]*10, step_e2e_seconds=[2.0]*10, step_learning_rates=[0.0002]*10,
                   gradient_clipping={"history": [dict(step=10, pre_clip_l2_norm=1.234)]},
                   evaluation_events=[dict(step=10, eval_loss=2.345, seconds=0.1)])
    path.write_text(json.dumps(metrics))
    screen.poll(tmp_path/"discovery")
    assert not screen.rows
    screen.poll(tmp_path)
    screen.observe(metrics)
    screen.finish(None, {})
    text = stream.getvalue()
    assert text.count("10/100") == 1 and "5/100 " not in text.replace("15/100", "")
    assert "1.2340" in text and "2.3450" in text and "Invocation complete" in text
    assert text.count("Targets       q_proj, v_proj") == 1
    assert "Training complete" not in text and "\033" not in text


def test_cli_errors_json_and_debug(monkeypatch, tmp_path, capsys):
    path = tmp_path / "invalid.json"
    path.write_text('{"model":\n}')
    monkeypatch.setattr(sys, "argv", ["tt-finetune", "train", str(path)])
    with pytest.raises(SystemExit) as err:
        cli.main()
    out = capsys.readouterr()
    assert err.value.code == 1 and out.out == ""
    assert "line 2" in out.err and "column 1" in out.err and "--debug" in out.err
    assert "Traceback (most recent call last)" not in out.err
    sys.argv.append("--debug")
    with pytest.raises(json.JSONDecodeError):
        cli.main()


def test_cli_success_stdout_is_json(monkeypatch, capsys):
    def train(**kwargs):
        print("backend noise")
        return SimpleNamespace(output_dir="out", adapter_dir="adapter", metrics_path="metrics")
    monkeypatch.setattr(SFTTrainer, "from_yaml", lambda *a, **kw: SimpleNamespace(train=train))
    monkeypatch.setattr(sys, "argv", ["tt-finetune","train","fixture.yaml"])
    cli.main()
    out = capsys.readouterr()
    assert json.loads(out.out)["adapter_dir"] == "adapter" and "backend noise" in out.err


def test_error_distinctions():
    error = TTOutOfMemoryError("failed")
    error.candidate_declines = [dict(strategy="resident", stage="placement", kind="fragmentation",
        reason="contiguous block too small", evidence=dict(required_bytes=123456, available_bytes=987654))]
    summary = describe(error)
    assert "fragmentation" in summary and "123,456" in summary and "987,654" in summary
    assert "L1" not in str(classify_runtime_error("unsupported shape"))
    assert "Host memory limit" in describe(MemoryError())
    assert "hf_abcdef123456789" not in describe(ValueError("token=hf_abcdef123456789"))
