"""Only evidence-backed substitutions in post-close qualification are allowed."""
import json
from pathlib import Path

import pytest


@pytest.fixture
def tools(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(root / "qualification"))
    monkeypatch.syspath_prepend(str(root / "sdk_deferred_resources"))
    import compare_resident
    import stage_public_case
    import verify_public_observation
    return compare_resident, stage_public_case, verify_public_observation


def test_alpha_requires_frozen_request(tmp_path, tools):
    compare, _, _ = tools
    source = tmp_path / "request"
    source.write_text(json.dumps({"adapter_config": {"r": 3, "lora_alpha": 17}}))
    row = dict(geometry={"R": 3}, original_request=dict(path=str(source), sha256=compare.sha(source)))
    assert compare.requested_alpha(row) == 17
    with pytest.raises(ValueError):
        compare.requested_alpha(dict(row, geometry={"R": 2}))
    source.write_text("{}")
    with pytest.raises(ValueError):
        compare.requested_alpha(row)


@pytest.mark.parametrize("change", ["added", "missing", "alias", "altered", "original", "receipt"])
def test_tokenizer_relocation_requires_whole_identity(tmp_path, tools, change):
    _, stage, observe = tools
    source, target = tmp_path / "original", tmp_path / "tokenizer"
    source.mkdir()
    asset = "tokenizer.json"
    (source / asset).write_text("old")
    pins = stage.copy_tokenizer(source, target)
    (tmp_path / "REQUEST.json").write_text(json.dumps(dict(
        tokenizer=dict(staged_local_path=True, name_or_path="tokenizer"))))
    def relocation():
        request = dict(tokenizer=dict(name_or_path=str(target)))
        original = dict(tokenizer=dict(name_or_path=str(source)))
        observe.verify_local_tokenizer(request, original, tmp_path, dict(tokenizer_files=pins))
        assert request == original
    relocation()
    if change == "added":
        (target / "extra").touch()
    elif change == "alias":
        (target / asset).unlink()
        (target / asset).symlink_to(source / asset)
    elif change == "missing":
        (target / asset).unlink()
    elif change == "receipt":
        pins[asset]["sha256"] = "0" * 64
    else:
        ((source if change == "original" else target) / asset).write_text("new")
    with pytest.raises(ValueError):
        relocation()


@pytest.mark.parametrize("changed", ["args", "frames", "committed", "unsafe", "receipt", "parent"])
def test_prelaunch_workspace_handoff_is_only_one_input_owner(tmp_path, tools, changed):
    compare, _, _ = tools
    owner, retry = tmp_path / "original", tmp_path / "retry"
    (owner / "inputs").mkdir(parents=True)
    (owner / "observed-workspace-retry").mkdir()
    retry.mkdir()

    def write(path, value):
        path.write_text(json.dumps(value))
        return dict(path=str(path), sha256=compare.sha(path))

    frames = owner / "inputs/tape.json"
    original = dict(inputs=write(frames, {}), args=dict(max_steps=24),
                    context=dict(log_path=str(owner / "runtime.log")))
    words = owner / "uncommitted"
    words.write_bytes(b"x" if changed == "committed" else b"")
    proof = dict(original_request=write(owner / "request.json", original),
                 original_supervision=write(owner / "supervision.json", dict(returncode=1, safety_event=None)),
                 empty_observation=dict(path=str(words), sha256=compare.sha(words)))
    reference = write(owner / "observed-workspace-retry/RETRY.json", proof)
    job = dict(original, context=dict(log_path=str(retry / "runtime.log"), observed_workspace_retry=reference))
    write(retry / "supervision.json", dict(returncode=0, safety_event=None))
    request = retry / "request.json"
    write(request, job)
    if changed != "committed":
        assert compare._workspace_tape_owner(request, job, frames)[0] == str(owner / "request.json")
    if changed == "args":
        job["args"] = dict(max_steps=5)
    if changed == "frames":
        job["inputs"] = write(retry / "other", {})
    if changed == "unsafe":
        write(retry / "supervision.json", dict(returncode=0, safety_event="stop"))
    if changed == "receipt":
        Path(reference["path"]).write_text("{}")
    if changed == "parent":
        (owner / "request.json").write_text("{}")
    write(request, job)
    with pytest.raises(ValueError):
        compare._workspace_tape_owner(request, job, frames)


def test_omitted_empty_tape_capabilities_still_require_exact_typed_data(tmp_path, tools):
    from tt_finetune.runtime.native_prepared_data import NativeDataContract

    compare, _, _ = tools
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    ports = [dict(role=name, data_type_enum=12, itemsize=4, bytes=16,
                  shape=[1, 4], stride=[4, 1]) for name in ("input_ids", "labels", "attention_mask")]
    program = dict(geometry=dict(B=1, S=4), ports=ports)
    spec = dict(attention_mask="right_padding_causal")
    ports[0]["value_range"] = [0, 2047]
    (old / "PROGRAM.json").write_text(json.dumps(program))
    tape = dict(contract=NativeDataContract.from_program(program, **spec).fingerprint,
                input_semantics=spec, steps=1, payload=dict(bytes=48, sha256="a" * 64))
    current = dict(compare.frame_fields(tape), input_semantics=dict(spec, capabilities=[]))

    def check(frames):
        (new / "PROGRAM.json").write_text(json.dumps(program))
        return compare._explicit_empty_capabilities(old / "metrics", new / "metrics", tape, frames)

    ports[1]["value_range"] = [-100, 2047]
    assert check(current)["equal_typed_ports"] == 3
    assert check(dict(current, payload=dict(bytes=48, sha256="b" * 64))) is None
    assert check(dict(current, input_semantics=dict(spec, capabilities=["attention_mask_v1"]))) is None
    assert check(dict(current, input_semantics=dict(attention_mask="all_tokens", capabilities=[]))) is None
    ports[2].update(data_type_enum=14, itemsize=8, bytes=32)
    assert check(current) is None
    ports[2].update(data_type_enum=12, itemsize=4, bytes=16)
    del ports[0]["value_range"]
    assert check(current) is None
