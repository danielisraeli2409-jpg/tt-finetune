"""Admission is determined by the numerical and lifecycle contracts, before dispatch."""
import json
import pytest

from native_engine.deferred_sdk import FIELD, recording_scope, worker_builds
from native_engine.pjrt_placement import placement_scope
from native_engine.structural import pin
from tt_finetune.runtime.native_qualified_sdk_repairs import FIELD as interposer


@pytest.mark.parametrize("where,key,value,reason", [
    ("args", "save_strategy", "steps", "checkpoint_cadence"),
    ("request", "stop_after", 2, "checkpoint_cadence"),
    ("request", "resume", {"step":1}, "checkpoint_restore"),
    ("context", "evaluation_inputs", {}, "evaluation"),
    ("context", "observed_workspace_retry", {"identity":"bound"}, "existing_workspace_binding"),
    ("manifest", "initial_optimizer_step", 1, "checkpoint_restore"),
    ("manifest", interposer, {}, "qualified_sdk_interposer"),
    ("manifest", "execution_scope", "bounded_resident_regions", "region_ownership"),
])
def test_resident_scope(where,key,value,reason):
    manifest = dict(source_free_preparation=True, execution_scope="full_step_resident")
    profile = {FIELD:{}}
    request = dict(args={"runtime_mode":"isolated"}, context={})
    assert recording_scope(profile, manifest, request) is None
    with pytest.raises(ValueError,match="Incomplete"):
        worker_builds(profile, manifest, request)
    dict(manifest=manifest,request=request,**request)[where][key]=value
    assert recording_scope(profile, manifest, request)==reason
    assert worker_builds(profile, manifest, request) is None


def test_layerwise_lifecycle(tmp_path):
    config = tmp_path / "config.yaml"
    original = dict(gradient_accumulation_steps=1, save_strategy="none",save_optim=True,max_steps=5,batch_size=1)
    def contract(**changes):
        config.write_text(json.dumps(dict(original,**changes)))
        return dict(config=str(config), config_sha256=pin(config)["sha256"], memory={},
                    resume=None, initial_step=0, horizon=5, pre_admission_public_output="new")
    streamed = ["--no-eval","--require-streamed-memory-contract"]
    selection = contract()
    assert placement_scope(selection,streamed) is None
    assert placement_scope(selection,streamed+["--stop-after","2"])=="checkpoint_cadence"
    assert placement_scope(dict(selection, evaluation={"path":"eval"}),streamed)=="evaluation"
    assert placement_scope(dict(selection, initial_step=3),streamed)=="checkpoint_restore"
    assert placement_scope(contract(gradient_accumulation_steps=2),streamed)=="accumulation"
    with pytest.raises(ValueError,match="changed"):
        placement_scope(selection,streamed)
    assert placement_scope(contract(save_strategy="steps"),streamed)=="checkpoint_cadence"
    with pytest.raises(ValueError,match="horizon"):
        placement_scope(contract(max_steps=6),streamed)


@pytest.mark.parametrize("mask", ["boolean_window","boolean_scaled","additive_per_head"])
def test_explicit_layerwise_owner(tmp_path,mask):
    config=tmp_path/"config.yaml"
    config.write_text(json.dumps(dict(gradient_accumulation_steps=1,save_strategy="none",save_optim=True,
                                      max_steps=5,batch_size=3)))
    dense = dict(explicit_mask=mask,guarded_dram_bytes=1234,batch_size=3,physical_sequences=[224])
    selection = dict(config=str(config),config_sha256=pin(config)["sha256"],resume=None,
                     memory=dict(guarded_dram_bytes=1234,dense_layerwise=dense), initial_step=0,
                     physical_sequences=[224],loss=dict(policy="public_logits",batch=3,sequence=224),
                     horizon=5,pre_admission_public_output="new")
    assert placement_scope(selection,["--no-eval"]) is None
    with pytest.raises(ValueError,match="Conflicting"):
        placement_scope(selection,["--require-streamed-memory-contract"])
    dense["guarded_dram_bytes"]+=1
    with pytest.raises(ValueError,match="Invalid"):
        placement_scope(selection,["--no-eval"])


def test_dense_variable_owner_and_checkpoint_reads(tmp_path):
    from native_engine.pjrt_placement import _expected_stages
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps(dict(gradient_accumulation_steps=1,save_strategy="steps",save_steps=2,
                                      save_optim=True,max_steps=5,batch_size=1)))
    dense = dict(physical_sequences=[32,96,160],guarded_dram_bytes=4096)
    selection = dict(config=str(config),config_sha256=pin(config)["sha256"],resume=None,
                     memory=dict(guarded_dram_bytes=4096,estimated_peak_bytes=3840,dense_layerwise=dense),
                     initial_step=0,physical_sequences=[32,96,160],loss=dict(policy="public_logits",batch=1,sequence=160),
                     horizon=5,pre_admission_public_output="new")
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    assert placement_scope(selection,["--no-eval"]) is None
    assert [s for s in _expected_stages(tmp_path,5) if s.startswith("checkpoint")] == [
        "checkpoint-read-1", "checkpoint-done-1", "checkpoint-read-3", "checkpoint-done-3"]
    dense["physical_sequences"]=[32,160]
    with pytest.raises(ValueError,match="dense bucket"):
        placement_scope(selection,["--no-eval"])
    config.write_text("{}")
    with pytest.raises(ValueError,match="Changed"):
        _expected_stages(tmp_path,5)


def test_layerwise_stages_follow_actual_frames_not_maximum(tmp_path):
    from native_engine.pjrt_placement import _expected_stages
    from tt_finetune.runtime.native_update_windows import UpdateWindow, window_document
    from native_engine.structural import pin
    import json

    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(gradient_accumulation_steps=3, save_strategy="steps",
                                     save_steps=2, save_optim=True, max_steps=2)))
    tape = tmp_path / "updates.json"
    windows = (UpdateWindow(1, 0, (0, 1, 2)), UpdateWindow(2, 0, (3,)))
    tape.write_text(json.dumps(window_document(windows, accumulation=3, frame_count=4)))
    selection = dict(horizon=2, update_windows=pin(tape), config=str(config),
                     config_sha256=pin(config)["sha256"], initial_step=0, resume=None,
                     memory=dict(gradient_window=dict(max_microbatches=3, storage=dict(arena=128))),
                     pre_admission_public_output="new")
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    command = ["--no-eval", "--require-streamed-memory-contract"]
    assert placement_scope(selection, command) is None
    assert _expected_stages(tmp_path, 2) == (["prepared"] + ["forward-0", "backward-0"] * 3 +
        ["adamw-0", "end-0", "forward-1", "backward-1", "adamw-1", "end-1",
         "checkpoint-read-1", "checkpoint-done-1", "export-read", "terminal", "drained", "finish"])
    tape.write_text("{}")
    with pytest.raises(ValueError, match="Changed resource dependency"):
        placement_scope(selection, command)
