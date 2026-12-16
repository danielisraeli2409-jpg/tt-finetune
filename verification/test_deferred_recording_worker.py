"""Focused safety checks at the public worker's recording boundary."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from native_engine.deferred_sdk import FIELD, retire_declined_recording, verify_profile, worker_builds
from native_engine.recording_evidence import mock_program_path
from native_engine.recording_preparation import confirm_recording
from native_engine.request import CandidateDeclined
from native_engine.structural import pin
from tt_finetune.runtime.native_progress import progress_configuration


def test_mock_never_claims_committed_progress(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    progress = progress_configuration(output=tmp_path, initial=0, steps=5, total=5, logging_steps=2)
    program = dict(public_committed_progress=progress, experimental_owned_forward=dict(training_steps=5),
                   keep=["timing", "addresses", "commands"])
    original = deepcopy(program)
    assert mock_program_path(program) == b"MOCK-PROGRAM.json"
    assert dict(json.loads(Path("MOCK-PROGRAM.json").read_bytes()), public_committed_progress=progress) == original
    assert program == original and not Path(progress["path"]).exists()
    for key in ("adds_device_synchronization", "adds_numerical_HOST_dispatch"):
        with pytest.raises(ValueError):
            mock_program_path(dict(program, public_committed_progress=dict(progress, **{key: True})))
    with pytest.raises(ValueError):
        mock_program_path(dict(program, public_input_transport={}))


@pytest.mark.parametrize("field", ["program_sha256", "steps", "inputs_sha256", "roots",
                                   "metadata", "commands", "workspace", "physical_admission"])
def test_replay_only_ignores_measurement_time(field):
    plan = dict(verification_seconds=1, program_sha256="A", steps=7, inputs_sha256="B",
                roots=[1], metadata=[2], commands=[3], workspace=[4], physical_admission=False)
    confirm_recording(dict(plan), dict(plan, verification_seconds=2))
    with pytest.raises(ValueError):
        confirm_recording(dict(plan), dict(plan, **{field: True}))


def test_extension_cannot_change_the_original_lease(tmp_path):
    path = tmp_path / "original.json"
    path.write_text(json.dumps(dict(devices=[], minimum_host_headroom_gib=10)))
    profile = {FIELD: {}, "base_launch_profile": pin(path), **json.loads(path.read_bytes())}
    verify_profile(profile)
    with pytest.raises(ValueError):
        verify_profile(dict(profile, minimum_host_headroom_gib=8))
    path.write_text("{}")
    with pytest.raises(ValueError):
        verify_profile(profile)


def test_no_override_and_no_partial_build_group():
    direct = dict(source_free_preparation=True, execution_scope="full_step_resident")
    request = dict(args=dict(runtime_mode="isolated"), context={})
    assert worker_builds({}, direct, request) is None
    assert worker_builds({FIELD:{}}, dict(direct, execution_scope="bounded_resident_regions"), request) is None
    with pytest.raises(ValueError, match="Incomplete"):
        worker_builds({FIELD:{}}, direct, request)


@pytest.mark.parametrize("artifact", [None, "NATIVE_PROGRESS.jsonl", "execution", "recording/DECISION.json",
                                      "checkpoints", "training_metrics.json"])
def test_only_decline_without_submission_can_reselect(artifact, tmp_path):
    request = tmp_path / "request.json"
    request.write_text("{}")
    out = tmp_path / "output"
    plan = out / "recording/demand-1/PLAN.json"
    plan.parent.mkdir(parents=True)
    stamp = pin(request)["sha256"]
    plan.write_text(json.dumps(dict(request_sha256=stamp, physical_admission=False,
                                    decision="UNSUPPORTED_PHYSICAL_CONTRACT")))
    decline = CandidateDeclined("full_step_resident", "preparation", "unbound_resource_demand",
                                 "unsupported storage", evidence=pin(plan))
    (tmp_path / "recording-decline.json").write_text(json.dumps(dict(decline.to_dict(), request_sha256=stamp)))
    if artifact:
        (out / artifact).touch()
        with pytest.raises(ValueError):
            retire_declined_recording(request, out)
        assert plan.exists()
    else:
        with pytest.raises(CandidateDeclined) as declined:
            retire_declined_recording(request, out)
        assert pin(declined.value.evidence["path"]) == declined.value.evidence
        assert not out.exists()


@pytest.mark.parametrize("role", ["physical", "mock", "demand"])
def test_installed_role_cache_does_not_follow_lane_xdg(tmp_path, monkeypatch, role):
    from native_engine import deferred_sdk, installed_sdk

    authority = tmp_path / "sdk" / ("a"*64)
    roles = {r: dict(folder=authority / r, proof=dict(schema=installed_sdk.SCHEMA,
              libraries=[str(authority / "lib64")]),runtime=dict(path=str(authority / r / "controller.so")))
             for r in ("physical","mock","demand")}
    lane = tmp_path / "lanes" / "card"
    lane.mkdir(parents=True)
    monkeypatch.setattr(deferred_sdk, "pinned_kernel_root", lambda *args: lane)
    env = deferred_sdk.controller_env({"TT_FINETUNE_RUNTIME_CACHE": "/stale"}, roles, role, lane)
    assert env["TT_FINETUNE_RUNTIME_CACHE"] == str(authority.parent)
    assert Path(env["XDG_CACHE_HOME"]).is_relative_to(lane.parent)
    assert not Path(env["XDG_CACHE_HOME"]).is_relative_to(authority.parent)
