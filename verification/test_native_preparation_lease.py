"""Persistent preparation holds the original card and reset flocks."""
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import threading

import pytest

from native_engine import launch
from native_engine.direct_graph_cache import compiler_environment_identity
from tt_finetune.runtime import native_compiler, native_launch
from tt_finetune.runtime.native_input_tape import digest
from tt_finetune.runtime.native_persistent import borrow_preparation_lease
from tt_finetune.runtime_service import NativeRuntimeState, RequestHandler, UnixRuntimeServer
from tt_finetune.service_client import request


def test_private_tt_lang_output_directory_does_not_rekey_numerical_graph():
    shared = {"TT_METAL_HOME": "/sdk/metal", "TT_FINETUNE_STREAMED_NUMERICAL_FAMILY": "original_tt"}
    assert compiler_environment_identity(shared) == compiler_environment_identity(dict(
        shared, TMPDIR="/tmp/fit-a", PYTEST_XDIST_WORKER="/tmp/fit-a/ttl-generated"))
    assert compiler_environment_identity(shared) != compiler_environment_identity(dict(
        shared, TMPDIR="/tmp/fit-a", PYTEST_XDIST_WORKER="different-environment"))
    assert compiler_environment_identity(shared) != compiler_environment_identity(dict(
        shared, TT_METAL_HOME="/sdk/other-metal"))


def test_graph_preparations_share_one_host_slot_and_keep_the_reserve(tmp_path, monkeypatch):
    profile = {"lock_state": str(tmp_path), "host_budget_gib": 16, "minimum_host_headroom_gib": 10}
    monkeypatch.setattr(launch, "available_bytes", lambda: 26 * launch.GIB)
    path = tmp_path / "native-host-preparation.lock"
    with launch.host_graph_preparation(profile):
        with path.open("a") as peer:
            with pytest.raises(BlockingIOError):
                fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(launch, "available_bytes", lambda: 26 * launch.GIB - 1)
    with pytest.raises(RuntimeError, match="graph preparation needs 16 GiB plus 10 GiB"):
        with launch.host_graph_preparation(profile):
            pytest.fail("graph preparation started without its HOST budget")


def test_preparation_borrows_only_the_reserved_session_lease(tmp_path, monkeypatch):
    monkeypatch.setattr(native_compiler, "source_fingerprint", lambda: "same-source")
    monkeypatch.setattr(native_launch, "device_idle", lambda _: None)
    monkeypatch.setattr(native_launch, "device_health", lambda _: None)
    session_root = tmp_path / "native-services" / "card-0"
    session_root.mkdir(parents=True)
    submit = session_root / "submit.lock"
    submit.touch()
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"lock_state": str(tmp_path), "timeout_seconds": 5}))
    socket_path = tmp_path / "runtime.sock"
    lane = {"index": 0, "device": str(tmp_path / "device")}
    with ExitStack() as resources:
        paths = [tmp_path / name for name in ("reset.lock", "card-0.lock")]
        handles = [resources.enter_context(path.open("a")) for path in paths]
        for handle, mode in zip(handles, (fcntl.LOCK_SH, fcntl.LOCK_EX), strict=True):
            fcntl.flock(handle, mode)
        owned = [handle.fileno() for handle in handles]
        startup = dict(schema="NATIVE_PROCESS_SESSION_V1", lane=lane,
                       identity=dict(fingerprint="runtime", document={"source_fingerprint": "same-source"}),
                       profile={"path": str(profile), "sha256": digest(profile)},
                       lease_descriptors=owned, lease_paths=[str(path) for path in paths],
                       required_environment={}, quarantine_path=str(tmp_path / "quarantine.json"),
                       host_budget_gib=2)
        state = NativeRuntimeState("runtime", tmp_path / "info.json", socket_path, startup)
        server = resources.enter_context(UnixRuntimeServer(str(socket_path), RequestHandler))
        server.runtime_state = state
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        resources.callback(worker.join, 5)
        resources.callback(server.shutdown)

        payload = dict(action="native_preparation_lease", engine_fingerprint="runtime", job_id="outside")
        assert request(socket_path, payload, timeout_seconds=3)["status"] == "failed"
        record = dict(fingerprint="runtime", socket=str(socket_path), lane=lane, lease_paths=startup["lease_paths"])
        with submit.open("a") as reservation:
            fcntl.flock(reservation, fcntl.LOCK_EX)
            for name in ("first", "second"):
                with borrow_preparation_lease(record, job=Path(name)) as (actual, descriptors, leases):
                    assert actual == lane and list(leases) == startup["lease_paths"]
                    assert all(fd not in owned for fd in descriptors)
                    assert state.active_job == name
                assert state.active_job is None
                assert native_launch._busy(paths[1])
                assert request(socket_path, {"action": "status"}, timeout_seconds=3)["runtime_usable"]
        assert not (tmp_path / "quarantine.json").exists()
