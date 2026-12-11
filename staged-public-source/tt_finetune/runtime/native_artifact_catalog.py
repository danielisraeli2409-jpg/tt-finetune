"""Exact request lookup and atomic preparation of reusable Native artifacts.

The catalog contains compiler artifacts, not a model-name support/dispatch list.
It cannot change a request, qualify a candidate or replace numerical templates.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import tempfile
import uuid

from .native_input_tape import digest
from .native_data_binding import numerical_request, rebind_data


def prepare_cached_binding(model, args, data_config):
    from ..native_public import NativePublicBinding, request_contract, request_id
    from .native_launch import cache_root, candidate_allowed, launch_profile
    from native_engine.training import binding_directory, binding_matches_preparation

    profile = launch_profile(args)
    root = cache_root(args) / "native"
    key = request_id(model, args, data_config)
    indexes = [root / "catalog.json",
               Path(__file__).resolve().parents[1] / "_resources/native_runtime/programs/index.json"]
    expected = json.loads(json.dumps(request_contract(model, args, data_config), default=str))
    candidates = []
    for index in indexes:
        if not index.is_file():
            continue
        catalog = json.loads(index.read_text())
        if catalog.get("schema") != "tt-native-artifact-catalog-v1":
            raise ValueError("Native compiler artifact catalog differs")
        matches = [row for row in catalog["entries"] if row["request_id"] == key]
        if len(matches) > 1:
            raise ValueError("Ambiguous Native compiler artifacts for the same exact request")
        candidates.extend((index, row, bool(matches))
                          for row in (matches or catalog["entries"]))
    # Ordinary cold compilation publishes request bindings directly. Reuse
    # those immutable artifacts too; do not require a hand-maintained catalog
    # for every CPU template or supervision choice.
    candidates.extend((root / "catalog.json", dict(binding=dict(
        path=str(path), sha256=digest(path))), False)
        for path in sorted(root.glob("*/binding.json")))
    for index, row, exact in sorted(candidates, key=lambda item: not item[2]):
        identity = row["binding"]
        path = Path(identity["path"])
        if not path.is_absolute():
            path = index.parent / path
        try:
            if digest(path) != identity["sha256"]:
                raise ValueError("Native catalog artifact changed")
            manifest = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            if exact:
                raise
            _record_unusable(root, path, error)
            continue
        if not binding_matches_preparation(manifest, profile):
            continue
        if exact and manifest["request"] != expected:
            raise ValueError("Native catalog artifact differs from the requested numerical contract")
        reuse = manifest["request"] != expected
        if reuse and numerical_request(manifest["request"]) != numerical_request(expected):
            continue
        allowed = candidate_allowed(args)
        if manifest["status"] == "INTEGRATION_CANDIDATE" and not allowed:
            continue
        try:
            if "runtime_build" in manifest and "runtime_build_receipt" not in manifest:
                if manifest["status"] != "INTEGRATION_CANDIDATE":
                    raise ValueError("A rebuilt Native runtime cannot inherit binary qualification")
                from .native_runtime_build import prepare_runtime
                runtime, receipt = prepare_runtime(manifest["runtime_build"], args)
                manifest = {**manifest, "runtime": runtime, "runtime_build_receipt": receipt}
            NativePublicBinding(path, manifest, allow_candidate=allowed).verify()
        except (OSError, ValueError) as error:
            if exact:
                raise
            # A different source generation remains immutable evidence. It
            # must neither be consumed nor prevent fresh compilation. Never
            # rename/delete an artifact another live worker might reference.
            _record_unusable(root, path, error)
            continue
        if reuse:
            manifest = rebind_data(manifest, expected, origin=dict(
                path=str(path), sha256=identity["sha256"]))
            if manifest is None:
                continue
            NativePublicBinding(path, manifest, allow_candidate=allowed).verify()
        target = binding_directory(model, args, data_config, root=root, profile=profile) / "binding.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with (target.parent / "prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                return target
            descriptor, temporary = tempfile.mkstemp(prefix=".binding-", dir=target.parent)
            try:
                with os.fdopen(descriptor, "w") as stream:
                    json.dump(manifest, stream, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.link(temporary, target)
                directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                os.unlink(temporary)
        return target
    return None


def _record_unusable(root, path, error):
    directory = root / "rejected-artifacts"
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / (uuid.uuid4().hex + ".json")
    with receipt.open("x") as stream:
        json.dump(dict(artifact=str(path), error=type(error).__name__ + ": " + str(error),
                       artifact_preserved=True, artifact_consumed=False), stream)
        stream.write("\n")
