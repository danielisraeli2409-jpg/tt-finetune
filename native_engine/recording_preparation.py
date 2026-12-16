"""Admission of an invocation's actual SDK recording before the device launch."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from tt_finetune.runtime.native_input_tape import NativeInputTape, digest
from .deferred_sdk import FIELD, controller_env, verify_group, verify_mapped
from .recording_evidence import approve_for_replay, collect, read, run_controller
from .structural import pin


def _write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, separators=(",", ":"))


def _mock_worker():
    from .worker import loaded_file_paths
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    request = read("WALK.json")
    role = request["role"]
    if (role not in ("mock", "demand") or "TT_VISIBLE_DEVICES" in os.environ
            or os.environ.get("TT_METAL_TESTING_CAPTURE_MOCK_WRITES") != "1"):
        raise ValueError("SDK discovery requires the record-only controller")
    build = verify_group(request[FIELD])[role]
    if os.environ.get("LD_PRELOAD") != build["runtime"]["path"]:
        raise ValueError("SDK discovery preloaded a different controller")
    verify_mapped(build, loaded_file_paths())
    run_controller(SimpleNamespace(build=build["folder"]), build["proof"])
    verify_mapped(build, loaded_file_paths())


def _walk(path, role, builds, receipts, lane_root, identity, *, proposal=None, approved=None):
    path.mkdir()
    _write(path / "INPUT.json", identity)
    _write(path / "WALK.json", {"role": role, FIELD: receipts})
    (path / "PROGRAM.json").symlink_to(Path(identity["program"]["path"]).resolve(strict=True))
    if proposal is not None:
        _write(path / "PENDING.proposal.json", dict(contract="MOCK_WORKSPACE_REBIND_V1",
            domains=proposal["domains"], physical_admission=False, workspace=proposal["recording"]["placement"],
            metadata=[dict(workspace=p["placement"]) for p in proposal["metadata"]]))
    if approved is not None:
        (path / "PENDING.approved.json").symlink_to(approved.resolve(strict=True))
    env = controller_env(os.environ.copy(), builds, role, lane_root)
    from .installed_sdk import SCHEMA
    if builds[role]["proof"].get("schema") == SCHEMA:
        env.pop("PYTHONPATH", None)
        flags = ["-I", "-B"]
    else:
        # Only source-tree development needs the parent import path.
        env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in sys.path if p)
        flags = ["-B"]
    start = time.monotonic()
    with (path / "runtime.log").open("x") as out:
        result = subprocess.run([sys.executable, *flags, "-m", __name__], env=env, cwd=path,
                                close_fds=True, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Recording {role} failed before physical admission, see {path / 'runtime.log'}")
    if read(path / "INPUT.json") != identity:
        raise ValueError("Recording inputs changed during collection")
    return time.monotonic() - start


def confirm_recording(expected, replay):
    for plan in (expected, replay):
        if plan.get("physical_admission") is not False:
            raise ValueError("Mock execution cannot grant physical admission")
        plan.pop("verification_seconds")
    if replay != expected:
        raise ValueError("Storage or retirement changed on bound recording")


def _reconsider(identity, pressure, folder, runtime_contract, libraries):
    from .original_optimizer_loader import original_scope
    from .recording_retirement import reconsider_unbound_program

    current = identity["program"]
    if (digest(current["path"]) != current["sha256"] or current["sha256"] != pressure["program_sha256"]
            or identity["inputs"]["sha256"] != pressure["inputs_sha256"]):
        raise ValueError("Demand estimate no longer belongs to this invocation")
    program = read(current["path"])
    folder.mkdir()
    with original_scope(program.get("original_optimizer_resources")):
        outcome = reconsider_unbound_program(program, pressure, runtime_contract=runtime_contract,
                                            directory=folder, sdk_libraries=libraries)
    if outcome is None:
        return None
    candidate, witness = outcome
    _write(folder / "PROGRAM.json", candidate)
    _write(folder / "LIFETIMES.json", dict(parent=current, witness=witness))
    return dict(current, **pin(folder / "PROGRAM.json"), deferred_lifetime_proof=pin(folder / "LIFETIMES.json"))


def prepare_recording(*, directory, receipts, lane_root, program, inputs, input_semantics, request_sha256, steps):
    """Collect demand, exhaust applicable lifetime rewrites and prove bound recording.

    Each changed ownership candidate must undergo a new logical SDK walk.
    No physical placements, updates or allocations are attempted in this process.
    """
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    builds = verify_group(receipts)
    directory.mkdir()
    runtime_contract = NativeRuntimeSource.packaged().manifest()
    identity = dict(request=request_sha256, inputs=inputs, input_semantics=input_semantics,
                    program=program, steps=steps)
    if NativeInputTape(inputs).metadata["steps"] != steps:
        raise ValueError("Deferred recording needs the complete invocation tape")
    seen = set()
    timings = []
    while True:
        key = identity["program"]["sha256"]
        if key in seen:
            raise ValueError("No progress in deferred owner selection")
        seen.add(key)
        demand = directory / f"demand-{len(seen)}"
        elapsed = _walk(demand, "demand", builds, receipts, lane_root, identity)
        started = time.monotonic()
        pressure = collect(demand, place=False)
        if pressure["decision"] == "WORKSPACE_PROOF_REQUIRED":
            pressure = collect(demand)
        timings.append(dict(discovery=elapsed, placement=time.monotonic() - started,
                            decision=pressure["decision"], program_sha256=key))
        _write(demand / "PLAN.json", pressure)
        if pressure["decision"] == "BOUND_RECORDING_REQUIRED":
            break
        replacement = _reconsider(identity, pressure, directory / f"revision-{len(seen)}",
                                  runtime_contract, builds["physical"]["sdk_libraries"])
        if replacement is None:
            from .request import CandidateDeclined

            raise CandidateDeclined("full_step_resident", "preparation", "unbound_resource_demand",
                                    "No approved storage plan for " + pressure["decision"],
                                    evidence=pin(demand / "PLAN.json"))
        identity = dict(identity, program=replacement)

    bound = directory / "bound"
    replay = directory / "verified"
    encoded = _walk(bound, "mock", builds, receipts, lane_root, identity, proposal=pressure)
    approve_for_replay(bound, pressure)
    del pressure
    approval = bound / "APPROVED.json"
    approved = pin(approval)
    validated = _walk(replay, "mock", builds, receipts, lane_root, identity, approved=approval)
    approve_for_replay(replay)
    confirm_recording(read(approval), read(replay / "APPROVED.json"))
    placement = read(replay / "PENDING.placement.json")
    if (placement["sealed"]["unexpected"] or placement["before_close"]["unexpected"]
            or pin(approval) != approved or verify_group(receipts) != builds
            or pin(inputs["path"])["sha256"] != inputs["sha256"]):
        raise ValueError("Deferred resource admission changed after verification")
    runtime = builds["physical"]["runtime"]
    recording = dict(approved, controller_sha256=runtime["sha256"], inputs_sha256=inputs["sha256"])
    _write(directory / "DECISION.json", dict(steps=steps, request_sha256=request_sha256,
           initial=program, program=identity["program"], recording=recording, builds=receipts,
           attempts=timings, bound_seconds=encoded, replay_seconds=validated, physical_admission=False))
    return identity["program"], recording


if __name__ == "__main__":
    _mock_worker()
