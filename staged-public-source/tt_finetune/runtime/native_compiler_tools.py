"""Build and verify the existing compiler capture/metadata helpers locally."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

from .native_input_tape import digest
from .native_runtime_artifact import NativeRuntimeSource


def compiler_resources():
    return Path(__file__).resolve().parents[1] / "_resources/native_compiler"


def _capture_identity(source,sdk,compiler,provenance_sha256):
    # capture.so's RTLD_NOLOAD guard and ELF RPATH embed this SDK location.
    # Equal bytes at a different installation are not the same loaded DSO.
    return dict(compiler=dict(path=str(compiler),sha256=digest(compiler)),sdk=sdk,
        source=provenance_sha256,runtime_root=str(source.runtime_root.resolve()))


def _prepare_capture_metadata_tools(args, *, capture, portable=False):
    from .native_launch import GIB, _busy, available_bytes, cache_root, compiler_limits

    resources = compiler_resources()
    provenance = json.loads((resources / "PROVENANCE.json").read_text())
    helpers_to_build = {"metadata": "program_metadata.cpp"}
    if capture:
        helpers_to_build = {"capture": "source_capture.cpp", **helpers_to_build}
    for filename in helpers_to_build.values():
        if digest(resources / filename) != provenance["sources"][filename]["sha256"]:
            raise ValueError("Native compiler helper source changed: " + filename)
    source = NativeRuntimeSource.packaged()
    sdk = source.verify()
    compiler = Path(shutil.which("g++") or "").resolve(strict=True)
    identity = _capture_identity(source,sdk,compiler,digest(resources / "PROVENANCE.json"))
    if not capture:
        identity["helper_scope"] = "METADATA_ONLY"
    if portable:
        if capture:
            raise ValueError("Portable Native HOST preparation excludes the Source capture interposer")
        identity["portable"] = True
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = (cache_root(args) / "native/compiler-tools" / key).resolve()
    profile = compiler_limits(args, portable=portable)
    if profile is None:
        raise RuntimeError("Native compiler requires its installed runtime resource profile")
    state = Path(profile["lock_state"])
    state.mkdir(parents=True, exist_ok=True)
    with (state / "native-host-build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from .native_lease_namespace import validate_installed_profile_namespace
        validate_installed_profile_namespace(profile)
        receipt = target / "build.json"
        if receipt.is_file():
            value = json.loads(receipt.read_text())
            if value["identity"] != identity or value["helpers"].keys() != helpers_to_build.keys():
                raise ValueError("Native compiler helper build identity changed")
            for name,item in value["helpers"].items():
                if item['path']!=str(target/(name+'.so'))or digest(item["path"]) != item["sha256"]:
                    raise ValueError("Native compiler helper binary changed")
            return value
        if target.exists():
            raise RuntimeError("Incomplete Native compiler preparation preserved: " + str(target))
        with (state / "host-admission.lock").open("a") as admission:
            fcntl.flock(admission, fcntl.LOCK_EX)
            claimed = 0
            for path in state.glob("card-*.lock"):
                number = path.stem.removeprefix("card-")
                if number.isdecimal() and _busy(path):
                    claimed += json.loads((state / f"card-{number}-ram.json").read_text())["host_budget_gib"]
            if claimed + 16 > profile.get("maximum_joint_host_gib", 40) or available_bytes() < 26 * GIB:
                raise RuntimeError("HOST RESOURCE LIMIT: Native compiler helper preparation")
        target.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=".build-", dir=target.parent))
        original = source.build_command(work / "unused.so")
        includes = []
        for i, item in enumerate(original[:-1]):
            if item == "-I":
                includes += [item, original[i + 1]]
        runtime = Path(identity['runtime_root']) / "lib64/libTTMLIRRuntime.so"
        helpers = {}
        started = time.monotonic()
        print("tt-finetune | preparing Native compiler tools (first use)", flush=True)
        for name, filename in helpers_to_build.items():
            output = work / (name + ".so")
            loader_flags = (["-Wl,-rpath,$ORIGIN"] if portable else [
                '-DREAL_RUNTIME_PATH="' + str(runtime) + '"', "-Wl,-rpath," + str(runtime.parent)])
            command = [str(compiler), "-std=c++20", "-O2", "-fPIC", "-shared",
                       "-Wno-unknown-pragmas", *includes, str(resources / filename),
                       str(runtime), "-ldl", *loader_flags, "-o", str(output)]
            (work / (name + "-command.json")).write_text(json.dumps(command, indent=2) + "\n")
            environment = os.environ.copy()
            environment.pop("LD_PRELOAD", None)
            environment.update(PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0", USE_TORCH_XLA="0")
            with (work / (name + ".log")).open("x") as log:
                process = subprocess.Popen(command, env=environment, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True,
                                           close_fds=True)
                begin = time.monotonic()
                try:
                    while process.poll() is None:
                        if available_bytes() < 10 * GIB:
                            raise RuntimeError("HOST RESOURCE LIMIT: Native compiler lost its reserve")
                        if time.monotonic() - begin > 300:
                            raise TimeoutError("Native compiler helper build timed out")
                        try:
                            process.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            pass
                except BaseException:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    except ProcessLookupError:
                        process.wait()
                    raise
            if process.returncode:
                raise RuntimeError("Native compiler helper build failed; inspect " + str(work / (name + ".log")))
            helpers[name] = dict(path=str(target / output.name), sha256=digest(output))
        actual_identity = _capture_identity(source, sdk, compiler, digest(resources / "PROVENANCE.json"))
        if not capture:
            actual_identity["helper_scope"] = "METADATA_ONLY"
        if portable:
            actual_identity["portable"] = True
        if (source.verify() != sdk or actual_identity != identity
                or any(digest(resources / filename) != provenance["sources"][filename]["sha256"]
                       for filename in helpers_to_build.values())):
            raise ValueError("Native compiler inputs changed during preparation")
        value = dict(identity=identity, helpers=helpers, seconds=time.monotonic() - started,
                     no_device_opened=True, numerical_program_not_compiled_by_this_HOST_build=True)
        with (work / "build.json").open("x") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(work, target)
        return value


def prepare_tools(args, *, capture=True, portable=False):
    # Separate identity/build: adding this capability does not change the
    # original capture/metadata PROVENANCE or invalidate their exact receipts.
    original = _prepare_capture_metadata_tools(args, capture=capture, portable=portable)
    from .native_creator_tools import prepare_creator_linker
    helper, receipt = prepare_creator_linker(args, portable=portable)
    return {**original, "helpers": {**original["helpers"], "source_creators": helper},
            "source_creators_build_receipt": receipt}
