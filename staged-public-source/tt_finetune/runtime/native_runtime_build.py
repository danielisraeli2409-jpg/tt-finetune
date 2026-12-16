"""Prepare the shared Native HOST runtime from its sealed packaged sources.

This builds the existing execution library, not a model, numerical graph or TT
kernel. It opens no device and cannot confer qualification on a new binary.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from .native_input_tape import digest
from .native_runtime_artifact import NativeRuntimeSource


def _runtime_location_binding(source,cache_parent):
    # The ELF's $ORIGIN-relative RPATH is specific to both endpoints. Recipe
    # normalization remains portable; this is the local build-cache binding.
    return dict(runtime_root=str(source.runtime_root.resolve()),
        artifact_parent=str(Path(cache_parent).resolve()))


def prepare_runtime(spec, args, *, portable=False):
    from .native_launch import GIB, _busy, available_bytes, cache_root, compiler_limits

    source = NativeRuntimeSource.packaged()
    proof = source.verify()
    if proof["manifest_sha256"] != spec["source_manifest_sha256"]:
        raise ValueError("Native runtime build request has different source/SDK identity")
    compiler = spec["compiler"]
    if digest(compiler["path"]) != compiler["sha256"]:
        raise ValueError("Native HOST compiler identity changed")
    profile = compiler_limits(args, portable=portable)
    if profile is None:
        raise RuntimeError("Native runtime build needs its installed HOST resource profile")
    cache_parent=(cache_root(args)/'native/runtimes').resolve()
    location_binding=_runtime_location_binding(source,cache_parent)
    cache_identity=dict(source=proof,compiler=compiler,location_binding=location_binding)
    if portable:
        if 'reviewed_build_recipe_sha256' not in spec:
            raise ValueError("Portable Native runtime needs the reviewed HOST build recipe")
        from .native_runtime_build_recipe import HOST_PORTABLE_FLAGS
        cache_identity["portable"] = True
        cache_identity["host_flags"] = list(HOST_PORTABLE_FLAGS)
    if 'reviewed_build_recipe_sha256'in spec:
        from .native_runtime_build_recipe import normalized_recipe,identity
        recipe_sha=identity(normalized_recipe(source,compiler,proof['manifest_sha256']))
        if recipe_sha!=spec['reviewed_build_recipe_sha256']:
            raise ValueError('Native requested build recipe differs from reviewed source/SDK/compiler')
        cache_identity['reviewed_build_recipe_sha256']=recipe_sha
    key = hashlib.sha256(json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()
    directory = cache_parent / key
    target, receipt = directory / "unified_native.so", directory / "build.json"
    lock_path = Path(profile["lock_state"]) / "native-host-build.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from .native_lease_namespace import validate_installed_profile_namespace
        validate_installed_profile_namespace(profile)
        if receipt.is_file():
            saved = json.loads(receipt.read_text())
            if (saved["source"] != proof or saved["compiler"] != compiler
                    or saved.get('location_binding')!=location_binding
                    or saved['runtime']['path']!=str(target)
                    or digest(target) != saved["runtime"]["sha256"]):
                raise ValueError("Cached Native runtime build changed")
            if 'reviewed_build_recipe_sha256'in spec:
                from .native_runtime_build_recipe import verify_build_recipe
                verify_build_recipe(saved.get('build_recipe',{}),source=source,compiler=compiler,
                    source_manifest=proof['manifest_sha256'],expected_sha256=spec['reviewed_build_recipe_sha256'],
                    portable=portable)
            return saved["runtime"], dict(path=str(receipt), sha256=digest(receipt))
        if target.exists():
            raise RuntimeError("Incomplete Native runtime build preserved: " + str(directory))
        with (Path(profile["lock_state"]) / "host-admission.lock").open("a") as admission:
            fcntl.flock(admission, fcntl.LOCK_EX)
            claimed = 0
            for path in Path(profile["lock_state"]).glob("card-*.lock"):
                number = path.stem.removeprefix("card-")
                if number.isdecimal() and _busy(path):
                    claimed += json.loads((path.parent / f"card-{number}-ram.json").read_text())["host_budget_gib"]
            if claimed + 16 > profile.get("maximum_joint_host_gib", 40) or available_bytes() < 26 * GIB:
                raise RuntimeError("HOST RESOURCE LIMIT: runtime compilation needs 16 GiB plus 10 GiB reserve")
        directory.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=".build-", dir=directory.parent))
        output = work / "unified_native.so"
        command = list(source.build_command(output, portable=portable))
        command[0] = compiler["path"]
        from .native_runtime_build_recipe import record_build_recipe
        build_recipe=record_build_recipe(source,compiler,proof['manifest_sha256'],command,output,
            reviewed_environment='reviewed_build_recipe_sha256'in spec, portable=portable)
        print("tt-finetune | preparing Native runtime (first use)", flush=True)
        environment = os.environ.copy()
        environment.pop("LD_PRELOAD", None)
        if 'reviewed_build_recipe_sha256'in spec:
            from .native_runtime_build_recipe import reviewed_toolchain_environment
            environment=reviewed_toolchain_environment(environment)
        environment.update(PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                           USE_TORCH_XLA="0", OMP_NUM_THREADS="2")
        started = time.monotonic()
        (work / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        with (work / "build.log").open("x") as log, (work / "host-memory.jsonl").open("x") as telemetry:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=environment, start_new_session=True, close_fds=True)
            try:
                while process.poll() is None:
                    available = available_bytes()
                    telemetry.write(json.dumps(dict(elapsed=time.monotonic() - started,
                                                    available_bytes=available)) + "\n")
                    telemetry.flush()
                    if available < 10 * GIB:
                        raise RuntimeError("HOST RESOURCE LIMIT: runtime build lost 10 GiB reserve")
                    if time.monotonic() - started > 300:
                        raise TimeoutError("Native HOST runtime build exceeded 300 seconds")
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
        if process.returncode != 0:
            raise RuntimeError("Native HOST runtime build failed; inspect " + str(work / "build.log"))
        if (source.verify()!=proof or digest(compiler['path'])!=compiler['sha256']
                or _runtime_location_binding(source,cache_parent)!=location_binding):
            raise ValueError("Native source/compiler changed during the runtime build")
        with output.open("rb") as stream:
            magic = stream.read(4)
        if output.stat().st_size < 4096 or magic != b"\x7fELF":
            raise ValueError("Native runtime compiler did not produce a complete ELF library")
        runtime = dict(path=str(target), sha256=digest(output), bytes=output.stat().st_size)
        saved = dict(source=proof, compiler=compiler, runtime=runtime,build_recipe=build_recipe,location_binding=location_binding,
                     elapsed_seconds=time.monotonic() - started,
                     build_kind="HOST_SHARED_LIBRARY_ONLY;NO_DEVICE_OR_NUMERICAL_GRAPH_COMPILATION",
                     new_numerical_or_physical_acceptance=False)
        with (work / "build.json").open("x") as stream:
            json.dump(saved, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Same-depth sibling rename preserves the emitted package-relative
        # RPATH. Failed builds stay in their unique work directories.
        os.rename(work, directory)
        print(f"tt-finetune | Native runtime ready | {saved['elapsed_seconds']:.1f}s preparation", flush=True)
        return runtime, dict(path=str(receipt), sha256=digest(receipt))
