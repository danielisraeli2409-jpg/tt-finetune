"""Separately cached, packaged HOST FlatBuffer creator-interface linker.

The capture/metadata source provenance and cache keys are unchanged. This
executable rewires immutable interfaces only; it neither loads a TT runtime
DSO nor compiles/executes a numerical training program.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
from functools import partial
import shutil
import signal
import subprocess
import tempfile
import time

from .native_input_tape import digest
from .native_runtime_artifact import NativeRuntimeSource


def creator_resources():
    return Path(__file__).resolve().parents[1] / "_resources/native_compiler/creators"


def creator_source_inputs(*, resources=None, runtime_source=None):
    """Seal only consumed sources/headers, not unrelated runtime wrappers."""
    resources = creator_resources() if resources is None else Path(resources)
    return _source_inputs(resources, runtime_source, "PROVENANCE.json",
        "tt-native-source-creator-linker-v1", ("source_creator_ports.cpp",),
        "PACKAGED_HOST_SOURCE_CREATOR_LINKER_V1", "-O1")[0]


def _source_inputs(resources, runtime_source, provenance_name, schema, source_names, identity_schema, optimization):
    source = NativeRuntimeSource.packaged() if runtime_source is None else runtime_source
    provenance_path = resources / provenance_name
    provenance = json.loads(provenance_path.read_text())
    if (provenance["schema"] != schema
            or set(provenance["sources"]) != {*source_names, "qualified_schema_ordered_002.h"}):
        raise ValueError("Unknown packaged creator-linker contract")
    for name, row in provenance["sources"].items():
        path = resources / name
        if Path(name).name != name or digest(path) != row["sha256"]:
            raise ValueError("Packaged creator-linker source changed: " + name)
    headers, includes = [], {}
    for row in source.manifest()["files"]:
        if row["root"] != "native_source":
            continue
        kind = ("flatbuffers" if "/flatbuffers-source-001/include/" in row["path"] else
                "json" if "/header-dependencies-001/json/include/" in row["path"] else None)
        if kind is None:
            continue
        path = source._file(row)
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("Packaged creator-linker header changed: " + row["path"])
        marker = row["path"].rindex("/include/") + len("/include/")
        suffix = Path(row["path"][marker:])
        root = path.parents[len(suffix.parts)-1]
        if kind in includes and includes[kind] != root:
            raise ValueError("Conflicting packaged creator-linker include authorities")
        includes[kind] = root
        headers.append(dict(path=row["path"], bytes=row["bytes"], sha256=row["sha256"]))
    if set(includes) != {"flatbuffers", "json"} or not headers:
        raise ValueError("Packaged creator-linker dependencies are incomplete")
    return [(dict(schema=identity_schema, provenance_sha256=digest(provenance_path),
        sources={key: provenance["sources"][key] for key in (name, "qualified_schema_ordered_002.h")},
        headers=sorted(headers, key=lambda row: row["path"]),
        compiler_flags=["-std=c++20", optimization],
        linked_SDK_runtime_or_numerical_libraries=False,
        original_capture_metadata_PROVENANCE_unchanged=True), resources / name,
        tuple(includes[k] for k in ("flatbuffers", "json"))) for name in source_names]


def creator_command(compiler, source, includes, output, *, flags=("-std=c++20", "-O1")):
    return [compiler, *flags, *[item for path in includes for item in ("-I", str(path))],
            str(source), "-o", str(output)]


def prepare_creator_linker(args, *, portable=False):
    return _prepare_host_tool(args, creator_source_inputs, "source-creator-ports", portable=portable)


def _retention_source_inputs(name):
    names = ("decoder_retained_ports.cpp", "literal_numeric_attributes.cpp")
    inputs = _source_inputs(creator_resources(), None, "RETENTION_PROVENANCE.json",
        "tt-native-original-retention-tools-v1", names, "PACKAGED_HOST_ORIGINAL_RETENTION_TOOL_V1", "-O2")
    return inputs[names.index(name + ".cpp")]


def prepare_retention_tools(args, *, portable=False):
    """Open the original scalar-bit reader and retained-interface linker."""
    return {name: _prepare_host_tool(args, partial(_retention_source_inputs, name), name, portable=portable)
            for name in ("decoder_retained_ports", "literal_numeric_attributes")}


def _prepare_host_tool(args, source_inputs, executable, *, portable=False):
    from .native_launch import GIB, _busy, available_bytes, cache_root, compiler_limits
    identity, source, includes = source_inputs()
    compiler = Path(shutil.which("g++") or "").resolve(strict=True)
    identity["compiler"] = dict(path=str(compiler), sha256=digest(compiler))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = cache_root(args) / "native/creator-tools" / key
    profile = compiler_limits(args, portable=portable)
    if profile is None:
        raise RuntimeError("Native creator preparation needs the installed HOST resource profile")
    state = Path(profile["lock_state"])
    state.mkdir(parents=True, exist_ok=True)
    with (state / "native-host-build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from .native_lease_namespace import validate_installed_profile_namespace
        validate_installed_profile_namespace(profile)
        receipt = target / "build.json"
        if receipt.is_file():
            saved = json.loads(receipt.read_text())
            if (saved["identity"] != identity or saved["helper"]["path"] != str(target/executable)
                    or digest(saved["helper"]["path"]) != saved["helper"]["sha256"]):
                raise ValueError("Cached Native creator-linker identity changed")
            return saved["helper"], dict(path=str(receipt), sha256=digest(receipt))
        if target.exists():
            raise RuntimeError("Incomplete creator preparation preserved: " + str(target))
        with (state / "host-admission.lock").open("a") as admission:
            fcntl.flock(admission, fcntl.LOCK_EX)
            claimed = 0
            for path in state.glob("card-*.lock"):
                number = path.stem.removeprefix("card-")
                if number.isdecimal() and _busy(path):
                    claimed += json.loads((state / f"card-{number}-ram.json").read_text())["host_budget_gib"]
            if claimed + 16 > profile.get("maximum_joint_host_gib", 40) or available_bytes() < 26*GIB:
                raise RuntimeError("HOST RESOURCE LIMIT: creator-linker needs 16 GiB plus 10 GiB reserve")
        target.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=".build-", dir=target.parent))
        output = work / executable
        command = creator_command(str(compiler), source, includes, output, flags=identity["compiler_flags"])
        (work / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        environment = os.environ.copy()
        environment.pop("LD_PRELOAD", None)
        environment.update(PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                           USE_TORCH_XLA="0", OMP_NUM_THREADS="2")
        started = time.monotonic()
        print(f"tt-finetune | preparing Native {executable} (first use)", flush=True)
        with (work / "build.log").open("x") as log:
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True)
            try:
                while process.poll() is None:
                    if available_bytes() < 10*GIB:
                        raise RuntimeError("HOST RESOURCE LIMIT: creator build lost 10 GiB reserve")
                    if time.monotonic()-started > 300:
                        raise TimeoutError("Native HOST creator build exceeded 300 seconds")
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
            raise RuntimeError("Native creator-linker build failed; inspect " + str(work/"build.log"))
        current, _, _ = source_inputs()
        current["compiler"] = dict(path=str(compiler), sha256=digest(compiler))
        if current != identity:
            raise ValueError("Native creator sources/compiler changed during preparation")
        with output.open("rb") as stream:
            magic=stream.read(4)
        if output.stat().st_size < 4096 or magic != b"\x7fELF":
            raise ValueError("Creator compiler did not produce a complete HOST ELF")
        helper = dict(path=str(target / output.name), sha256=digest(output))
        saved = dict(identity=identity, helper=helper, seconds=time.monotonic()-started,
            no_device_opened=True, no_TT_kernel_or_training_graph_compiled=True,
            component_numerical_or_physical_acceptance=False)
        with (work / "build.json").open("x") as stream:
            json.dump(saved, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(work, target)
        return helper, dict(path=str(receipt), sha256=digest(receipt))
