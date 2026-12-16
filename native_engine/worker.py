"""Private process entry point; normal users call SFTTrainer.train()."""

from __future__ import annotations

import ctypes
import json
import os
from tt_finetune.runtime.native_portable_elf import pjrt_pin
from pathlib import Path
import sys
from time import monotonic_ns
from types import SimpleNamespace


def verify_loaded_runtime_paths(plugin, runtime, mapped, *, observer=None):
    """Require the exact selected files, canonicalizing filesystem aliases.

    /proc reports resolved mappings even when an installed SDK is reached
    through a symlink. A same-basename library at any other resolved path
    remains a rejection; this is not a basename-only or hash-only substitution.
    """
    expected = {Path(plugin).name: Path(plugin).resolve(strict=True),
                Path(runtime).name: Path(runtime).resolve(strict=True)}
    if observer is not None:
        expected[observer.name] = observer
    for name, path in expected.items():
        actual = {Path(item).resolve(strict=True) for item in mapped
                  if Path(item).name == name}
        if actual != {path}:
            raise RuntimeError('Actual loaded Native runtime does not match selected artifacts: ' + name)
    return {name: str(path) for name, path in expected.items()}


def loaded_file_paths():
    return sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                   if len(line.split()) >= 6 and line.split()[-1].startswith('/')})


def run(request_path):
    entered = monotonic_ns()
    from tt_finetune.config import AdapterConfig, TrainingArguments
    from tt_finetune.model import AdapterPlan, BlackholeModel, TokenizerHandle
    from tt_finetune.native_public import NativePublicBinding, train_from_backend
    from tt_finetune.runtime.native_input_tape import NativeInputTape, digest
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource, require_inherited_native_lease

    request_path = Path(request_path)
    request = json.loads(request_path.read_text())
    context = request["context"]
    if "observed_workspace_retry" in context:
        from .interval_workspace import verify_workspace_retry_request
        verify_workspace_retry_request(request)
    require_inherited_native_lease(context["lease_descriptors"], context["lease_paths"])
    profile_identity = request["launch_profile"]
    if digest(profile_identity["path"]) != profile_identity["sha256"]:
        raise ValueError("Native runtime installation profile changed before execution")
    profile = json.loads(Path(profile_identity["path"]).read_text())
    from .deferred_sdk import verify_profile
    verify_profile(profile)
    selected = [lane for lane in profile["devices"] if lane["device"] == context["device"]]
    if len(selected) != 1:
        raise ValueError("Native worker physical device is not its admitted installation lane")
    lane = selected[0]
    expected_paths = [str(profile["global_lock"]),
                      str(Path(profile["lock_state"]) / f"card-{lane['index']}.lock")]
    if list(context["lease_paths"]) != expected_paths:
        raise ValueError("Native worker lane differs from its physical-card lease")
    expected_environment = dict(TT_METAL_HOME=lane["metal_root"],
                                TT_METAL_RUNTIME_ROOT=lane["metal_root"])
    for path, expected in {**profile.get("files", {}), **lane.get("files", {})}.items():
        if digest(path) != expected:
            raise ValueError("Native runtime/toolchain dependency changed: " + path)
    identity = request["binding"]
    if digest(identity["path"]) != identity["sha256"]:
        raise ValueError("Native selected binding changed before worker execution")
    binding = NativePublicBinding(Path(identity["path"]), json.loads(Path(identity["path"]).read_text()))
    binding.verify_runtime()
    from .deferred_sdk import FIELD, worker_builds, verify_mapped, verify_worker_env

    builds = worker_builds(profile, binding.manifest, request)
    selected_runtime = binding.manifest["runtime"]
    if "recording_request" in context:
        raise ValueError("Recording authority must be established by this worker")
    if builds is not None:
        expected_environment = verify_worker_env(builds, lane)
        selected_runtime = builds["physical"]["runtime"]
        context["recording_request"] = dict(receipts=profile[FIELD], lane_root=lane["metal_root"],
            inputs=request["inputs"], request_sha256=digest(request_path), runtime=selected_runtime)
    if context.get("runtime_environment") != expected_environment:
        raise ValueError("Native selected runtime lane changed")
    expected_preload=selected_runtime["path"]
    from tt_finetune.runtime.native_qualified_sdk_repairs import descriptor_for_container,verify_worker_environment
    verify_worker_environment(binding.manifest)
    repair=descriptor_for_container(binding.manifest) or binding.manifest.get('request',{}).get('experimental_sdk_descriptor_repair')
    if repair is None and os.environ.get('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR'):
        raise ValueError('Undeclared Native SDK descriptor repair cannot alter a saved Source authority')
    if repair is not None:
        from tt_finetune.runtime.native_sdk_descriptor_repair import requested_identity,verify_binding,preload
        if requested_identity()!=repair:raise ValueError('Native SDK repair differs from exact Source authority')
        expected_preload=preload(expected_preload,repair)
        verify_binding(repair,require_calls=False)
    from .cq_progress_preload import diagnostic_preload
    expected_preload, observer = diagnostic_preload(expected_preload, binding.manifest["status"], os.environ)
    if os.environ.get("LD_PRELOAD") != expected_preload:
        raise RuntimeError("Native runtime was not preloaded before worker initialization")
    source = NativeRuntimeSource.packaged()
    source.verify()
    plugin = source.runtime_root / "pjrt_plugin_tt.so"
    if digest(plugin) != pjrt_pin(source):
        raise RuntimeError("Native PJRT identity changed")
    ctypes.CDLL(str(plugin), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    verify_loaded_runtime_paths(plugin, selected_runtime["path"], loaded_file_paths(),
                                observer=observer)
    if builds is not None:
        verify_mapped(builds["physical"], loaded_file_paths())
    os.environ["TT_FINETUNE_NATIVE_WORKER_CONTEXT"] = json.dumps(context)
    model_args = request["model"]
    model_args["lora"] = AdapterConfig(**model_args["lora"])
    model_args["adapters"] = tuple(
        AdapterPlan(name=item["name"], adapter=AdapterConfig(**item["adapter"]), path=item["path"],
                    requested_path=item.get("requested_path"),revision=item.get("revision"))
        for item in model_args["adapters"])
    backend = SimpleNamespace(model=BlackholeModel(**model_args),
                              args=TrainingArguments.from_dict(request["args"]))
    tokenizer = None if request["tokenizer"] is None else TokenizerHandle(**request["tokenizer"])
    try:
        tape = NativeInputTape(request["inputs"])
        if binding.manifest.get("source_free_preparation") is True:
            context["source_free_worker_clocks"] = dict(worker_entered=entered,
                                                       worker_runtime_and_input_tape_verified=monotonic_ns())
            os.environ["TT_FINETUNE_NATIVE_WORKER_CONTEXT"] = json.dumps(context)
        result = train_from_backend(backend, binding=binding,
                                    prepared_data=tape,
                                    tokenizer=tokenizer, resume=request["resume"],
                                    stop_after=request["stop_after"])
    finally:
        # The SDK report flag is process-global. End only this observation;
        # persistent card/reset/RAM leases and driver handles stay owned.
        from tt_finetune.runtime.native_optional_diagnostics import disable_native_memory_reports
        disable_native_memory_reports()
    if repair is not None:
        from tt_finetune.text_data.core import write_json
        write_json(request_path.parent/'SDK_DESCRIPTOR_REPAIR.json',verify_binding(repair,require_calls=True),overwrite=False)
    mapped = loaded_file_paths()
    resolved = verify_loaded_runtime_paths(plugin, selected_runtime["path"], mapped)
    if builds is not None:
        resolved.update(verify_mapped(builds["physical"], mapped))
    with (request_path.parent / "loaded-runtime.json").open("x") as stream:
        json.dump(dict(plugin=str(plugin), resolved_selected_files=resolved, plugin_sha256=digest(plugin),
                       loaded_libraries=[p for p in mapped if any(s in p for s in
                           ("libTTMLIR", "pjrt_plugin_tt", "unified_native", "libtt_metal"))],
                       inherited_leases_retained_through_exit=True), stream, indent=2)
    return result


def main():
    path = Path(sys.argv[1])
    try:
        run(path)
    except BaseException as error:
        import traceback
        from .request import CandidateDeclined
        if isinstance(error, CandidateDeclined) and error.kind == "unbound_resource_demand":
            from tt_finetune.runtime.native_input_tape import digest
            with (path.parent / "recording-decline.json").open("x") as stream:
                json.dump(dict(error.to_dict(), request_sha256=digest(path)), stream)
        with (path.parent / "error.json").open("x") as stream:
            json.dump(dict(error=type(error).__name__ + ": " + str(error),
                           traceback=traceback.format_exc()), stream, indent=2)
        raise


if __name__ == "__main__":
    main()
