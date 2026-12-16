"""Collect the original Source trajectory in a separate, never-production sandbox."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, default=str)
        f.write("\n")


def collect(stage, output):
    # This is the original Source worker, not a second call to NativeEngine.fit.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    from native_engine import launch
    from native_engine.bindings import prepare_compiler_runtime
    from native_engine.probe import observe_for_fit
    from native_engine.request import RequestContext, TrainingRequest, prepare_context_data
    from tt_finetune.runtime.native_lease_namespace import validate_installed_profile_namespace
    from tt_finetune.runtime.native_resume import prepare_resume_request
    from tt_finetune.runtime.native_source_capture import capture_source
    import tt_finetune

    request = json.loads((stage/"REQUEST.json").read_bytes())
    pins = json.loads((stage/"INPUTS.json").read_bytes())
    data = stage/request["dataset"]
    if (digest(data) != pins["dataset_sha256"] or digest(stage/"REQUEST.json") != pins["request_sha256"]
            or request["distribution_version"] != importlib.metadata.version("tt-finetune")):
        raise ValueError("Reference identity mismatch")
    snapshot = stage/pins["snapshot"]
    for name, info in pins["model_files"].items():
        if digest(snapshot/name) != info["sha256"]:
            raise ValueError(f"Changed input {name}")
    pkg = Path(tt_finetune.__file__).resolve().parent
    if not pkg.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("Expected the sealed numerical owner")
    witnesses = {str(f.relative_to(pkg)):digest(f) for f in
                 (pkg/"native_source_worker.py", pkg/"runtime/native_source_capture.py",
                  *sorted((pkg/"runtime").glob("dense_source_*.py")))}
    output.mkdir()
    result = dict(case=request["case"], status="STARTED", owner="original_Source",
                  reference_only=True, public_fit_invoked=False, release_qualification=False,
                  owner_inputs=witnesses, original_request_sha256=pins["baseline_request_sha256"],
                  staged_request_sha256=pins["request_sha256"], dataset_sha256=pins["dataset_sha256"],
                  horizon=request["args"]["max_steps"], version=request["distribution_version"],
                  commit=request["frozen_commit"])
    write(output/"REFERENCE_STARTED.json", result)
    started = time.monotonic()
    try:
        tokenizer = request["tokenizer"]
        if tokenizer and tokenizer.pop("staged_local_path", False):
            tokenizer["name_or_path"] = str(stage/tokenizer["name_or_path"])
        args = dict(output_dir=str(output/"reference-output"),
                    compile_cache_dir=str(output/"reference-cache"), **request["args"])
        model = dict(name_or_path=request["checkpoint"], revision=request["revision"],
                     **request["model_options"])
        context = RequestContext(TrainingRequest(
            model=model, tokenizer=tokenizer, args=args, train_dataset=str(data),
            adapter_config=request["adapter_config"], data_config=request["data_config"]))
        prepare_resume_request(context, False)
        prepared = prepare_context_data(context)
        profile = launch.launch_profile(context.args)
        validate_installed_profile_namespace(profile)
        if len(profile["devices"]) != 1:
            raise ValueError("A single isolated device is required")
        tools, _, _, runtime, _, _ = prepare_compiler_runtime(context.args, capture=True)
        with launch.card_lease(profile, retire_persistent=False) as (lane, descriptors, paths):
            def observe():
                return observe_for_fit(profile=profile, lane=lane, descriptors=descriptors, paths=paths,
                                       runtime=runtime, directory=output/"allocator")
            result["capture"] = capture_source(
                context.model, context.args, context.data_config, prepared, context._worker_tokenizer,
                job=output/"capture", tools=tools, runtime=runtime, lane=lane, descriptors=descriptors,
                paths=paths, profile=profile, source_steps=result["horizon"],
                observe_allocator=observe, numerical_reference_only=True)
        launch.device_idle(lane["device"])
        result.update(status="COLLECTED_NEEDS_INDEPENDENCE_AND_BYTES_REVIEW")
    except BaseException as exc:
        result.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        result.update(elapsed_seconds=time.monotonic()-started)
        write(output/"REFERENCE_RESULT.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", type=Path)
    ap.add_argument("output", type=Path)
    collect(**vars(ap.parse_args()))
