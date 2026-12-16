"""Collect a released Resident request in the record-only SDK process. Never train in mock mode."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from types import SimpleNamespace

from check_ttmlir_submission import HERE, clean_env, digest, read
from native_engine.recording_evidence import approve_for_replay, run_controller


def verify_compiler_origin(binding, origin):
    """Check the exact Python provenance of an already compiled numerical input.

    Never import the old compiler. Executable resources, tensor data, runtime
    sources and optimizer assets must still pass the normal file digest check.
    """
    if not origin:
        return {}
    tree, revision=origin
    root=Path(tree).resolve(strict=True)
    def git(*args):
        return subprocess.check_output(["git","-C",str(root),*args])
    if len(revision)!=40 or git("rev-parse","--verify",revision+"^{commit}").decode().strip()!=revision:
        raise ValueError("Need the immutable producer commit")
    result={}
    for path,expected in binding["inputs"].items():
        file=Path(path)
        if file.suffix!=".py" or not file.is_relative_to(root/"native_engine"):
            continue
        key="native_engine:"+file.relative_to(root/"native_engine").as_posix()
        if binding["source_files"].get(key)!=expected:
            raise ValueError("Unbound compiler origin "+path)
        blob=git("cat-file","blob",revision+":"+file.relative_to(root).as_posix())
        if hashlib.sha256(blob).hexdigest()!=expected:
            raise ValueError("Producer source mismatch "+path)
        result[path]=expected
    if not result:
        raise ValueError("Compiler repository does not own this binding")
    return dict(tree=str(root),commit=revision,inputs=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request","build","output"):
        parser.add_argument("--"+name, type=lambda v:Path(v).resolve(), required=True)
    parser.add_argument("--initializer",type=lambda v:Path(v).resolve(strict=True))
    parser.add_argument("--benchmark-host-cpu",type=int)
    parser.add_argument("--compiler-origin",nargs=2,metavar=("TREE","COMMIT"))
    parser.add_argument("--kernel-build",type=lambda path:Path(path).resolve(strict=True))
    parser.add_argument("--reuse-input",nargs=2,metavar=("INPUT_JSON","SHA256"))
    parser.add_argument("--plan-demand",type=lambda p:Path(p).resolve(strict=True))
    parser.add_argument("--reconsider-lifetimes",type=lambda p:Path(p).resolve(strict=True))
    parser.add_argument("--worker",action="store_true")
    opts=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    proof = read(opts.build/"VERIFIED_BUILD.json")
    if not proof["collect_only"] or not __debug__:
        raise ValueError("Require checked preflight build")
    if any(digest(k)!=v for k,v in (proof["dependencies"]|proof["controller_files"]).items()):
        raise ValueError("Controller input changed")
    if opts.worker:
        if Path.cwd()!=opts.output:
            raise ValueError("Worker requires private evidence directory")
        return run_controller(opts,proof)
    from native_engine.launch import launch_profile
    from tt_finetune.runtime.native_input_tape import NativeInputTape
    from tt_finetune.runtime.native_training_program import prepare_training_program
    opts.output.mkdir()
    req=read(opts.request)
    for record in [req["binding"],req["inputs"]]:
        if digest(record["path"])!=record["sha256"]:
            raise ValueError("Frozen identity changed")
    binding=read(req["binding"]["path"])
    if (binding["source_optimizer_updates"] or binding["execution_scope"]!="full_step_resident"
            or binding["initial_optimizer_step"] or req["resume"] or req["stop_after"] is not None):
        raise ValueError("Require fresh Source-free Full Resident program")
    original=binding["template"]
    if digest(original["path"])!=original["sha256"]:
        raise ValueError("Template changed")
    template=read(original["path"])
    if template.get("original_optimizer_resources"):
        from native_engine.original_optimizer_resources import BUNDLE, bind_for_fit, checked_binding
        ref=template["original_optimizer_resources"]
        if digest(ref["path"])!=ref["sha256"]:
            raise ValueError("Optimizer binding changed")
        spec=read(ref["path"])
        authority=digest(BUNDLE/"ARTIFACTS.json")
        if spec["artifact_authority_sha256"]!=authority or digest(spec["artifact_authority"])!=authority:
            raise ValueError("Incompatible optimizer assets")
        sdk, = (path for path,h in proof["dependencies"].items()
                if Path(path).name=="libTTMLIRRuntime.so" and h==spec["qualified_sdk_sha256"])
        rebound=bind_for_fit(opts.build,sdk_runtime=sdk)
        checked_binding(rebound)
        template["original_optimizer_resources"]=rebound
    source=template["CPU_initializer_source"]
    origin=verify_compiler_origin(binding,opts.compiler_origin)
    for path, expected in binding["inputs"].items():
        if origin.get("inputs",{}).get(path)==expected:
            continue
        resolved=opts.initializer if path==source["path"] and opts.initializer else Path(path)
        if digest(resolved)!=expected:
            raise ValueError("Incompatible numerical resource "+path)
    if opts.initializer:
        if digest(opts.initializer)!=source["sha256"]:
            raise ValueError("Initializer content differs")
        if template.get("experimental_device_frozen_lookup"):
            lookup=template["experimental_device_frozen_lookup"]["binding"]
            if digest(lookup["path"])!=lookup["sha256"]:
                raise ValueError("Changed lookup binding")
            table=read(lookup["path"])
            if table["matrix_storage"]["path"]==source["path"]:
                if table["matrix_storage"]["sha256"]!=source["sha256"]:
                    raise ValueError("Lookup refers to another initializer")
                table["matrix_storage"]["path"]=str(opts.initializer)
                local_lookup=opts.output/"LOOKUP.json"
                local_lookup.write_text(json.dumps(table))
                lookup.update(path=str(local_lookup),sha256=digest(local_lookup))
        source["path"]=str(opts.initializer)
    local=opts.output/"TEMPLATE.json"
    local.write_text(json.dumps(template,sort_keys=True))
    tape=NativeInputTape(req["inputs"])
    steps=binding["planned_optimizer_steps"]
    receipt=dict(original=original,compiler_origin=origin,inputs=req["inputs"],input_semantics=binding["input_semantics"],
                 steps=steps,request=digest(opts.request),pinned_inputs=len(binding["inputs"]))
    if opts.reuse_input:
        previous, expected = opts.reuse_input
        if digest(previous)!=expected:
            raise ValueError("Prepared inputs changed")
        old=read(previous)
        prepared=old.pop("program")
        if old!=receipt or digest(prepared["path"])!=prepared["sha256"]:
            raise ValueError("Reused numerical program changed")
        timing=read(prepared["path"]).get("experimental_clean_step_timing") or {}
        if timing.get("selected_host_cpu")!=opts.benchmark_host_cpu:
            raise ValueError("Reused measurement scope changed")
        if opts.reconsider_lifetimes:
            from plan_recording_demand import collect
            from native_engine.original_optimizer_loader import original_scope
            from native_engine.recording_retirement import reconsider_unbound_program
            if (not proof.get("demand_only") or opts.plan_demand
                    or read(opts.reconsider_lifetimes/"INPUT.json") != dict(receipt, program=prepared)):
                raise ValueError("Reconsideration requires the exact unexecuted recording and a discovery build")
            pressure = collect(opts.reconsider_lifetimes, place=False)
            program = read(prepared["path"])
            with original_scope(program.get("original_optimizer_resources")):
                contract = read(HERE.parents[1]/"staged-public-source/tt_finetune/_resources/native_runtime/manifest.json")
                from native_engine.stock_metadata_workspace import RESHAPE_CACHE_LIBRARIES
                libraries = [("lib64/"+Path(k).name, v) for k,v in proof["dependencies"].items()
                             if "lib64/"+Path(k).name in RESHAPE_CACHE_LIBRARIES]
                outcome = reconsider_unbound_program(program, pressure, runtime_contract=contract,
                    directory=opts.output, sdk_libraries=dict(libraries) if len(libraries)==len(RESHAPE_CACHE_LIBRARIES) else None)
                if outcome is None:
                    raise ValueError("No further verified retirement or compact staging candidate")
                program, witness = outcome
            path = opts.output/"PROGRAM.json"
            path.write_text(json.dumps(program, separators=(",", ":")))
            (opts.output/"LIFETIMES.json").write_text(json.dumps(dict(parent=prepared,
                discovery=pressure, witness=witness), indent=2))
            prepared = dict(prepared, path=str(path), sha256=digest(path))
        else:
            (opts.output/"PROGRAM.json").symlink_to(Path(prepared["path"]).resolve(strict=True))
    else:
        if opts.reconsider_lifetimes:
            raise ValueError("Need pinned parent program to reconsider lifetimes")
        prepared=prepare_training_program(
            dict(path=str(local),sha256=digest(local)),steps=steps,output=opts.output/"PROGRAM.json",
            training_input_metadata=tape.metadata,benchmark_host_cpu=opts.benchmark_host_cpu,
            frozen_lookup_profile=launch_profile(SimpleNamespace(compile_cache_dir=None)))
    receipt["program"]=prepared
    (opts.output/"INPUT.json").write_text(json.dumps(receipt,indent=2))
    proposal = None
    if opts.plan_demand:
        from plan_recording_demand import collect
        if proof.get("demand_only") or not opts.reuse_input or read(opts.plan_demand/"INPUT.json") != receipt:
            raise ValueError("Demand rebind requires identical prepared inputs and a concrete SDK mock")
        proposal = collect(opts.plan_demand)
        (opts.output/"DEMAND.json").write_text(json.dumps(proposal,separators=(",",":")))
        if proposal["decision"] != "BOUND_RECORDING_REQUIRED":
            raise ValueError("Cannot rebind these workspace intervals: "+proposal["decision"])
        payload=dict(contract="MOCK_WORKSPACE_REBIND_V1",domains=proposal["domains"],physical_admission=False,
                     workspace=proposal["recording"]["placement"],
                     metadata=[dict(workspace=p["placement"]) for p in proposal["metadata"]])
        (opts.output/"PENDING.proposal.json").write_text(json.dumps(payload,separators=(",",":")))
    root=HERE.parents[1]
    from check_matmul_schedule import pinned_kernel_root
    profile=launch_profile(SimpleNamespace(compile_cache_dir=None))
    roots={(Path(lane["metal_root"])/"runtime").resolve(strict=True) for lane in profile["devices"]}
    kernel_runtime, = roots
    kernel_build=opts.kernel_build or opts.build
    if opts.kernel_build:
        prior=read(kernel_build/"VERIFIED_BUILD.json")
        if not prior["collect_only"] or prior["dependencies"]!=proof["dependencies"]:
            raise ValueError("Kernel toolchain or numerical dependencies changed")
    metal=str(pinned_kernel_root(kernel_build,Path(proof["libraries"][0]).parent/"tt-metal",kernel_runtime))
    env=clean_env()
    env.update(PYTHONPATH=str(root)+":"+str(root/"staged-public-source"), LD_PRELOAD=str(opts.build/"controller.so"),
               LD_LIBRARY_PATH=":".join(proof["libraries"]), TT_METAL_RUNTIME_ROOT=metal,TT_METAL_KERNEL_PATH=metal,
               TT_METAL_HOME=metal, TT_METAL_TESTING_CAPTURE_MOCK_WRITES="1", TT_FINETUNE_NATIVE_ALLOCATOR_OBSERVATION="1",
               TT_METAL_CACHE=str(kernel_build/"pinned-metal-cache"),XDG_CACHE_HOME=str(kernel_build/"pinned-xdg"))
    command=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker","--request",str(opts.request),
             "--build",str(opts.build),"--output",str(opts.output)]
    with (opts.output/"runtime.log").open("w") as log:
        subprocess.run(command,cwd=opts.output,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if proof.get("demand_only"):
        print("Unbound requirements only. Physical addresses and placement remain unverified.")
        return
    approve_for_replay(opts.output, proposal)


if __name__=="__main__":
    main()
