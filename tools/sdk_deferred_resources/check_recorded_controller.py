"""Check a planned SDK recording against the same mock or a guarded physical controller."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from check_controller_preflight import approve_for_replay, run_controller
from check_matmul_schedule import control_profile, pinned_kernel_root
from check_ttmlir_submission import digest, read, clean_env, HERE


def verify(path, proof):
    if not __debug__ or any(digest(k)!=v for k,v in (proof["dependencies"]|proof["controller_files"]).items()):
        raise ValueError("Rebuilt controller dependency changed")
    identity=read(path/"INPUT.json")
    if digest(identity["program"]["path"])!=identity["program"]["sha256"]:
        raise ValueError("Program changed")
    plan=read(path/"APPROVED.json")
    if (plan["program_sha256"]!=identity["program"]["sha256"]
            or identity["inputs"]["sha256"]!=plan["inputs_sha256"]
            or identity["steps"]!=plan["steps"]):
        raise ValueError("Stale recording plan")
    return identity


def physical_worker(opts, proof, identity):
    from tt_finetune.runtime.native_input_tape import NativeInputTape, auxiliary_input_preparer
    from tt_finetune.runtime.native_prepared_data import NativeDataContract
    from native_engine.compiler_environment import parent_only_runtime_preload
    from native_engine.runtime import run_prepared_native_program

    lease=read("lease.json")
    if os.environ["TT_VISIBLE_DEVICES"]!=lease["bdf"] or str(lease["index"])!=os.environ["TT_FINETUNE_PHYSICAL_CARD_INDEX"]:
        raise ValueError("Device lease identity changed")
    lib=opts.build/"controller.so"
    mapped={str(Path(line.split()[-1]).resolve()) for line in Path("/proc/self/maps").read_text().splitlines()
            if line.split()[-1].startswith("/")}
    for name in ("libtt_metal.so","_ttnncpp.so","libTTMLIRRuntime.so","libtt_stl.so","controller.so"):
        path, = [k for k in mapped if Path(k).name==name]
        if path not in (proof["dependencies"]|proof["controller_files"]):
            raise RuntimeError("Unexpected loader provider "+path)
    program=read(identity["program"]["path"])
    tape=NativeInputTape(identity["inputs"])
    contract=NativeDataContract.from_program(program,**identity["input_semantics"])
    aux=auxiliary_input_preparer(program,contract)
    library=ctypes.CDLL(str(lib),mode=os.RTLD_NOW|os.RTLD_LOCAL)
    runtime=dict(path=str(lib),sha256=digest(lib))
    approval=opts.source/"APPROVED.json"
    verified=dict(path=str(approval),sha256=lease["approval_sha256"],
                  controller_sha256=runtime["sha256"],inputs_sha256=identity["inputs"]["sha256"])
    with tape.native_inputs(contract,steps=identity["steps"],auxiliary_inputs=aux) as inputs:
        with parent_only_runtime_preload(library,runtime,receipt="COMPILER_ENV.json"):
            result=run_prepared_native_program(library=library,runtime_identity=runtime,
                program_identity=identity["program"],provider=inputs.provider,device=lease["device"],
                output_dir=opts.output/"execution",lease_descriptors=lease["fds"],lease_paths=lease["locks"],
                data_inputs=inputs,observe_prelaunch_allocations=opts.mode=="observe",
                approved_recording=verified)
    Path("RESULT.json").write_text(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","build","output"):
        parser.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--mode",choices=("mock","observe","train"),required=True)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--previous",type=lambda s:Path(s).resolve(strict=True))
    opts=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    proof=read(opts.build/"VERIFIED_BUILD.json")
    mock=opts.mode=="mock"
    if proof["collect_only"] != mock:
        raise ValueError("Wrong controller build")
    identity=verify(opts.source,proof)
    if opts.worker:
        if Path.cwd()!=opts.output:
            raise ValueError("Wrong worker directory")
        if mock:
            return run_controller(opts,proof)
        return physical_worker(opts,proof,identity)
    opts.output.mkdir()
    approval=digest(opts.source/"APPROVED.json")
    # The mock additionally includes the collector headers. Every dependency
    # of the real entry unit and every other object must be common to both.
    shared={path:value for path,value in proof["controller_files"].items()
            if Path(path) not in (opts.build/"controller.so",opts.build/"native_paged_commands_entry13407.o")}
    if not mock:
        previous=read(opts.previous/"CHECK.json")
        if (previous["approval_sha256"]!=approval or previous["mode"]!=("mock" if opts.mode=="observe" else "observe")
                or not previous["verified"] or previous["sdk"]!=proof["dependencies"]
                or not shared.items() <= previous["controller_dependencies"].items()
                or (opts.mode=="train" and previous["controller"]!=digest(opts.build/"controller.so"))):
            raise ValueError("Previous recording qualification does not cover this build")
    command=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker","--mode",opts.mode,
             "--source",str(opts.source),"--build",str(opts.build),"--output",str(opts.output)]
    def environment(env,root):
        for key in ("CPATH","CPLUS_INCLUDE_PATH","C_INCLUDE_PATH","LIBRARY_PATH","LD_AUDIT","LD_DEBUG",
                    "TT_METAL_TESTING_CAPTURE_MOCK_WRITES"):
            env.pop(key,None)
        metal=pinned_kernel_root(opts.build,Path(proof["libraries"][0]).parent/"tt-metal",root)
        checkout=HERE.parents[1]
        env.update(PYTHONPATH=":".join(map(str,(HERE,checkout,checkout/"staged-public-source"))),
                   LD_PRELOAD=str(opts.build/"controller.so"),LD_LIBRARY_PATH=":".join(proof["libraries"]),
                   TT_METAL_HOME=str(metal),TT_METAL_KERNEL_PATH=str(metal),TT_METAL_RUNTIME_ROOT=str(metal),
                   TT_METAL_CACHE=str(opts.build/"pinned-metal-cache"),XDG_CACHE_HOME=str(opts.build/"pinned-xdg"),
                   TT_FINETUNE_NATIVE_ALLOCATOR_OBSERVATION="1")
        return env
    profile=control_profile()
    start=time.monotonic()
    if mock:
        for filename in ("PROGRAM.json","INPUT.json"):
            (opts.output/filename).symlink_to(opts.source/filename)
        (opts.output/"PENDING.approved.json").symlink_to(opts.source/"APPROVED.json")
        roots={(Path(lane["metal_root"])/"runtime").resolve(strict=True) for lane in profile["devices"]}
        root,=roots
        env=environment(clean_env(),root)
        env["TT_METAL_TESTING_CAPTURE_MOCK_WRITES"]="1"
        with (opts.output/"runtime.log").open("w") as out:
            subprocess.run(command,cwd=opts.output,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
        approve_for_replay(opts.output)
        actual=read(opts.output/"APPROVED.json")
        intended=read(opts.source/"APPROVED.json")
        for plan in (actual,intended):plan.pop("verification_seconds")
        if actual!=intended:
            raise ValueError("Bound recording changed the approved storage or retirement graph")
        receipt=read(opts.output/"PENDING.placement.json")
        if receipt["sealed"]["unexpected"] or receipt["before_close"]["unexpected"]:
            raise ValueError("Unplanned storage")
    else:
        from native_engine import launch
        with launch.card_lease(profile,retire_persistent=False) as (lane,fds,paths):
            env=environment(launch.guarded_worker_environment(lane,profile,job=opts.output),
                            Path(lane["metal_root"])/"runtime")
            lease=dict(device=lane["device"],bdf=lane["bdf"],index=lane["index"],fds=fds,locks=paths,
                       approval_sha256=approval,stable_id=lane["stable_id"])
            (opts.output/"lease.json").write_text(json.dumps(lease,indent=2))
            old=Path.cwd()
            try:
                os.chdir(opts.output)
                code=launch.supervise(command,environment=env,descriptors=fds,job=opts.output,lane=lane,profile=profile)
            finally:
                os.chdir(old)
            if code or not read(opts.output/"RESULT.json")["device_closed"]:
                raise RuntimeError("No clean physical completion")
    check=dict(mode=opts.mode,verified=True,controller=digest(opts.build/"controller.so"),
               controller_dependencies=shared,
               sdk=proof["dependencies"],approval_sha256=approval,elapsed_seconds=time.monotonic()-start)
    (opts.output/"CHECK.json").write_text(json.dumps(check,indent=2))
    print("Completed controller check",opts.mode,flush=True)


if __name__=="__main__":
    main()
