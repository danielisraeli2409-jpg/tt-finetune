"""Shared SDK recording and interval proof for the worker and standalone checks."""
import ctypes
import json
import os
from pathlib import Path

from .deferred_resource_planning import recording_demand
from .original_optimizer_loader import original_scope
from tt_finetune.runtime.native_input_tape import digest


def read(path):
    return json.loads(Path(path).read_bytes())


def metadata_paths(directory, prefix="PENDING"):
    paths = [p for p in directory.glob(prefix + ".metadata-*.json")
             if p.stem.rpartition(".metadata-")[2].isdigit()]
    paths.sort(key=lambda p: int(p.stem.rpartition(".metadata-")[2]))
    for i, path in enumerate(paths, 1):
        if path.stem.rpartition(".metadata-")[2] != str(i):
            raise ValueError("Missing or duplicate metadata walk")
    return paths


def collect(directory, *, place=True):
    checked = json.loads((directory / "INPUT.json").read_bytes())
    if digest(directory / "PROGRAM.json") != checked["program"]["sha256"]:
        raise ValueError("Unpinned program")
    program = json.loads((directory / "PROGRAM.json").read_bytes())
    meta = metadata_paths(directory)
    paths = [directory / name for name in ("INPUT.json", "RECORD.json", "PENDING.placement.json",
                                          "PENDING.resources.jsonl")] + meta
    hashes = {p.name: digest(p) for p in paths}
    observation = json.loads(paths[1].read_bytes())
    if checked["steps"] != observation["observed_planned_steps"]:
        raise ValueError("Training horizon changed")
    domains = json.loads(paths[2].read_bytes())["domains"]
    with original_scope(program.get("original_optimizer_resources")):
        with paths[3].open() as stream:
            result = recording_demand(observation, program["experimental_owned_forward"], domains,
                                      (json.loads(f.read_bytes()) for f in meta),
                                      (json.loads(line) for line in stream), place=place)
    if hashes != {p.name: digest(p) for p in paths}:
        raise ValueError("Evidence changed while planning")
    return dict(result, inputs_sha256=checked["inputs"]["sha256"], request_sha256=checked["request"],
                program_sha256=checked["program"]["sha256"], steps=checked["steps"], evidence=hashes)


def mock_program_path(program):
    # Observation mode must never own the O_EXCL journal used to publish
    # committed updates. Only the real worker writes it, after its CQ fence.
    # The admission hashes still bind the complete public invocation.
    if "public_committed_progress" not in program:
        return b"PROGRAM.json"
    from tt_finetune.runtime.native_progress import progress_configuration
    copy = dict(program)
    progress = copy.pop("public_committed_progress")
    expected = progress_configuration(output=Path(progress["path"]).parent,
        initial=program.get("initial_optimizer_step", 0),
        steps=program["experimental_owned_forward"]["training_steps"],
        total=progress["total_optimizer_steps"], logging_steps=progress["logging_steps"])
    if progress != expected or "public_input_transport" in program:
        raise ValueError("Preflight can only separate a terminal HOST progress observer")
    path = Path("MOCK-PROGRAM.json")
    with path.open("x") as stream:
        json.dump(copy, stream, separators=(",", ":"))
    if dict(read(path), public_committed_progress=progress) != program:
        raise ValueError("Preflight changed a training operand")
    return os.fsencode(path)


def run_controller(opts, proof):
    from tt_finetune.runtime.native_input_provider import bind_native_input_abi
    from tt_finetune.runtime.native_input_tape import NativeInputTape, auxiliary_input_preparer
    from tt_finetune.runtime.native_prepared_data import NativeDataContract
    from native_engine.compiler_environment import parent_only_runtime_preload

    program = read("PROGRAM.json")
    identity = read("INPUT.json")
    if digest("PROGRAM.json") != identity["program"]["sha256"]:
        raise ValueError("Changed program")
    if "deferred_activation_replay" in program:
        from native_engine.activation_lifetime_replay import verify
        verify(program)
    tape = NativeInputTape(identity["inputs"])
    contract = NativeDataContract.from_program(program, **identity["input_semantics"])
    aux = auxiliary_input_preparer(program,contract)
    lib = opts.build/"controller.so"
    runtime = ctypes.CDLL(str(lib), mode=os.RTLD_NOW|os.RTLD_LOCAL)
    mapped = {str(Path(line.split()[-1]).resolve()) for line in Path("/proc/self/maps").read_text().splitlines()
              if line.split()[-1].startswith("/")}
    for name in ("libtt_metal.so","_ttnncpp.so","libTTMLIRRuntime.so","libtt_stl.so","controller.so"):
        path, = [k for k in mapped if Path(k).name==name]
        if path not in (proof["dependencies"]|proof["controller_files"]):
            raise RuntimeError("Unexpected library "+path)
    bind_native_input_abi(runtime)
    # The original optional dispatch owns/reuses pointwise destinations. A
    # mock walk through the stock module would plan different allocations.
    literal = ()
    if "original_head_loss_owned_region" in program or "original_head_loss_owned_regions" in program:
        from native_engine.deferred_sdk import cache_contract
        from native_engine.original_head_loss_owner import configure_runtime, recipes_for_program, recipe_observation
        literal = configure_runtime(runtime, recipes_for_program(program),
                                    recording_libraries=cache_contract(proof))
    with tape.native_inputs(contract, steps=identity["steps"],auxiliary_inputs=aux) as inputs:
        with parent_only_runtime_preload(runtime,dict(path=str(lib)),receipt="COMPILER_ENV.json"):
            rc = runtime.tt_modular_run_compact_training_v2(
                mock_program_path(program),identity["steps"],b"SDK_MOCK_RECORD_ONLY",b"PENDING",2,inputs.provider.callback,None)
        if "public_committed_progress" in program and Path(program["public_committed_progress"]["path"]).exists():
            raise ValueError("Preflight emitted training progress")
        result = json.loads(runtime.tt_modular_training_program_report())
        if literal and not rc:
            result["original_head_loss_owner_observation"] = recipe_observation(runtime, literal)
        Path("RECORD.json").write_text(json.dumps(result,indent=2))
        if inputs.provider.error is not None:
            raise inputs.provider.error
        expected="SDK_MOCK_SYMBOLIC_DEMAND_ONLY" if proof.get("demand_only") else "SDK_MOCK_ENCODED_PRELAUNCH_ONLY"
        if (rc or result.get("contract")!=expected
                or result["physical_devices_opened"] or result["completed_updates"] or result["admission"]
                or not result["device_closed"] or result["device_close_failure_owners_quarantined"]
                or Path("PENDING").stat().st_size):
            raise ValueError("No complete mock recording")
        print("Mock recording complete. No training or physical admission.",flush=True)


def approve_for_replay(path, proposal=None):
    from native_engine.deferred_resource_planning import compare_bound_demand, verify_recorded_placement
    import time
    started=time.monotonic()
    checked=read(path/"INPUT.json")
    if digest(path/"PROGRAM.json")!=checked["program"]["sha256"]:
        raise ValueError("Program no longer matches collected inputs")
    snapshots = [read(p) for p in metadata_paths(path)]
    observed = read(path/"RECORD.json")
    program = read(path/"PROGRAM.json")
    if "deferred_activation_replay" in program:
        from native_engine.activation_lifetime_replay import verify_lifetimes
        verify_lifetimes(program, observed["physical_workspace"])
    del program
    if proposal:
        match = compare_bound_demand(proposal, observed, snapshots)
        (path/"DEMAND_MATCH.json").write_text(json.dumps(match, indent=2))
    with (path/"PENDING.resources.jsonl").open() as stream:
        plan=verify_recorded_placement(observed,map(json.loads,stream),
                                      read(path/"PENDING.placement.json")["domains"], snapshots)
    if proposal and (proposal["recording"]["placement"] != plan["workspace"] or
                     [row["placement"] for row in proposal["metadata"]] != [x["workspace"] for x in plan["metadata"]]
                     or proposal["cb_count"]!=plan["cb_count"] or proposal["l1_floor"]!=plan["l1_floor"]):
        raise ValueError("Recording differs from the interval or circular buffer proposal")
    plan["program_sha256"]=checked["program"]["sha256"]
    plan["inputs_sha256"]=checked["inputs"]["sha256"]
    plan["steps"]=checked["steps"]
    plan["verification_seconds"]=time.monotonic()-started
    with (path/"APPROVED.json").open("x") as out:
        json.dump(plan,out,separators=(",",":"))
