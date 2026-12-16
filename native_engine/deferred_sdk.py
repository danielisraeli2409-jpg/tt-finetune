"""Bind the deferred recording controllers to the installed lane and its toolchain."""
import json
import os
from pathlib import Path

from tt_finetune.runtime.native_input_tape import digest


def release_preparation_heap():
    """Return unused libc arenas before the next isolated, memory-heavy stage.

    Only called outside dispatch, after synchronous owners leave scope. Memory
    admission still uses the supervisor's measured available bytes.
    """
    import ctypes
    import gc

    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)


BLACKHOLE_JIT = {
    "sfpi/compiler/bin/riscv-tt-elf-g++": "19ad92c775f0ef863cb2dcff0ed42eaf9a009e6bab4de8ef26c2f26790cfbe47",
    "hw/lib/blackhole/noc.o": "8692e067f1a0cf03a22ee5c38257522106d16330ab84335df96aa5e5ab1babd1",
    "hw/lib/blackhole/substitutes.o": "d5640b4af8dcba114cf1baaa8cca0760e6c2f494bb9d58a14835809267f32bfb",
    "hw/lib/blackhole/tdma_xmov.o": "e57c76d3a23b2dcf1437bf81a15652f4b73f57d08fd373986056b07f5e553424",
    "hw/lib/blackhole/tmu-crt0.o": "1acdfedd6a52452c9628c96fd37cbca21875921de361f2b9df8c8979d9423598",
}


def pinned_kernel_root(folder, sdk, runtime):
    local = folder / "metal"
    targets = {sub:sdk/sub for sub in ("tools", "tt_metal", "ttnn")}
    targets["runtime"] = runtime
    if not local.exists():
        local.mkdir()
        for sub, target in targets.items():
            (local/sub).symlink_to(target)
    if any((local/sub).resolve(strict=True)!=path.resolve(strict=True) for sub,path in targets.items()):
        raise ValueError("Different SDK source or compiler root")
    from tt_finetune.runtime.native_portable_elf import bindings
    expected = BLACKHOLE_JIT.copy()
    relocated = bindings()
    if relocated is not None:
        compiler = "sfpi/compiler/bin/riscv-tt-elf-g++"
        if relocated["sfpi"]["old"]["compiler_sha256"] != expected[compiler]:
            raise ValueError("Portable SFPI derives from a different toolchain")
        expected[compiler] = relocated["sfpi"]["debian"]["compiler_sha256"]
    if {k:digest(local/"runtime"/k) for k in expected} != expected:
        raise ValueError("Incompatible Blackhole kernel compiler or startup objects")
    return local


# Each specialization has a different entry ABI. A demand-only controller
# must never occupy the final physical slot, even for a corrupt profile.
FIELD = "deferred_recording_builds"
ROLES = {"demand": (True, True), "mock": (True, False), "physical": (False, False)}
ENTRY = "native_paged_commands_entry13407.o"
WORKSPACE = "closed_state_workspace_placement12261.o"
LIBRARIES = {"libtt_metal.so", "_ttnncpp.so", "libTTMLIRRuntime.so", "libtt_stl.so", "libtt-umd.so.0"}


def _read_build(identity, role):
    path = Path(identity["path"])
    if not __debug__ or not path.is_absolute() or digest(path) != identity["sha256"]:
        raise ValueError("Unverified deferred runtime build receipt")
    from .installed_sdk import load_role, SCHEMA
    proof = load_role(path)
    collect, demand = ROLES[role]
    if proof["collect_only"] is not collect or proof["demand_only"] is not demand:
        raise ValueError("Incompatible recording controller role")
    controller = path.parent / "controller.so"
    files = proof["controller_files"]
    if (controller.resolve(strict=True) != controller or files[str(controller)] != identity["controller_sha256"]
            or (ENTRY not in proof["linked"] if proof.get("schema") == SCHEMA
                else str(path.parent / ENTRY) not in files)):
        raise ValueError("Recording role does not own the selected controller")
    return dict(folder=path.parent, proof=proof,
                runtime=dict(path=str(controller), sha256=identity["controller_sha256"]))


def _common(build, *, include_workspace):
    ignored = {ENTRY, "controller.so"}
    if not include_workspace:
        ignored.add(WORKSPACE)
    proof = build["proof"]
    objects = proof["linked"] if "linked" in proof else proof["controller_files"]
    return {path: h for path, h in objects.items()
            if Path(path).name not in ignored}


def verify_group(receipts):
    """Verify SDK provenance before preloading a controller or starting its child."""
    if not isinstance(receipts, dict) or set(receipts) != ROLES.keys():
        raise ValueError("Incomplete recording build group")
    builds = {role: _read_build(receipts[role], role) for role in ROLES}
    if len({build["runtime"]["sha256"] for build in builds.values()}) != len(ROLES):
        raise ValueError("Recording specializations must be distinct")
    physical = builds["physical"]["proof"]
    checked = {}
    for build in builds.values():
        proof = build["proof"]
        if proof["dependencies"] != physical["dependencies"] or proof["libraries"] != physical["libraries"]:
            raise ValueError("Mixed recording SDK dependencies")
        for table in (proof["dependencies"], proof["controller_files"]):
            for path, expected in table.items():
                if path not in checked:
                    checked[path] = digest(path)
                if checked[path] != expected:
                    raise ValueError("Changed recording SDK dependency " + path)
    if (not _common(builds["physical"], include_workspace=True).items()
            <= _common(builds["mock"], include_workspace=True).items()
            or _common(builds["mock"], include_workspace=False)
            != _common(builds["demand"], include_workspace=False)):
        raise ValueError("Recording controllers do not share the same build inputs")
    for build in builds.values():
        build["sdk_libraries"] = cache_contract(build["proof"])
    return builds


def cache_contract(physical):
    from .stock_metadata_workspace import DEFERRED_CACHE_CONTRACTS, DEFERRED_RESHAPE_LIBRARIES

    libraries = [("lib64/" + Path(path).name, h) for path, h in physical["dependencies"].items()
                 if "lib64/" + Path(path).name in DEFERRED_RESHAPE_LIBRARIES]
    if len(libraries) != len(DEFERRED_RESHAPE_LIBRARIES) or dict(libraries) not in DEFERRED_CACHE_CONTRACTS:
        raise ValueError("Unqualified SDK cache and allocator contract")
    return dict(libraries)


def verify_mapped(build, mapped):
    expected = build["proof"]["dependencies"] | {build["runtime"]["path"]: build["runtime"]["sha256"]}
    result = {}
    for name in LIBRARIES | {"controller.so"}:
        candidates = {str(Path(p).resolve(strict=True)) for p in mapped if Path(p).name == name}
        if len(candidates) != 1:
            raise ValueError("Missing or duplicate deferred SDK mapping " + name)
        path, = candidates
        if path not in expected or digest(path) != expected[path]:
            raise ValueError("Unexpected deferred SDK provider " + path)
        result[name] = path
    if any(Path(p).name == "unified_native.so" for p in mapped):
        raise ValueError("Two simultaneous runtime owners")
    return result


def controller_env(env, builds, role, lane_root):
    """Keep physical card identities in the physical process only."""
    runtime = builds[role]
    from .installed_sdk import role_cache, SCHEMA
    if runtime["proof"].get("schema") == SCHEMA:
        # The verified role is <bundles>/<digest>/<role>. Per-device JIT isolation
        # must not change the installed immutable SDK root in child processes.
        env["TT_FINETUNE_RUNTIME_CACHE"] = str(runtime["folder"].parent.parent)
    cache = role_cache(builds["mock" if role == "demand" else role], lane_root)
    libraries = runtime["proof"]["libraries"]
    metal = str(pinned_kernel_root(cache, Path(libraries[0]).parent / "tt-metal", Path(lane_root) / "runtime"))
    for key in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "LIBRARY_PATH", "LD_AUDIT", "LD_DEBUG",
                "TT_METAL_TESTING_CAPTURE_MOCK_WRITES"):
        env.pop(key, None)
    env.update(LD_LIBRARY_PATH=os.pathsep.join(libraries), LD_PRELOAD=runtime["runtime"]["path"],
               TT_METAL_HOME=metal, TT_METAL_KERNEL_PATH=metal, TT_METAL_RUNTIME_ROOT=metal,
               TT_METAL_CACHE=str(cache / "pinned-metal-cache"), XDG_CACHE_HOME=str(cache / "pinned-xdg"),
               TT_FINETUNE_NATIVE_ALLOCATOR_OBSERVATION="1")
    if role != "physical":
        for key in ("TT_VISIBLE_DEVICES", "TT_FINETUNE_PHYSICAL_CARD_INDEX", "TT_FINETUNE_NATIVE_WORKER_CONTEXT"):
            env.pop(key, None)
        env["TT_METAL_TESTING_CAPTURE_MOCK_WRITES"] = "1"
    return env


def recording_scope(profile, manifest, request):
    """Decide ownership before launch. Original contracts still verify their own SDK.

    Both sides of the worker boundary run this predicate. Never mask a
    broken recording group or retry a physical launch on another runtime.
    """
    from tt_finetune.runtime.native_qualified_sdk_repairs import FIELD as repairs

    context = request["context"]
    args = request["args"]
    if FIELD not in profile:
        return "base_sdk_profile"
    if manifest.get("source_free_preparation") is not True or "discarded_preparation_updates" in context:
        return "compiler_reference"
    if manifest["execution_scope"] != "full_step_resident":
        return "region_ownership"
    if repairs in manifest or manifest.get("request", {}).get("experimental_sdk_descriptor_repair"):
        return "qualified_sdk_interposer"
    if request.get("resume") or manifest.get("initial_optimizer_step") or context.get("resume_checkpoint"):
        return "checkpoint_restore"
    if context.get("observed_workspace_retry"):
        return "existing_workspace_binding"
    if context.get("evaluation_inputs") is not None:
        return "evaluation"
    # An ordinary stop_after may be a continuation boundary. A fresh
    # discarded smoke prefix can use the same physical planner as training.
    # The worker still checks the real horizon against its immutable tape.
    smoke = context.get("discarded_smoke_steps")
    stop = request.get("stop_after")
    isolated_prefix = (type(smoke) is int and type(stop) is int and 0 < smoke == stop
                       and args.get("auto_smoke") is False
                       and not context.get("direct_training_only_smoke"))
    if args.get("save_strategy", "none") != "none" or (stop is not None and not isolated_prefix):
        return "checkpoint_cadence"
    if args.get("runtime_mode") != "isolated":
        return "persistent_session"
    return None


def worker_builds(profile, manifest, request):
    """An ineligible recording never replaces an existing lifecycle owner."""
    reason = recording_scope(profile, manifest, request)
    if reason is not None:
        return None
    return verify_group(profile[FIELD])


def verify_worker_env(builds, lane):
    expected = controller_env({}, builds, "physical", lane["metal_root"])
    expected.update(TT_VISIBLE_DEVICES=lane["bdf"], TT_FINETUNE_PHYSICAL_CARD_INDEX=str(lane["index"]))
    if ("TT_METAL_TESTING_CAPTURE_MOCK_WRITES" in os.environ
            or any(os.environ.get(k) != v for k, v in expected.items())):
        raise ValueError("Deferred worker environment differs from the leased lane or verified SDK")
    return {k: expected[k] for k in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT")}


def retire_declined_recording(request_path, output):
    """Allow reselection only for a sealed preparation decline with no physical launch."""
    from .request import CandidateDeclined

    event = request_path.parent / "recording-decline.json"
    if not event.is_file():
        return
    record = json.loads(event.read_bytes())
    if (record["request_sha256"] != digest(request_path)
            or record["stage"] != "preparation" or record["kind"] != "unbound_resource_demand"
            or record["strategy"] != "full_step_resident"
            or any((output / name).exists() for name in
                   ("execution", "checkpoints", "NATIVE_PROGRESS.jsonl", "training_metrics.json",
                    "recording/DECISION.json"))):
        raise ValueError("Cannot change strategy after execution or an unverified decline")
    witness = record["evidence"]
    path = Path(witness["path"]).resolve(strict=True)
    if (not path.is_relative_to((output / "recording").resolve(strict=True)) or path.name != "PLAN.json"
            or witness["sha256"] != digest(path)):
        raise ValueError("Unverified pre-admission evidence")
    plan = json.loads(path.read_bytes())
    if (plan["physical_admission"] is not False or plan["request_sha256"] != record["request_sha256"]
            or plan["decision"] == "BOUND_RECORDING_REQUIRED"):
        raise ValueError("Decline does not belong to this unlaunched recording")
    retained = output.with_name(f"{output.name}.declined-{request_path.parent.name}")
    if retained.exists():
        raise FileExistsError(retained)
    relative = path.relative_to(output.resolve())
    output.rename(retained)
    raise CandidateDeclined(record["strategy"], record["stage"], record["kind"], record["reason"],
                            evidence=dict(path=str(retained / relative), sha256=witness["sha256"]))


def verify_profile(profile):
    """A development build extends a pinned installation, never its lease policy."""
    if "deferred_layerwise_resources" in profile:
        if FIELD not in profile:
            raise ValueError("Layerwise placement requires the verified SDK group")
        profile = dict(profile)
        resources = profile.pop("deferred_layerwise_resources")
        if set(resources) - {"workers", "packer", "rotary"} or not {"workers","packer"} <= set(resources):
            raise ValueError("Unrecognized Layerwise placement resources")
    if FIELD not in profile:
        return
    from tt_finetune.runtime.native_lease_namespace import validate_installed_profile_namespace

    original = profile["base_launch_profile"]
    if digest(original["path"]) != original["sha256"]:
        raise ValueError("Deferred SDK lease profile changed")
    base = json.loads(Path(original["path"]).read_bytes())
    if (FIELD in base or "base_launch_profile" in base
            or profile != dict(base, base_launch_profile=original, **{FIELD: profile[FIELD]})):
        raise ValueError("Deferred SDK may not override installation safety or device policy")
    validate_installed_profile_namespace(dict(base, profile_path=original["path"], profile_sha256=original["sha256"]))
