"""Bind the Layerwise worker to an SDK observation pair and the shared interval placement."""
import ctypes
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tt_finetune.runtime.native_input_tape import digest
from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
from .deferred_sdk import FIELD, controller_env, release_preparation_heap, verify_group
from .pjrt_resources import ALLOCATION_FENCE, RETAINED, propose, verify_bound, verify_worker_mappings, worker_pair
from .structural import pin, read
from .segmented_workspace import INTERVAL_PACKERS

CONFIG = "deferred_layerwise_resources"
CONTEXT = "TT_FINETUNE_PJRT_PLACEMENT"
COMPLETIONS = {"drained", "finish", "local-partition-return"}


def _save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, separators=(",", ":"))


def _resolve(identity):
    path = Path(identity["path"]).resolve(strict=True)
    if digest(path) != identity["sha256"]:
        raise ValueError(f"Changed resource dependency {path}")
    return path


def barriers(folder):
    count = 0
    sequence = []
    with (folder / "pjrt.resources.jsonl").open() as events:
        for line in events:
            event = json.loads(line)
            if event["op"] == "allocate":
                count += 1
            elif (event["op"] == "stage" and event["name"] not in (ALLOCATION_FENCE, RETAINED)
                  and not event["name"].startswith("view:")):
                sequence.append([event["name"], count])
    return sequence


def _verify_drain_epochs(rows, gates, held, unit, pressure_drains=()):
    """Check the final bound addresses at the actual mesh completion frontier.

    The SDK's ordered placement checks destructor ordinals. A destructor still
    in flight cannot enable address reuse until the next *non-retained* return
    (including the allocation-time confirmation of any later destructors).
    """
    from bisect import bisect_left
    from heapq import heappop, heappush
    from .deferred_resource_planning import bank_extent

    if not held and not pressure_drains:
        return
    holds = set(held)
    edges = {at for name, at in gates if name == "local-partition-return"}
    if (held != sorted(holds) or not holds <= edges or min(held, default=1) <= 0
            or max(held, default=0) >= len(rows) or any(type(at) is not int for at in held)):
        raise ValueError("Invalid held worker boundary")
    extra = set(pressure_drains)
    if (sorted(extra) != list(pressure_drains) or extra & edges
            or any(type(n) is not int or not 0 < n < len(rows) for n in extra)):
        raise ValueError("Invalid pressure drain in approved placement")
    fences = sorted((edges - holds) | extra | {at for name, at in gates if name in ("drained", "finish")})
    if not fences or fences[-1] != len(rows):
        raise ValueError("Missing terminal global drain")
    fences.append(len(rows)+1)
    live, retirement = [[], []], []
    for birth, row in enumerate(rows):
        while retirement and retirement[0][0] <= birth:
            _, pool, extent = heappop(retirement)
            intervals = live[pool]
            i = bisect_left(intervals, extent)
            if i == len(intervals) or intervals.pop(i) != extent:
                raise ValueError("Lost a worker owner before a certified drain")
        pool, lo, death = row["pool"], row["address"], row["death"]
        size = bank_extent(row["per_bank"], unit)
        if pool not in (0, 1) or not birth < death <= len(rows)+1:
            raise ValueError("Invalid generation in the worker drain proof")
        extent = lo, lo + size
        intervals = live[pool]
        i = bisect_left(intervals, extent)
        if ((i and intervals[i-1][1] > lo)
                or (i < len(intervals) and intervals[i][0] < extent[1])):
            raise ValueError("Worker address reused before a certified mesh completion")
        intervals.insert(i, extent)
        heappush(retirement, (fences[bisect_left(fences, death)], pool, extent))


def _checkpoint_period(cfg):
    strategy = cfg["save_strategy"]
    if strategy == "none":
        return 0
    period = cfg.get("save_steps", cfg.get("steps_freq"))
    if strategy in ("step", "steps") and type(period) is int and period > 0:
        return period
    return None


def _window_sizes(selection, cfg):
    """The worker checks the file against the literal frame count before use."""
    from tt_finetune.runtime.native_update_windows import validate_windows

    maximum = cfg["gradient_accumulation_steps"]
    if maximum == 1:
        return (1,) * selection["horizon"]
    memory = selection["memory"].get("gradient_window", {})
    if memory.get("max_microbatches") != maximum or not memory.get("storage"):
        raise ValueError("Missing planned Layerwise accumulation workspace")
    document = read(_resolve(selection["update_windows"]))
    count = sum(len(row["frame_indices"]) for row in document["windows"])
    windows = validate_windows(document, frame_count=count,
                               steps=selection["horizon"], accumulation=maximum)
    return tuple(window.divisor for window in windows)


def _expected_stages(folder, horizon):
    import yaml

    # The bound worker has its own output directory but the same pinned
    # schedule. Require a paired read for each scheduled periodic save.
    selection = read(Path(folder) / "selection.json")
    config = Path(selection["config"])
    if digest(config) != selection["config_sha256"] or selection["horizon"] != horizon:
        raise ValueError("Changed bound checkpoint schedule")
    cfg = yaml.safe_load(config.read_text())
    period = _checkpoint_period(cfg)
    if period is None or cfg["max_steps"] != horizon or not cfg["save_optim"]:
        raise ValueError("Unverified bound checkpoint cadence")
    stages = ["prepared"]
    for step, count in enumerate(_window_sizes(selection, cfg)):
        # The existing worker reports optimizer ordinals on the two events
        # of each actual frame. A short epoch tail must not invent any events.
        for _ in range(count):
            stages.extend((f"forward-{step}", f"backward-{step}"))
        stages.extend((f"adamw-{step}", f"end-{step}"))
        if period and (step + 1) % period == 0:
            stages.extend([f"checkpoint-read-{step}", f"checkpoint-done-{step}"])
    return stages + ["export-read", "terminal", "drained", "finish"]


def approve(proposal, folder, horizon):
    report = verify_bound(folder, proposal, COMPLETIONS)
    gates = barriers(folder)
    stages = [name for name, _ in gates if name != "local-partition-return"]
    expected = _expected_stages(folder, horizon)
    if (proposal["contract"] != "PJRT_PREPARATION_CONTROL_V1" or proposal["admission"] is not False
            or not stages or stages[0] != "start" or stages[-len(expected):] != expected
            or gates[-1][1] != report["allocated"] or gates[0][1]):
        raise ValueError("Incomplete PJRT training and terminal export coverage")
    held = proposal.get("retained_at", [])
    pressure = proposal.get("pressure_drains", [])
    _verify_drain_epochs(proposal["roots"], gates, held, proposal["domains"]["dram"]["alignment"], pressure)
    return dict(contract="PJRT_FENCED_TRAINING_V1", admission=True, bound=report, barriers=gates,
                retained_at=held, **({"pressure_drains": pressure} if pressure else {}),
                **{k: proposal[k] for k in ("domains", "roots", "live_until_close", "l1_floor")})


# The pinned PJRT binary serializes but its deserialize-and-load entry
# returns UNIMPLEMENTED. Do not disable the in-process XLA or Metal caches.
_NO_EXECUTABLE_LOAD = frozenset({
    "6aba98b770415aeec79753072c21d247f8d4309bf4b004d1ed80e7d0bbcaec22",
})


def _worker_cache(argv, env, selection, builds, lane):
    from .deferred_sdk import pinned_kernel_root

    # verify_group proved equal SDK dependencies and library lists for
    # both roles. Use one compiler/include spelling across the three phases.
    # The SDK still hashes compiler flags and verifies every dependency.
    sdk = Path(builds["physical"]["proof"]["libraries"][0]).parent / "tt-metal"
    from .installed_sdk import role_cache
    shared = pinned_kernel_root(role_cache(builds["mock"], lane["metal_root"]), sdk, Path(lane["metal_root"]) / "runtime")
    for variable in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT", "TT_METAL_KERNEL_PATH"):
        for name in ("ttnn", "tt_metal", "tools", "runtime"):
            if not (Path(env[variable])/name).samefile(shared/name):
                raise ValueError("Mismatched Layerwise kernel tree")
        env[variable] = str(shared)
    plugin = selection["runtime_libraries"]["pjrt_plugin_tt.so"]
    _resolve(plugin)
    if plugin["sha256"] in _NO_EXECUTABLE_LOAD:
        # The parent continues to own the compilation directory and SDK
        # program cache. Only the unsupported XLA disk round-trip is skipped.
        i = argv.index("--xla-cache")
        del argv[i:i+2]
        env.pop("XLA_PERSISTENT_CACHE_PATH", None)
        env.pop("XLA_PERSISTENT_CACHE_READ_ONLY", None)
        return "PJRT_DESERIALIZE_UNIMPLEMENTED"
    return "PJRT_DEFAULT"


def _isolated_analysis(job, phase, identity, horizon):
    """Release temporary lifetime objects before opening a memory-heavy worker.

    The child runs only the existing planner or bound verifier. No device
    descriptors are inherited. Each input and generated file remains pinned.
    """
    command = [sys.executable, "-B", "-m", __name__, phase, str(job),
               json.dumps(identity), str(horizon)]
    subprocess.run(command, check=True, close_fds=True)
    return pin(job / ("bound/PROPOSED.json" if phase in ("place", "place-rotary") else "APPROVED.json"))


def placement_scope(selection, command):
    """Select fenced preparation only for a complete supported lifecycle.

    An unsupported scope keeps its existing numerical and memory owner.
    Inconsistent evidence is an error regardless of the selected owner.
    """
    import yaml

    cfg_path = Path(selection["config"])
    if selection["config_sha256"] != digest(cfg_path):
        raise ValueError("Layerwise configuration changed before resource selection")
    cfg = yaml.safe_load(cfg_path.read_text())
    dense = selection["memory"].get("dense_layerwise")
    streamed = "--require-streamed-memory-contract" in command
    if dense is not None:
        if streamed or selection["memory"].get("mixed_layerwise") is not None:
            raise ValueError("Conflicting Layerwise physical preparation owners")
        mask = dense.get("explicit_mask")
        loss = selection["loss"]
        if mask is None:
            widths = dense["physical_sequences"]
            if (not isinstance(widths, list) or len(widths) < 2
                    or any(type(width) is not int or width <= 0 for width in widths)
                    or widths != sorted(set(widths)) or widths != selection["physical_sequences"]
                    or cfg["batch_size"] != 1 or loss["batch"] != 1 or loss["policy"] != "public_logits"
                    or widths[-1] != loss["sequence"] or selection.get("tail_geometries")
                    or dense["guarded_dram_bytes"] != selection["memory"]["guarded_dram_bytes"]
                    or not 0 < selection["memory"]["estimated_peak_bytes"] <= dense["guarded_dram_bytes"]):
                raise ValueError("Invalid dense bucket physical preparation contract")
        elif (mask not in ("boolean_window", "boolean_scaled", "boolean_causal", "additive_per_head")
                or dense["batch_size"] != cfg["batch_size"] or dense["batch_size"] != loss["batch"]
                or dense["physical_sequences"] != [loss["sequence"]] or loss["policy"] != "public_logits"
                or dense["physical_sequences"] != selection["physical_sequences"]
                or dense["guarded_dram_bytes"] != selection["memory"]["guarded_dram_bytes"]):
            raise ValueError("Invalid explicit-frame physical preparation contract")
    elif not streamed:
        return "original_layerwise_owner"
    elif selection["memory"].get("mixed_layerwise") is not None:
        raise ValueError("Mixed and streamed Layerwise owners cannot overlap")
    if selection["initial_step"] or selection["resume"] is not None or "--resume-from-checkpoint" in command:
        return "checkpoint_restore"
    if selection.get("evaluation") is not None or "--no-eval" not in command:
        return "evaluation"
    if cfg["gradient_accumulation_steps"] != 1:
        if "update_windows" not in selection:
            return "accumulation"
        _window_sizes(selection, cfg)
    if _checkpoint_period(cfg) is None or not cfg["save_optim"] or "--stop-after" in command:
        return "checkpoint_cadence"
    if not selection.get("pre_admission_public_output"):
        return "existing_output_ownership"
    if cfg["max_steps"] != selection["horizon"]:
        raise ValueError("Layerwise resource horizon changed")
    return None


def run_planned(command, *, environment, descriptors, job, lane, profile):
    """Observe the complete request twice under the same lease before physical dispatch."""
    import yaml
    from .launch import supervise
    options = profile[CONFIG]
    builds = verify_group(profile[FIELD])
    workers = worker_pair(options["workers"], builds, training=True)
    packer = _resolve(options["packer"])
    if digest(packer) not in INTERVAL_PACKERS:
        raise ValueError("Unrecognized interval packer")
    selection_file = job / "selection.json"
    selection = read(selection_file)
    cfg_path = Path(selection["config"])
    cfg = yaml.safe_load(cfg_path.read_text())
    reason = placement_scope(selection, command)
    if reason is not None:
        raise ValueError(f"Cannot use terminal-only placement for {reason}")
    src = NativeRuntimeSource.packaged()
    runtime_cache = src.runtime_root.parents[2]
    cache = Path(command[command.index("--xla-cache")+1]).resolve(strict=True)
    if not job.is_relative_to(cache) or selection_file.resolve() != selection_file:
        raise ValueError("Layerwise dry workers require an isolated compilation directory")
    phase_times = {}
    original = pin(selection_file)
    rotary = None
    def launch(role, folder, approval=None, *, producer=None):
        if pin(selection_file) != original:
            raise ValueError("Changed Layerwise selection")
        dry = role not in ("component", "training")
        worker_role = "mock" if dry else role
        worker = workers[worker_role]
        argv = list(command)
        sel = selection_file
        env = controller_env(environment.copy(), builds, "mock" if dry else "physical", lane["metal_root"])
        cache_status = _worker_cache(argv, env, selection, builds, lane)
        _save(folder / "COMPILER_SCOPE.json", dict(pjrt=cache_status, kernel_root=env["TT_METAL_HOME"],
              plugin=selection["runtime_libraries"]["pjrt_plugin_tt.so"]))
        if role != "training":
            # Never let the planning or initialization worker claim the user's output or publish a checkpoint.
            out = folder / "outputs"
            config = folder / cfg_path.name
            config.write_text(yaml.safe_dump(dict(cfg, project_dir=str(out))))
            sel = folder / "selection.json"
            _save(sel, dict(selection, config=str(config), config_sha256=digest(config),
                            pre_admission_public_output=str(out)))
            argv[argv.index("--config")+1] = str(config)
            argv[argv.index("--output-dir")+1] = str(out)
        if dry:
            generated = folder / "generated"
            generated.mkdir()
            dest = Path(env["TT_METAL_HOME"]) / "generated"
            dest.mkdir(exist_ok=True)
            argv = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-net",
                    "--bind", str(runtime_cache), str(runtime_cache),
                    "--ro-bind", str(src.runtime_root.parents[1]), str(src.runtime_root.parents[1]),
                    "--bind", str(cache), str(cache), "--bind", str(generated), str(dest),
                    "--die-with-parent", "--chdir", str(folder), *argv]
        context = folder / "scope.json"
        _save(context, dict(role=role, selection=pin(sel), worker=options["workers"][worker_role],
                            approval=approval, rotary=rotary, producer=producer))
        env.update({CONTEXT: str(context), CONTEXT+"_SHA": digest(context)},
                   LD_PRELOAD=worker["worker"], TT_FINETUNE_RUNTIME_CACHE=str(runtime_cache),
                   TT_FINETUNE_ORIGINAL_LAYERWISE_SELECTION=str(sel), XLA_REGISTER_INSTALLED_PLUGINS="0",
                   TT_METAL_CACHE=str(cache / "jit"), XDG_CACHE_HOME=str(cache / "xdg"))
        release_preparation_heap()
        started = time.monotonic()
        code = supervise(argv, environment=env, descriptors=descriptors, job=folder, lane=lane, profile=profile)
        phase_times[role] = time.monotonic()-started
        if not code:
            receipt = read(folder / "DRAINED.json")
            if receipt != dict(context=digest(context), events=digest(folder / "pjrt.resources.jsonl"),
                               hardware=not dry):
                raise ValueError("PJRT worker did not drain the requested resource scope")
        return code

    demand, bound = job / "discovery", job / "bound"
    demand.mkdir()
    bound.mkdir()
    if launch("discovery", demand) or not (demand / "UNBOUND.json").is_file():
        raise RuntimeError(f"PJRT discovery did not complete in {demand}")
    if (demand / "ROTARY_REQUEST.json").exists():
        from .pjrt_rotary import prepare_prefix
        phase_times["rotary-discovery"] = phase_times.pop("discovery")
        rotary = prepare_prefix(job, demand, packer, COMPLETIONS, launch)
        demand = job / "training-discovery"
        demand.mkdir()
        if launch("discovery", demand) or not (demand / "UNBOUND.json").is_file():
            raise RuntimeError("Layerwise discovery with device rotary constants failed")
    start = time.monotonic()
    proposed = _isolated_analysis(job, "place-rotary" if rotary else "place",
                                  options["packer"], selection["horizon"])
    phase_times["placement"] = time.monotonic()-start
    if _resolve(proposed) != bound / "PROPOSED.json":
        raise ValueError("Changed Layerwise proposal")
    if launch("bound", bound):
        raise RuntimeError(f"Address-bound preparation did not complete in {bound}")
    start = time.monotonic()
    approved = _isolated_analysis(job, "check", proposed, selection["horizon"])
    phase_times["bound_verification"] = time.monotonic()-start
    _save(job / "PLANNING.json", dict(selection=original, scope=proposed,
          seconds=phase_times, approved=approved, packer=pin(packer), rotary=rotary))
    from tt_finetune._terminal import stage
    stage("Starting verified Layerwise execution")
    code = launch("training", job, approved)
    if not code:
        verified = verify_bound(job, read(_resolve(proposed)), COMPLETIONS, physical=True)
        _save(job / "PHYSICAL.json", dict(report=verified, seconds=phase_times, dispatch=read(job/"DISPATCH.json")))
    return code


class _Events:
    def __init__(self, context, selection):
        from .pjrt_rotary import Initializer
        self.dry = context["role"] not in ("component", "training")
        role = {"training": "planned_execution", "component": "physical_component",
                "rotary-bound": "isolated_assembly", "discovery": "isolated_assembly",
                "bound": "isolated_assembly"}[context["role"]]
        self.selection = selection
        self.rotary = Initializer(context)
        from .installed_sdk import load_role
        self.worker = load_role(_resolve(context["worker"]))
        if (self.worker["role"] != role
                or os.environ["LD_PRELOAD"] != self.worker["worker"]
                or digest(self.worker["worker"]) != self.worker["dependencies"][self.worker["worker"]]):
            raise ValueError("Mismatched PJRT worker role")
        if self.dry:
            if Path("/dev/tenstorrent").exists() or os.environ.get("TT_METAL_TESTING_CAPTURE_MOCK_WRITES") != "1":
                raise RuntimeError("Isolated PJRT preparation cannot access a card")
        elif _resolve(context["approval"]) != Path.cwd() / (
                "COMPONENT.json" if self.rotary.component else "APPROVED.json"):
            raise ValueError("A verified placement is required before opening the device")
        self.stage = ctypes.CDLL(self.worker["worker"]).resource_stage
        self.stage.restype = ctypes.c_char_p
        self.stage.argtypes = (ctypes.c_char_p,)
        self.mapped = False
        self.partition_timing = {}
        self.phase = "startup"

    def __call__(self, event):
        self.rotary.check_stage(event)
        if not self.mapped and event in ("prepared", "rotary"):
            identities = verify_worker_mappings(self.worker, self.selection["runtime_libraries"]["pjrt_plugin_tt.so"])
            _save(Path("MAPPINGS.json"), identities)
            self.mapped = True
        start = time.perf_counter_ns()
        error = self.stage(event.encode())
        elapsed = time.perf_counter_ns()-start
        if event == "local-partition-return":
            phase = self.partition_timing.setdefault(self.phase, {"count": 0, "wait_ns": 0})
            phase["count"] += 1
            phase["wait_ns"] += elapsed
            # Identify the critical return without introducing another
            # synchronization point or logging on the submission path.
            if elapsed > phase.get("max_wait_ns", -1):
                phase["max_wait_ns"] = elapsed
                phase["max_wait_return"] = phase["count"]
        else:
            self.phase = event
        if error:
            raise RuntimeError(error.decode())
        if event != "local-partition-return":
            print("PJRT", event, time.monotonic(), flush=True)

    def record_partition(self, sync_ns):
        # Attribute the wait to its issuer. The measured interval can include
        # earlier asynchronous work and compilation. It is not a compute timer.
        frame = sys._getframe(3)
        while frame.f_back and frame.f_code.co_name in (
                '_device_data_leaves', '_sync_partition', '_retire', '_device_sync',
                '_checkpoint', '_commit', '_retire_partition'):
            frame = frame.f_back
        code = frame.f_code
        where = f'{os.path.basename(code.co_filename)}:{frame.f_lineno}:{code.co_name}'
        bucket = self.partition_timing[self.phase].setdefault("sync_multi", {})
        item = bucket.setdefault(where, [0, 0])
        item[0] += 1
        item[1] += sync_ns

    def tables(self, sequence, values):
        return self.rotary.readback(sequence, values)

    def begin_rotary(self, rotary, inv, width, hidden, sequences):
        from .pjrt_rotary import request_contract
        from tt_finetune.kernels.original_ordered_attention.selection import needs_kv_probe
        request = request_contract(self.selection, self.model_path, rotary, inv, width, hidden, sequences)
        if needs_kv_probe():
            from tt_finetune.kernels.original_ordered_attention.causal_owners import MAP
            request["kv_topology"] = digest(MAP)
        self.rotary.begin(request)

    def prepare_kv_topology(self, device, ready):
        """CPU-folded RoPE still needs a real KV routing receipt before the VJP."""
        from tt_finetune.kernels.original_ordered_attention.causal_owners import MAP
        from tt_finetune.kernels.original_ordered_attention.selection import needs_kv_probe

        if not needs_kv_probe():
            return
        # Use the existing verified startup component with zero table outputs.
        # Do not change the selected producer or consume a mock readback.
        selection = self.selection
        self.rotary.begin(dict(schema="TT_KV_TOPOLOGY_INITIALIZATION_V1", widths=[],
            source=selection["source_sha256"], data=selection["data_plan"],
            config=digest(Path(self.model_path) / "config.json"),
            compiler=selection["compiler_options"], runtime=selection["runtime_libraries"],
            attention=selection["ordered_attention"], kv_topology=digest(MAP)))
        self("rotary")
        self.finish_rotary(device, ready)

    def finish_rotary(self, device, ready):
        if "kv_topology" in self.rotary.request:
            from tt_finetune.kernels.original_ordered_attention.causal_owners import topology_rows
            from tt_finetune.kernels.original_ordered_attention.selection import bind_kv_probe
            # The actual producer runs in all walks. Only a verified physical
            # receipt can choose the packet owner. No mock words are consumed.
            rows = self.rotary.topology(topology_rows(device, ready))
            if rows is not None:
                bind_kv_probe(rows)
        self.rotary.finish()


def run_scope(main, context_path):
    import yaml
    from tt_finetune.runtime import worker_fences
    from tt_finetune.runtime.native_runtime_artifact import require_inherited_native_lease
    path = _resolve(dict(path=context_path, sha256=os.environ[CONTEXT+"_SHA"]))
    context = read(path)
    selection_path = _resolve(context["selection"])
    if selection_path != Path(os.environ["TT_FINETUNE_ORIGINAL_LAYERWISE_SELECTION"]):
        raise ValueError("Changed worker selection")
    selection = read(selection_path)
    require_inherited_native_lease(selection["lease_descriptors"], selection["lease_paths"])
    os.chdir(path.parent)
    events = _Events(context, selection)
    events.model_path = yaml.safe_load(Path(selection["config"]).read_text())["model_name"]
    with worker_fences.scope(events):
        events("start")
        try:
            main()
        except worker_fences.Collected:
            if events.rotary.component or events.rotary.request is not None and events.rotary.prefix:
                if not events.rotary.finished:
                    raise RuntimeError("Incomplete rotary initialization boundary")
            elif not events.dry:
                raise
        else:
            if events.dry or events.rotary.component:
                raise RuntimeError("Preparation attempted to publish training")
        gc.collect()
        import torch_xla
        torch_xla.sync(wait=True)
        events("drained")
        events("finish")
    _save(Path("PARTITION_TIMING.json"), dict(
        scope="wait_ns = mesh completion plus observer after XLA. sync_multi = [count, elapsed_ns] by caller",
        phases=events.partition_timing))
    _save(Path("DRAINED.json"), dict(context=digest(path), events=digest("pjrt.resources.jsonl"),
                                     hardware=not events.dry))

if __name__ == "__main__":
    phase, folder, reference, horizon = sys.argv[1:]
    job = Path(folder).resolve(strict=True)
    target = _resolve(json.loads(reference))
    bound = job / "bound"
    if phase in ("place", "place-rotary") and digest(target) in INTERVAL_PACKERS:
        folder = job / ("training-discovery" if phase == "place-rotary" else "discovery")
        _save(bound / "PROPOSED.json", propose(folder, target, COMPLETIONS, group_partitions=True))
    elif phase == "check" and target == bound / "PROPOSED.json":
        _save(job / "APPROVED.json", approve(read(target), bound, int(horizon)))
    else:
        raise ValueError("Invalid Layerwise analysis inputs")
