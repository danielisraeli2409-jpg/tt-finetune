"""Library-owned launch boundary for the existing Native execution engine.

Uses the existing shared-reset/exclusive-card flock protocol. Leases survive
controller exit in the real worker. There is no queue, service, model dispatch
or numerical implementation here. All preparation precedes device launch.
"""

from __future__ import annotations

from tt_finetune.runtime.native_portable_elf import pjrt_pin
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from tt_finetune.runtime.native_input_tape import digest


GIB = 1024 ** 3
HOST_COMPILER_MEMORY_DIAGNOSTIC = "TT_FINETUNE_DIAGNOSTIC_HOST_COMPILE_MEMORY"
HOST_COMPILER_EVENTS = "host-compiler-events.jsonl"


def sdk_library_directories(profile=None):
    """One SDK/HOST loader environment for existing preparation workers."""
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    source=NativeRuntimeSource.packaged()
    if profile is None:
        from tt_finetune_runtime import qualified_runtime
        installed=qualified_runtime()
        compatibility=installed.get('compat_library_directories',[])
    else:
        compatibility=profile.get('compat_library_directories',[])
    return [*map(str,compatibility),str(source.runtime_root/'lib64'),
            str(source.runtime_root.parent/'pjrt_plugin_tt.libs'),str(Path(sys.base_prefix)/'lib')]


def cache_root(args):
    return (Path(args.compile_cache_dir).expanduser() if args.compile_cache_dir
            else Path.home() / ".cache" / "tt-finetune")


def launch_profile(args):
    override = os.environ.get("TT_FINETUNE_NATIVE_RUNTIME_CONFIG")
    path = Path(override).expanduser() if override else cache_root(args) / "native/runtime.json"
    if not path.is_file():
        if override:
            return None  # Preserve an explicit profile; do not silently replace it.
        from tt_finetune.runtime.native_runtime_install import automatic_runtime_profile
        return automatic_runtime_profile(args)
    value = json.loads(path.read_text())
    from .deferred_sdk import verify_profile
    verify_profile(value)
    if value.get("schema") != "tt-finetune-native-launch-profile-v1":
        raise ValueError("Native runtime installation profile differs")
    value = {**value, "profile_path": str(path), "profile_sha256": digest(path)}
    return value


def compiler_limits(args, *, portable):
    """Only a standalone host build can proceed without device discovery.

    This returns lock and memory limits only. It cannot grant any card
    lease and is never used by numerical or device execution.
    """
    if (portable and not Path("/dev/tenstorrent").exists()
            and not os.environ.get("TT_FINETUNE_NATIVE_RUNTIME_CONFIG")
            and not (cache_root(args) / "native/runtime.json").exists()):
        from tt_finetune.runtime.native_lease_namespace import installation_state_root
        from tt_finetune.runtime.native_runtime_install import _private_directory

        state = _private_directory(installation_state_root(None) / "host-build-locks")
        return dict(lock_state=str(state), maximum_joint_host_gib=40, minimum_host_headroom_gib=10)
    return launch_profile(args)


def candidate_allowed(args):
    return (os.environ.get("TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE") == "1"
            or (launch_profile(args) or {}).get("allow_integration_candidates") is True)


def available_bytes():
    entries = {key: int(value.split()[0]) * 1024
               for key, value in (line.split(":", 1)
                                  for line in Path("/proc/meminfo").read_text().splitlines())}
    return entries["MemAvailable"]


def _busy(path):
    with Path(path).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def device_idle(device):
    # A brief external telemetry open can overlap a leased probe boundary.
    # Require the same completely idle endpoint before continuing.
    deadline = time.monotonic() + 5
    while True:
        checked = subprocess.run(["fuser", str(device)], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, check=False)
        if checked.returncode == 1 and not checked.stdout.strip() and not checked.stderr.strip():
            return
        if checked.returncode != 0:
            raise RuntimeError("Cannot establish Blackhole ownership: " + checked.stderr.strip())
        if time.monotonic() >= deadline:
            raise RuntimeError("Blackhole is already owned by another process: " + str(device))
        time.sleep(0.2)


def device_health(lane):
    """Read kernel metadata; never open a TT device or alter its state."""
    device = Path(lane["device"]).resolve(strict=True)
    if not device.is_char_device():
        raise RuntimeError("Blackhole device is not a character endpoint")
    node = Path("/sys/class/tenstorrent") / ("tenstorrent!" + device.name)
    pci = node.resolve(strict=True).parent.parent
    if pci.name != lane["bdf"]:
        raise RuntimeError("Blackhole PCI identity differs from the installation profile")
    if lane.get("stable_id"):
        if (Path("/dev/tenstorrent/by-id") / lane["stable_id"]).resolve(strict=True) != device:
            raise RuntimeError("Blackhole stable physical-card identity changed")
    expected = lane.get("minimum_link_width", 1)
    from tt_finetune.runtime.native_runtime_install import pci_link_metadata
    width, _ = pci_link_metadata(pci)
    if width < expected:
        raise RuntimeError("Blackhole PCI link width is below its recorded safe contract")
    for p in (pci / "hwmon").glob("*/temp*_input"):
        if int(p.read_text()) >= 85000:
            raise RuntimeError("Blackhole physical temperature guard")


@contextmanager
def card_lease(profile, *, retire_persistent=True):
    """Join the workstation's existing locks and aggregate HOST admission."""
    from tt_finetune.runtime.native_lease_namespace import validate_installed_profile_namespace
    validate_installed_profile_namespace(profile)
    if retire_persistent:
        from tt_finetune.runtime.native_persistent import retire_idle_native_services
        retire_idle_native_services(profile)
    state = Path(profile["lock_state"])
    state.mkdir(parents=True, exist_ok=True)
    budget = float(profile.get("host_budget_gib", 16))
    headroom = float(profile.get("minimum_host_headroom_gib", 10))
    maximum = float(profile.get("maximum_joint_host_gib", 40))
    if (not all(math.isfinite(v) for v in (budget, headroom, maximum))
            or not 0 < budget <= maximum or headroom < 10):
        raise ValueError("Native HOST admission cannot weaken the 10 GiB reserve")
    lanes = profile["devices"]
    if not lanes or len({v["index"] for v in lanes}) != len(lanes):
        raise ValueError("Native launch requires distinct physical device identities")
    with Path(profile["global_lock"]).open("a") as reset:
        fcntl.flock(reset, fcntl.LOCK_SH | fcntl.LOCK_NB)
        # Recheck under the actual guard: registration can complete between
        # initial profile inspection and acquisition of this reset lease.
        validate_installed_profile_namespace(profile)
        selected = card = None
        try:
            with (state / "host-admission.lock").open("a") as admission:
                fcntl.flock(admission, fcntl.LOCK_EX)
                claims = []
                busy_cards = set()
                for path in state.glob("card-*.lock"):
                    number = path.stem.removeprefix("card-")
                    if number.isdecimal() and _busy(path):
                        index = int(number)
                        record = json.loads((state / f"card-{index}-ram.json").read_text())
                        claims.append(record["host_budget_gib"])
                        busy_cards.add(index)
                build_lock = state / "native-host-build.lock"
                if build_lock.exists() and _busy(build_lock):
                    claims.append(16)
                for lane in lanes:
                    index = lane["index"]
                    if index in busy_cards:
                        continue
                    if selected is None and not (state / f"card-{index}-quarantine.json").exists():
                        selected = lane
                if selected is None:
                    raise RuntimeError("No idle healthy Blackhole; active ownership was preserved")
                if sum(claims) + budget > maximum or available_bytes() < (budget + headroom) * GIB:
                    raise RuntimeError("HOST RESOURCE LIMIT: Native worker admission needs "
                                       f"{budget:g} GiB plus {headroom:g} GiB headroom")
                index = selected["index"]
                card = (state / f"card-{index}.lock").open("a")
                fcntl.flock(card, fcntl.LOCK_EX | fcntl.LOCK_NB)
                device_health(selected)
                device_idle(selected["device"])
                (state / f"card-{index}-ram.json").write_text(json.dumps(dict(
                    pid=os.getpid(), host_budget_gib=budget, card_index=index)) + "\n")
            yield selected, (reset.fileno(), card.fileno()), (
                str(profile["global_lock"]), str(state / f"card-{selected['index']}.lock"))
        finally:
            # Do not unlock the shared open-file description inherited by a
            # child. Closing only this copy preserves that child's ownership.
            if card is not None:
                card.close()


@contextmanager
def host_graph_preparation(profile):
    """Give one compiler worker the shared HOST graph and linker working set."""
    state = Path(profile["lock_state"])
    headroom = max(10, profile.get("minimum_host_headroom_gib", 10))
    budget = profile.get("host_budget_gib", 16)
    started = time.monotonic()
    # The worker owns this lock, so a controller exit cannot admit another
    # graph while its compiler child is still live. Device execution never
    # holds it. The enclosing supervisor retains its independent RAM guard.
    with (state / "native-host-preparation.lock").open("a") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        available = available_bytes()
        if available < (budget + headroom) * GIB:
            raise RuntimeError(f"HOST RESOURCE LIMIT: graph preparation needs {budget:g} GiB "
                               f"plus {headroom:g} GiB headroom, {available / GIB:.2f} GiB available")
        yield time.monotonic() - started


def guarded_worker_environment(lane, profile, *, job):
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    source = NativeRuntimeSource.packaged()
    source.verify()
    plugin = source.runtime_root / "pjrt_plugin_tt.so"
    if digest(plugin) != pjrt_pin(source):
        raise RuntimeError("Qualified Native PJRT identity changed")
    for path, expected in profile.get("files", {}).items():
        if digest(path) != expected:
            raise RuntimeError("Installed Native runtime/toolchain changed: " + path)
    for path, expected in lane.get("files", {}).items():
        if digest(path) != expected:
            raise RuntimeError("Selected Native card runtime changed: " + path)
    resources = Path(__import__("tt_finetune").__file__).resolve().parent / "_resources/ttml"
    # PJRT uses std::filesystem::temp_directory_path() for its system
    # descriptor. A process sharing /tmp can unlink another card's live
    # descriptor on exit. Preserve a private, durable preparation directory.
    temporary=(Path(job)/'host-temp').resolve()
    temporary.mkdir(parents=True,exist_ok=True,mode=0o700)
    env = os.environ.copy()
    for key in ("TT_FINETUNE_NATIVE_WORKER_CONTEXT", "TT_METAL_VISIBLE_DEVICES", "LD_PRELOAD",
                'TT_FINETUNE_SOURCE_QUALIFIED_SDK_REPAIRS', HOST_COMPILER_MEMORY_DIAGNOSTIC):
        env.pop(key, None)
    env.update(
        TT_PJRT_PLUGIN_DIR=str(source.runtime_root),
        TT_METAL_HOME=lane["metal_root"], TT_METAL_RUNTIME_ROOT=lane["metal_root"],
        TT_METAL_KERNEL_PATH=str(resources), CPATH=str(resources),
        TT_VISIBLE_DEVICES=lane["bdf"], TT_FINETUNE_PHYSICAL_CARD_INDEX=str(lane["index"]),
        TT_METAL_CACHE=str(Path(lane["metal_cache"])),
        TT_METAL_LOGS_PATH=str(job / "metal-logs"),
        # -m otherwise prepends cwd before PYTHONPATH and may import another
        # checkout instead of this exact source/installed package authority.
        PYTHONSAFEPATH="1",
        PJRT_DEVICE="TT", TORCH_DEVICE_BACKEND_AUTOLOAD="0", USE_TORCH_XLA="0",
        TMPDIR=str(temporary),TMP=str(temporary),TEMP=str(temporary),
        # Pinned TT-Lang ignores TMPDIR when emitting C++ for TT-Metal.
        # Its worker namespace keeps compiler inputs that we adapt per process private.
        PYTEST_XDIST_WORKER=str(temporary / "ttl-generated"),
    )
    env["LD_LIBRARY_PATH"] = os.pathsep.join(sdk_library_directories(profile))
    # -m must resolve to this engine and its paired package.
    package_parent = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([package_parent, *(
        p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != package_parent)])
    return env


def worker_environment(binding, lane, profile, *, job):
    env = guarded_worker_environment(lane, profile, job=job)
    # The SDK's dashboard publisher rescans every registered program's CBs.
    # Direct allocator checks and the runtime's physical receipts stay active.
    env.setdefault("TT_METAL_SHM_TRACKING_DISABLED", "1")
    env["LD_PRELOAD"] = binding.manifest["runtime"]["path"]
    from tt_finetune.runtime.native_qualified_sdk_repairs import FIELD,configure_child_environment,descriptor_for_container
    automatic=binding.manifest.get(FIELD)
    if automatic is not None:configure_child_environment(env,automatic)
    expected_repair=descriptor_for_container(binding.manifest) or binding.manifest.get('request',{}).get('experimental_sdk_descriptor_repair')
    if env.get('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR') or expected_repair is not None:
        from tt_finetune.runtime.native_sdk_descriptor_repair import requested_identity,preload
        repair=requested_identity(env)
        if 'request'in binding.manifest and expected_repair is None:
            raise ValueError('SDK descriptor repair cannot be added to an unmodified Source binding')
        if expected_repair is not None and repair!=expected_repair:
            raise ValueError('Actual Native SDK repair differs from source-bound request')
        env['LD_PRELOAD']=preload(env['LD_PRELOAD'],repair)
    from .cq_progress_preload import diagnostic_preload
    env["LD_PRELOAD"], _ = diagnostic_preload(env["LD_PRELOAD"], binding.manifest["status"], env)
    from .training import DIRECT_BINDING_STATUS
    if binding.manifest["status"] == DIRECT_BINDING_STATUS:
        env.pop("TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE", None)
    if binding.manifest["status"] == "INTEGRATION_CANDIDATE":
        env["TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE"] = "1"
    return env


def _terminal_worker_recovery(job, returncode):
    if returncode < 0:
        return f"Native worker exited on signal {-returncode} without a device-close receipt"
    if returncode == 0:
        return None
    with (job / "runtime.log").open("rb") as log:
        for line in log:
            if b"TIMEOUT: device timeout, potential hang detected, the device is unrecoverable" in line:
                return "TT-Metal reported an unrecoverable device timeout"
            if (b"_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE" in line
                    or b'"device_close_failure_owners_quarantined":true' in line):
                return "Native runtime quarantined owners after an unproven device drain"
    return None


def _compiler_session_memory(session):
    """Sample the supervised compiler's Linux session, including its children."""
    memory_fields = {
        "VmRSS": "rss_bytes", "VmHWM": "peak_rss_bytes", "RssAnon": "anonymous_rss_bytes",
        "RssFile": "file_rss_bytes", "RssShmem": "shared_memory_rss_bytes",
    }
    processes = []
    session = str(session)
    for process in Path("/proc").glob("[0-9]*"):
        try:
            stat = (process / "stat").read_text()
            name, _, fields = stat.rpartition(") ")
            fields = fields.split()
            if fields[3] != session:
                continue
            row = dict(pid=int(process.name), parent_pid=int(fields[1]), process_group=int(fields[2]),
                       start_ticks=int(fields[19]), name=name.partition("(")[2])
            for line in (process / "status").read_text().splitlines():
                field, _, value = line.partition(":")
                if field in memory_fields:
                    row[memory_fields[field]] = int(value.split()[0]) * 1024
            processes.append(row)
        except (OSError, ValueError, IndexError):
            # Children can exit during a sample. No procfs data gates admission.
            continue
    return processes


def supervise(command, *, environment, descriptors, job, lane, profile, trace_host_compiler_memory=False):
    """Retain ownership through child/descendant completion, including failure."""
    if lane is None and descriptors:
        raise ValueError("HOST-only preparation cannot inherit device leases")
    if trace_host_compiler_memory and lane is not None:
        raise ValueError("Compiler memory diagnostics require HOST-only preparation")
    timeout = float(profile.get("timeout_seconds", 86400))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Native worker timeout must be positive")
    started = time.monotonic()
    event = None
    from tt_finetune.runtime.native_progress import NativeProgressReader,finish_progress_monitor
    from tt_finetune._terminal import current
    display = current()
    if display is not None:
        display.log = job / "runtime.log"
    progress=NativeProgressReader.for_job(job)
    if trace_host_compiler_memory:
        (job / HOST_COMPILER_EVENTS).touch(exist_ok=False)
    with ((job / "runtime.log").open("x") as log, (job / "host-memory.jsonl").open("x") as telemetry,
          ((job / "host-compiler-process-memory.jsonl").open("x")
           if trace_host_compiler_memory else nullcontext()) as compiler_memory):
        process = subprocess.Popen(command, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, pass_fds=descriptors,
                                   start_new_session=True)
        try:
            while process.poll() is None:
                available = available_bytes()
                sample = dict(elapsed=time.monotonic() - started, available_bytes=available)
                if compiler_memory is not None:
                    sample["monotonic_ns"] = time.monotonic_ns()
                telemetry.write(json.dumps(sample) + "\n")
                telemetry.flush()
                if available < max(10, profile.get("minimum_host_headroom_gib", 10)) * GIB:
                    raise RuntimeError("HOST RESOURCE LIMIT: actual headroom below 10 GiB")
                if time.monotonic() - started > timeout:
                    raise TimeoutError("Native training exceeded its supervised timeout")
                if compiler_memory is not None:
                    memory = _compiler_session_memory(process.pid)
                    compiler_memory.write(json.dumps(dict(**sample, session=process.pid, processes=memory)) + "\n")
                    compiler_memory.flush()
                if lane is not None:
                    device_health(lane)
                if progress is not None:progress.drain()
                if display is not None:
                    display.poll(job)
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException as error:
            event = type(error).__name__ + ": " + str(error)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    process.wait(timeout=5)
                    # Also terminate descendants which outlived the leader.
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    break
                except subprocess.TimeoutExpired:
                    continue
            raise
        finally:
            if process.poll() is None:
                process.wait()
            terminal_recovery = (
                _terminal_worker_recovery(job, process.returncode)
                if event is None and lane is not None else None
            )
            if terminal_recovery is not None:
                event = terminal_recovery
            record = dict(pid=process.pid, returncode=process.returncode,
                          elapsed_seconds=time.monotonic() - started, safety_event=event,
                          device=lane["device"] if lane is not None else None,
                          inherited_lease_descriptors=list(descriptors))
            with (job / "supervision.json").open("x") as stream:
                json.dump(record, stream, indent=2)
            if lane is not None:
                try:
                    device_idle(lane["device"])
                    device_health(lane)
                    if event is not None:
                        raise RuntimeError("Native worker interrupted before qualified completion")
                except BaseException as error:
                    quarantine = Path(profile["lock_state"]) / f"card-{lane['index']}-quarantine.json"
                    quarantine.write_text(json.dumps(dict(job=str(job), reason=str(error))) + "\n")
                    if event is None:
                        raise
            if terminal_recovery is not None:
                raise RuntimeError(terminal_recovery)
    finish_progress_monitor(progress,job,completed=process.returncode==0)
    if display is not None and process.returncode == 0:
        display.poll(job)
    return process.returncode


def launch_training(backend, *, binding, prepared_data, tokenizer, resume, stop_after,
                    inherited_lease=None, reserved_session=None, preparation=False, prepared_tape=None,
                    preparation_timing=None, observe_prelaunch_allocations=False, allow_memory_handoff=False,
                    allow_public_bf16_loss_handoff=False):
    from tt_finetune.native_public import _result, invocation_steps
    from tt_finetune.runtime.native_input_tape import write_input_tape

    profile = launch_profile(backend.args)
    if profile is None:
        raise RuntimeError("Native runtime installation is incomplete: launch profile is missing")
    if reserved_session is not None and (inherited_lease is not None or preparation
            or backend.args.runtime_mode != "persistent"):
        raise ValueError("Native session reservation requires persistent training without a compiler lease")
    program = binding.verify()
    training_only_smoke = False
    if getattr(backend, "_native_discarded_smoke", False) and "terminal_evaluation" in program:
        from .direct_evaluation import TERMINAL_CONTRACT

        training_only_smoke = program["terminal_evaluation"]["contract"] == TERMINAL_CONTRACT
        if training_only_smoke and (preparation or stop_after is None or backend.args.auto_smoke
                                    or (backend.args.runtime_mode != "isolated" and reserved_session is None)):
            raise ValueError("Discarded training smoke requires a fresh prefix in an owned Native runtime")
    if observe_prelaunch_allocations and (preparation or prepared_tape is not None
            or inherited_lease is None or stop_after is not None
            or backend.args.runtime_mode != "isolated"
            or backend.args.save_strategy != "none"
            or any(key in program for key in ("terminal_evaluation", "evaluation_schedule"))):
        raise ValueError("Native allocation observation needs an isolated Source-free training binding")
    if preparation_timing is not None:
        preparation_timing["launcher_binding_verified"] = time.monotonic_ns()
    from tt_finetune.runtime.native_resume import validate_resume
    resume_identity=validate_resume(binding.manifest.get("resume_identity"))
    if resume:
        if resume_identity is None or str(resume)!=resume_identity["checkpoint"]["path"]:
            raise ValueError("Native resume selection differs from the checkpoint-bound program")
    elif binding.manifest.get("initial_optimizer_step",0):
        raise ValueError("A resumed Native program requires its actual checkpoint selection")
    initial, maximum, steps = invocation_steps(backend, binding, stop_after, prepared_data)
    output = Path(backend.args.output_dir).expanduser().absolute()
    if resume and output.exists() and not preparation:
        output=output/"continuations"/("from-step-"+str(initial)+"-"+uuid.uuid4().hex)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / ("." + output.name + ".native.lock")
    with lock.open("a") as output_lock:
        fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError("Native output already exists; previous results were preserved: " + str(output))
        job = cache_root(backend.args) / "native/jobs" / uuid.uuid4().hex
        job.mkdir(parents=True, exist_ok=False)
        if (not preparation and getattr(backend.args, 'runtime_mode', 'isolated') == 'persistent'
                and any(key in program for key in ('original_head_loss_owned_region',
                                                    'original_head_loss_owned_regions'))):
            raise ValueError('Original literal head/loss regions must use their isolated Native worker')
        if prepared_tape is not None:
            if not preparation or stop_after is not None:
                raise ValueError('Captured probe inputs are only valid for discarded compilation verification')
            from tt_finetune.runtime.native_input_tape import NativeInputTape
            from tt_finetune.runtime.native_prepared_data import NativeDataContract
            checked=NativeInputTape(prepared_tape)
            contract=NativeDataContract.from_program(program,**binding.manifest['input_semantics'])
            from tt_finetune.runtime.native_source_schedule import discarded_probe_steps
            steps=discarded_probe_steps(binding,checked,preparation=preparation,
                resume=resume,stop_after=stop_after)
            maximum=initial+steps
            if checked.metadata['contract']!=contract.fingerprint:
                raise ValueError('Compilation probe tape differs from the actual numerical program')
            tape=prepared_tape
        else:
            from .original_ordinal_prelaunch import selection
            original_ordinal = None if preparation else selection(
                program, steps=steps, save_strategy=backend.args.save_strategy)
            if original_ordinal is not None:
                serialized_bytes = steps * sum(port["bytes"] for port in program["ports"])
                if available_bytes() < profile["minimum_host_headroom_gib"] * 1024**3:
                    raise RuntimeError("HOST headroom below the existing Native preparation guard")
                storage = os.statvfs(job)
                if storage.f_bavail * storage.f_frsize < serialized_bytes:
                    raise RuntimeError("Original ordinal input tape does not fit available storage")
            tape = write_input_tape(prepared_data, program, binding.manifest['input_semantics'],
                                    steps=steps, directory=job / 'inputs',state=resume_identity["prepared_data"] if resume_identity else None,
                                    original_ordinal=original_ordinal,
                                    checkpoint_policy=None if preparation else dict(
                                        strategy=backend.args.save_strategy,steps=backend.args.save_steps))
        if preparation_timing is not None:
            preparation_timing["launcher_inputs_prepared"] = time.monotonic_ns()
        evaluation_inputs=None
        if 'evaluation_schedule'in program:
            from tt_finetune.runtime.native_evaluation_schedule import bind_runtime_events
            program=bind_runtime_events(program,json.loads(Path(tape['path']).read_text()))
        if not training_only_smoke and ('terminal_evaluation'in program or 'evaluation_schedule'in program):
            if preparation:
                from tt_finetune.runtime.native_capture_tape import write_evaluation_capture_tape
                capture=Path(binding.manifest['compilation_capture']['source_result']['path']).parent
                document=write_evaluation_capture_tape(capture/'EVALUATION_BATCHES.pt',program,
                    binding.manifest['input_semantics'],directory=job/'evaluation-probe')
                path=job/'evaluation-inputs.json';path.write_text(json.dumps(document,indent=2)+'\n')
                evaluation_inputs=dict(path=str(path),sha256=digest(path))
            else:
                from tt_finetune.runtime.native_evaluation import write_prepared_evaluation_tape
                evaluation=getattr(backend,'prepared_evaluation',None)
                if evaluation is None:evaluation=getattr(backend,'_native_public_evaluation',None)
                if evaluation is None:raise ValueError('Native evaluation requires the caller\'s separate held-out dataset')
                evaluation_inputs=write_prepared_evaluation_tape(evaluation,program,
                    binding.manifest['input_semantics'],directory=job/'evaluation',max_batches=backend.args.max_eval_batches)
        # Release the decoded ownership tables while the worker is running.
        full_loss_workspace_admission = "original_public_logits_workspace_admission" in program
        discarded_training_prefix = (not preparation and getattr(backend, "_native_discarded_smoke", False)
            and not training_only_smoke and stop_after is not None and not resume
            and "terminal_evaluation" not in program and "evaluation_schedule" not in program)
        del program
        model = asdict(backend.model)
        model.pop("tokenizer", None)
        training = backend.args.to_dict()
        training["output_dir"]=str(output)
        if training["max_steps"] is None:
            # stop_after bounds this invocation, never the scheduler horizon.
            training["max_steps"] = invocation_steps(backend, binding, None, prepared_data)[1]
        if preparation:
            # Discarded compiler verification uses the existing isolated lease;
            # ordinary session/observation options belong to the real job.
            # Explicit Source diagnostic boundaries require the matching Native
            # audit even in discarded verification; they cannot be elided.
            source_audit = (bool(binding.manifest.get('compilation_capture', {}).get('first_gradient_observation'))
                            or binding.manifest.get('request', {}).get('source_observation_profile')
                            == 'EXPLICIT_FIRST_PRECLIP_SOURCE_BOUNDARY_V1')
            training.update(runtime_mode="isolated", auto_smoke=False,
                            audit_training_state=source_audit, profile_device_memory=False,
                            verbose=False)
        request = dict(binding=dict(path=str(binding.path), sha256=digest(binding.path)),
                       launch_profile=dict(path=profile["profile_path"], sha256=profile["profile_sha256"]),
                       model=model, tokenizer=None if tokenizer is None else dict(
                           name_or_path=tokenizer.name_or_path, revision=tokenizer.revision,
                           trust_remote_code=tokenizer.trust_remote_code, use_fast=tokenizer.use_fast),
                       args=training, inputs=tape, stop_after=stop_after,
                       resume=resume, output=str(output))
        if not preparation and getattr(backend.args,"runtime_mode","isolated")=="persistent":
            if inherited_lease is not None:
                raise ValueError("Persistent user training cannot inherit a compiler-probe lease")
            from tt_finetune.runtime.native_persistent import run_persistent_native
            request["context"]={}
            if resume:request["context"]["resume_checkpoint"]=resume
            if evaluation_inputs is not None:request["context"]["evaluation_inputs"]=evaluation_inputs
            if training_only_smoke:request["context"]["direct_training_only_smoke"] = True
            receipt=run_persistent_native(binding=binding,profile=profile,request=request,job=job,
                                          reserved_session=reserved_session)
            (job/"persistent-session.json").write_text(json.dumps(receipt,indent=2)+"\n")
            binding.verify()
        else:
            lease = card_lease(profile) if inherited_lease is None else nullcontext(inherited_lease)
            with lease as (lane, descriptors, paths):
                expected_paths = (str(profile["global_lock"]),
                                  str(Path(profile["lock_state"]) / f"card-{lane['index']}.lock"))
                if tuple(paths) != expected_paths:
                    raise ValueError("Native physical lane differs from its inherited ownership")
                if inherited_lease is not None:
                    from tt_finetune.runtime.native_runtime_artifact import require_inherited_native_lease
                    require_inherited_native_lease(descriptors, paths)
                request["context"] = dict(device=lane["device"], lease_descriptors=descriptors,
                                          lease_paths=paths, log_path=str(job / "runtime.log"),
                                          runtime_environment=dict(TT_METAL_HOME=lane["metal_root"],
                                                                   TT_METAL_RUNTIME_ROOT=lane["metal_root"]))
                if resume:request["context"]["resume_checkpoint"]=resume
                if evaluation_inputs is not None:request['context']['evaluation_inputs']=evaluation_inputs
                if training_only_smoke:request["context"]["direct_training_only_smoke"] = True
                if discarded_training_prefix:
                    # A discarded training prefix has its own complete input tape
                    # and no state transfer to a subsequent invocation.
                    request["context"]["discarded_smoke_steps"] = steps
                if prepared_tape is not None:
                    request['context']['discarded_preparation_updates']=steps
                if observe_prelaunch_allocations:
                    request["context"]["observe_prelaunch_allocations"] = True
                elif not preparation:
                    from tt_finetune._terminal import current
                    if (display := current()) is not None:
                        display.initial_step = initial
                        display.selection(binding.manifest["execution_scope"], maximum, lane=lane)
                        display.stage("Verifying placement and starting execution")
                from .deferred_sdk import worker_builds, controller_env, retire_declined_recording, recording_scope
                builds = worker_builds(profile, binding.manifest, request)
                (job / "RESOURCE_SCOPE.json").write_text(json.dumps(dict(
                    strategy=binding.manifest["execution_scope"],
                    planner="deferred_recording" if builds is not None else "original_runtime",
                    reason=recording_scope(profile, binding.manifest, request))) + "\n")
                for attempt in range(3):
                    env = worker_environment(binding, lane, profile, job=job)
                    if builds is not None:
                        if env["LD_PRELOAD"] != binding.manifest["runtime"]["path"]:
                            raise ValueError("Deferred SDK cannot drop an existing runtime interposer")
                        controller_env(env, builds, "physical", lane["metal_root"])
                        request["context"]["runtime_environment"] = {
                            k: env[k] for k in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT")}
                    request_path = job / "request.json"
                    request_path.write_text(json.dumps(request, indent=2) + "\n")
                    if builds is not None:
                        from .deferred_sdk import release_preparation_heap
                        release_preparation_heap()
                    if preparation_timing is not None:
                        preparation_timing["launcher_worker_submitted"] = time.monotonic_ns()
                    code = supervise([sys.executable, "-B", "-m", "tt_finetune.native_worker", str(request_path)],
                                     environment=env, descriptors=descriptors, job=job,
                                     lane=lane, profile=profile)
                    binding.verify()
                    if not code:
                        break
                    if builds is not None:
                        retire_declined_recording(request_path, output)
                    elif attempt < 2 and not preparation and not observe_prelaunch_allocations:
                        from .memory_policy import retire_full_memory_decline

                        if attempt == 0 and full_loss_workspace_admission:
                            retire_full_memory_decline(job=job, output=output, binding=binding,
                                                       lane=lane, data_plan=prepared_data.fingerprint,
                                                       loss_only=True)
                        if attempt == 0:
                            from .interval_workspace import prepare_observed_workspace_retry as prepare_retry
                        else:
                            # Only the recurrent command body can refine a recorded first-body reservation.
                            from .recorded_command_reservation import prepare as prepare_retry
                        from .original_optimizer_loader import original_scope
                        from .structural import pin, read

                        template = binding.manifest["template"]
                        if pin(template["path"]) != template:
                            raise ValueError("Workspace placement retry lost the verified Native template")
                        retained = output.with_name(output.name + ".workspace-prelaunch-" + job.name)
                        program = read(template["path"])
                        with original_scope(program.get("original_optimizer_resources")):
                            retry = prepare_retry(
                                program, template=template, job=job, output=output,
                                retained_output=retained, manifest=binding.manifest)
                            if retry is None and attempt == 1:
                                from .recording_retirement import prepare as extend_metadata_preparation

                                retry = extend_metadata_preparation(
                                    program, template=template, job=job, output=output,
                                    retained_output=retained, manifest=binding.manifest, extend_metadata=True)
                        # Only the pinned retry receipt crosses into the next worker.
                        del program
                        if retry is not None:
                            if retained.exists():
                                raise FileExistsError(f"Workspace prelaunch evidence exists: {retained}")
                            next_job = job.with_name(uuid.uuid4().hex)
                            next_job.mkdir()
                            output.rename(retained)
                            job = next_job
                            request["context"].update(log_path=str(job / "runtime.log"),
                                                      observed_workspace_retry=retry)
                            print("tt-finetune | retrying original workspace preparation for the observed arena", flush=True)
                            continue
                    if (builds is None and (allow_memory_handoff or allow_public_bf16_loss_handoff)
                            and not (resume or preparation or observe_prelaunch_allocations)):
                        from .memory_policy import retire_full_memory_decline

                        retire_full_memory_decline(job=job, output=output, binding=binding,
                                                   lane=lane, data_plan=prepared_data.fingerprint,
                                                   stock_public_loss_only=not allow_memory_handoff)
                    from tt_finetune.errors import classify_runtime_error
                    error_path = job / "error.json"
                    detail = (json.loads(error_path.read_text())["error"] if error_path.is_file()
                              else f"Native worker exited {code}; inspect {job / 'runtime.log'}")
                    failure = classify_runtime_error(detail)
                    if preparation:
                        log = job / "runtime.log"
                        failure.preparation_worker_log = dict(path=str(log), sha256=digest(log))
                    raise failure
        if observe_prelaunch_allocations:
            path = output / "execution" / "native_program_metrics.json"
            metrics = json.loads(path.read_text())
            if metrics["worker_status"] != "allocation_observed":
                raise ValueError("Native worker did not complete the requested allocation observation")
            return dict(observation=dict(path=str(path), sha256=digest(path)),
                        request=dict(path=str(request_path), sha256=digest(request_path)))
        metrics = json.loads((output / "training_metrics.json").read_text())
        display=job/'progress-display.json'
        displayed=json.loads(display.read_text()).get('displayed_events',0)if display.is_file()else 0
        return _result(backend, binding, metrics, initial=initial, maximum=maximum,
                       log_path=job / "runtime.log", write_reports=False,
                       show_progress=not preparation,show_training_progress=not preparation and not displayed,
                       result_output=output)


from .development_launch import worker_arguments
