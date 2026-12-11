"""Long-lived, single-card TT runtime service.

The service retains compiler/runtime caches while deliberately constructing a
fresh model, optimizer, dataset, RNG schedule, and trainer state for every job.
It is an execution host, not a training-state server.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import signal
import socket
import socketserver
import stat
import threading
import time
import traceback
from typing import Any

import yaml


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--info", type=Path, required=True)
    parser.add_argument("--native-session", type=Path)
    return parser.parse_args()


def _load_job_config(request: dict[str, Any]):
    from blacksmith.experiments.torch.qwen.configs import TrainingConfig

    raw = yaml.safe_load(
        Path(request["config"]).read_text(encoding="utf-8")
    )
    raw.update(request.get("config_overrides") or {})
    raw["project_dir"] = request["output_dir"]
    raw["wandb_project"] = Path(request["output_dir"]).name
    raw["wandb_run_name"] = Path(request["output_dir"]).name
    if request.get("max_steps") is not None:
        raw["max_steps"] = int(request["max_steps"])
    if request.get("no_eval", False):
        raw["do_eval"] = False
        raw["run_final_validation"] = False
        raw["eval_files"] = []
    resume = request.get("resume_from_checkpoint")
    if resume:
        raw["resume_from_checkpoint"] = True
        if resume is True or resume == "last":
            raw["resume_option"] = "last"
        else:
            raw["resume_option"] = "path"
            raw["checkpoint_path"] = str(resume)
    raw["measure_e2e_time"] = True
    return TrainingConfig(**raw)


def _allocation_log_cursor(path=Path('/proc/self/fd/2')):
    """Record only this process's regular native log, before its owned job."""
    try:
        value=path.stat()
        if not stat.S_ISREG(value.st_mode):return None
        return path,value.st_dev,value.st_ino,value.st_size
    except OSError:return None


def _allocation_failure_from_log(cursor,*,phase='UNKNOWN'):
    """Bounded scan of newly appended bytes; never attribute an old failure."""
    if cursor is None:return None
    from .runtime.physical_memory_policy import device_oom_details
    path,dev,inode,offset=cursor
    try:
        with path.open('rb') as stream:
            current=os.fstat(stream.fileno())
            if (current.st_dev,current.st_ino)!=(dev,inode) or current.st_size<offset:return None
            end=current.st_size;stream.seek(offset);tail=b''
            while stream.tell()<end:
                data=stream.read(min(65536,end-stream.tell()))
                if not data:break
                tail=(tail+data)[-131072:]
                failure=device_oom_details(tail.decode('utf-8',errors='replace'),phase=phase)
                if failure is not None:return failure
    except OSError:return None
    return None


class RuntimeState:
    def __init__(
        self,
        fingerprint: str,
        info_path: Path,
        socket_path: Path,
    ):
        self.fingerprint = fingerprint
        self.info_path = info_path
        self.socket_path = socket_path
        self.started_at = time.time()
        self.jobs_started = 0
        self.jobs_completed = 0
        self.cache_keys: set[str] = set()
        self.active_job: str | None = None
        self.retired_allocation_failure: dict | None = None
        self._write_info()

    def _write_info(self) -> None:
        self.info_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 2,
            "pid": os.getpid(),
            "socket_path": str(self.socket_path),
            "fingerprint": self.fingerprint,
            "started_at_unix": self.started_at,
            "jobs_started": self.jobs_started,
            "jobs_completed": self.jobs_completed,
            "cache_keys": sorted(self.cache_keys),
            "active_job": self.active_job,
            "training_state_retained": False,
            "runtime_usable": self.retired_allocation_failure is None and not getattr(self,"retired_native_error",None),
            "retired_allocation_failure": self.retired_allocation_failure,
        }
        payload.update(self._info_extra())
        temporary = self.info_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(self.info_path)

    def _info_extra(self):
        return {}

    def status(self) -> dict[str, Any]:
        return json.loads(self.info_path.read_text(encoding="utf-8"))

    def run_job(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.retired_allocation_failure is not None:
            raise RuntimeError("persistent runtime retired after actual allocation OOM; start a fresh owned process")
        from .worker import run

        if request.get("engine_fingerprint") != self.fingerprint:
            raise RuntimeError(
                "persistent runtime source fingerprint mismatch"
            )
        job_id = str(request["job_id"])
        cache_key = str(request["cache_key"])
        cache_status = "hit" if cache_key in self.cache_keys else "miss"
        self.jobs_started += 1
        self.active_job = job_id
        self._write_info()
        output = Path(request["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        log_path = output / "persistent_runtime.log"
        started = time.perf_counter()
        allocation_log_cursor=_allocation_log_cursor()
        try:
            config = _load_job_config(request)
            run_options = dict(request.get("run_options") or {})
            if run_options.get("xla_cache") is not None:
                run_options["xla_cache"] = Path(run_options["xla_cache"])
            run_options["service_context"] = {
                "job_id": job_id,
                "cache_key": cache_key,
                "cache_status": cache_status,
                "service_pid": os.getpid(),
                "service_started_at_unix": self.started_at,
                "fresh_training_state": True,
                "prior_jobs_completed": self.jobs_completed,
            }
            with log_path.open("w", encoding="utf-8") as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    metrics = run(config, **run_options)
            self.cache_keys.add(cache_key)
            self.jobs_completed += 1
            return {
                "status": "completed",
                "job_id": job_id,
                "cache_key": cache_key,
                "cache_status": cache_status,
                "service_pid": os.getpid(),
                "service_elapsed_seconds": time.perf_counter() - started,
                "metrics_path": str(output / "training_metrics.json"),
                "global_steps": metrics.get("global_steps"),
            }
        except Exception as error:
            from .runtime.physical_memory_policy import device_oom_details
            failure=getattr(error,"allocation_details",None) or device_oom_details(error)
            if failure is None:
                phase='UNKNOWN'
                try:
                    metrics=json.loads((output/'training_metrics.json').read_text())
                    phase=(metrics.get('physical_memory_admission_policy') or {}).get('current_allocation_phase','UNKNOWN')
                except (OSError,ValueError):pass
                failure=_allocation_failure_from_log(allocation_log_cursor,phase=phase)
            if failure is not None:
                self.retired_allocation_failure=failure
                self.cache_keys.clear()
            raise
        finally:
            # Every reference to job-owned model/optimizer/RNG/data state is
            # local to worker.run.  Collection here is explicit; executable
            # caches remain process-owned inside torch/torch-xla.
            self.active_job = None
            gc.collect()
            self._write_info()



class NativeRuntimeState(RuntimeState):
    """Existing service transport with the unchanged Native numerical handler."""
    def __init__(self,fingerprint,info_path,socket_path,startup,executor=None):
        self.startup=startup
        self.executor=executor
        self.retired_native_error=None
        self._verify_session(fingerprint)
        super().__init__(fingerprint,info_path,socket_path)

    def _verify_session(self,fingerprint):
        from .runtime.native_runtime_artifact import require_inherited_native_lease
        from .runtime.native_input_tape import digest
        from .runtime.native_compiler import source_fingerprint
        startup=self.startup
        if startup.get('schema')!='NATIVE_PROCESS_SESSION_V1' or startup['identity']['fingerprint']!=fingerprint:
            raise ValueError('Native service startup identity differs')
        require_inherited_native_lease(startup['lease_descriptors'],startup['lease_paths'])
        if digest(startup['profile']['path'])!=startup['profile']['sha256']:
            raise ValueError('Native service installation profile changed')
        if source_fingerprint()!=startup['identity']['document']['source_fingerprint']:
            raise ValueError('Native service Python/source identity changed')
        if any(os.environ.get(key)!=value for key,value in startup['required_environment'].items()):
            raise ValueError('Native session selected runtime environment differs')

    def _info_extra(self):
        return dict(executor='native_worker.run',
            process_lifetime_lease_descriptors=self.startup['lease_descriptors'],
            process_lifetime_lease_paths=self.startup['lease_paths'],
            host_budget_gib=self.startup['host_budget_gib'],
            prepared_executable_reuse_proven=False,
            training_state_retained=False,retired_native_error=self.retired_native_error)

    def interrupted(self,reason='Native owning client disappeared before qualified completion'):
        from .runtime.native_persistent import _atomic
        _atomic(Path(self.startup['quarantine_path']),dict(
            job=self.active_job,session_pid=os.getpid(),
            reason=reason))

    def preparation_lease(self, request, connection):
        from array import array

        from .runtime.native_launch import _busy, device_health, device_idle

        if self.active_job is not None or self.retired_allocation_failure is not None or self.retired_native_error:
            raise RuntimeError('Native preparation requires an idle usable session')
        self._verify_session(request['engine_fingerprint'])
        lane = self.startup['lane']
        profile = json.loads(Path(self.startup['profile']['path']).read_text())
        lock = Path(profile['lock_state']) / 'native-services' / f"card-{lane['index']}" / 'submit.lock'
        if not lock.is_file() or not _busy(lock):
            raise RuntimeError('Native preparation requires the active session submission reservation')
        device_health(lane)
        device_idle(lane['device'])
        self.active_job = str(request['job_id'])
        self._write_info()
        try:
            descriptors = array('i', self.startup['lease_descriptors'])
            connection.settimeout(float(profile.get('timeout_seconds', 86400)))
            if connection.sendmsg([b'\x01'], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, descriptors)]) != 1:
                raise RuntimeError('Native preparation did not transfer its ownership descriptors')
            if connection.recv(1) != b'\x02':
                raise RuntimeError('Native preparation owner disconnected before releasing its lease')
            device_idle(lane['device'])
            device_health(lane)
            return {'status': 'preparation_released'}
        except BaseException as error:
            self.retired_native_error = str(error)
            self.interrupted(str(error))
            raise
        finally:
            self.active_job = None
            self._write_info()

    def _release_device_context(self, binding, output):
        import ctypes

        from .runtime.native_input_tape import digest
        from .runtime.native_launch import device_health, device_idle

        metrics = json.loads((Path(output) / 'training_metrics.json').read_text())
        if metrics.get('device_closed') is not True:
            raise RuntimeError('Native session needs a completed device close before releasing the SDK context')
        runtime = binding['runtime']
        if digest(runtime['path']) != runtime['sha256']:
            raise ValueError('Native session runtime changed before SDK release')
        handle = ctypes.CDLL(runtime['path'], mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        release = handle.tt_native_release_sdk_ownership
        release.argtypes = []
        release.restype = ctypes.c_char_p
        error = release()
        if error is not None:
            raise RuntimeError('Native SDK context could not release ownership: ' + error.decode(errors='replace'))
        lane = self.startup['lane']
        device_idle(lane['device'])
        device_health(lane)

    def run_job(self,request):
        if self.retired_allocation_failure is not None or self.retired_native_error:
            raise RuntimeError('Native process is retired; a fresh owned session is required')
        if request.get('engine_fingerprint')!=self.fingerprint:
            raise RuntimeError('persistent Native runtime/source fingerprint mismatch')
        self._verify_session(self.fingerprint)
        from .runtime.native_input_tape import digest
        path=Path(request['request_path'])
        if digest(path)!=request.get('request_sha256'):
            raise ValueError('Native per-job request changed')
        actual=json.loads(path.read_text())
        context=actual['context']
        if (context['lease_descriptors']!=self.startup['lease_descriptors']
                or context['lease_paths']!=self.startup['lease_paths']
                or context['device']!=self.startup['lane']['device']
                or actual['launch_profile']!=self.startup['profile']):
            raise ValueError('Native job differs from its full-session ownership')
        binding=json.loads(Path(actual['binding']['path']).read_text())
        if binding['runtime']!=self.startup['identity']['document']['runtime']:
            raise ValueError('Native job cannot replace the loaded runtime')
        self.active_job=str(request['job_id']);self.jobs_started+=1;self._write_info()
        started=time.perf_counter();saved=[];allocation_log_cursor=None
        log_path=path.parent/'runtime.log'
        try:
            # Native C++ writes to the real file descriptors, not sys.stderr.
            # Route each job separately without changing numerical execution.
            with log_path.open('x') as log:
                for descriptor in (1,2):
                    saved.append((descriptor,os.dup(descriptor)))
                    os.dup2(log.fileno(),descriptor)
                allocation_log_cursor=_allocation_log_cursor()
                with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    if self.executor is None:
                        from .native_worker import run
                    else:
                        run=self.executor
                    run(path)
                    if self.executor is None:
                        self._release_device_context(binding, actual['output'])
            self.jobs_completed+=1
            return dict(status='completed',job_id=self.active_job,service_pid=os.getpid(),
                service_elapsed_seconds=time.perf_counter()-started,
                metrics_path=str(Path(actual['output'])/'training_metrics.json'),
                fresh_training_state=True,prepared_executable_reuse_proven=False,
                sdk_ownership_released=self.executor is None)
        except BaseException as error:
            from .runtime.physical_memory_policy import device_oom_details
            self.retired_allocation_failure=(getattr(error,'allocation_details',None) or device_oom_details(error)
                or _allocation_failure_from_log(allocation_log_cursor))
            self.retired_native_error=type(error).__name__+': '+str(error)
            raise
        finally:
            for descriptor,original in saved:
                os.dup2(original,descriptor);os.close(original)
            os.environ.pop('TT_FINETUNE_NATIVE_WORKER_CONTEXT',None)
            self.active_job=None
            gc.collect();self._write_info()


def _watch_native_headroom(state,stopped):
    startup=state.startup
    from .runtime.native_launch import available_bytes,GIB
    minimum=max(10,startup['minimum_host_headroom_gib'])*GIB
    while not stopped.wait(.5):
        if available_bytes()<minimum:
            if state.active_job:state.interrupted('Native active session lost its 10 GiB HOST reserve')
            os.kill(os.getpid(),signal.SIGTERM)
            return

def _client_connection_is_open(connection: socket.socket) -> bool:
    """Return whether the request owner still holds its service connection."""

    try:
        pending = connection.recv(
            1, socket.MSG_PEEK | socket.MSG_DONTWAIT
        )
    except BlockingIOError:
        return True
    except OSError:
        return False
    return bool(pending)


def _watch_training_client(
    connection: socket.socket,
    stopped: threading.Event,
    *,
    interval_seconds: float = 0.5,
    on_disconnect=None,
) -> None:
    """Terminate an orphaned service instead of continuing an ownerless job.

    The service deliberately owns compiler state but not training state.  If
    the client supervising a training request disappears, continuing to use
    the card cannot produce a response and can block every subsequent user
    request.  Process termination is the only generally safe cancellation
    boundary available while PJRT execution is synchronous.
    """

    while not stopped.wait(interval_seconds):
        if not _client_connection_is_open(connection):
            if on_disconnect is not None:on_disconnect()
            os.kill(os.getpid(), signal.SIGTERM)
            return


class RequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        lease_stopped: threading.Event | None = None
        lease_watcher: threading.Thread | None = None
        state = None
        try:
            request = json.loads(self.rfile.readline())
            action = request.get("action", "train")
            state: RuntimeState = self.server.runtime_state  # type: ignore[attr-defined]
            if isinstance(state,NativeRuntimeState):
                import struct
                _,uid,_=struct.unpack('3i',self.connection.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                if uid!=os.getuid():
                    raise PermissionError('Native service requires the same user identity')
            if action == "status":
                response = {"status": "ready", **state.status()}
            elif action == "native_preparation_lease" and isinstance(state, NativeRuntimeState):
                response = state.preparation_lease(request, self.connection)
            elif action == "train":
                lease_stopped = threading.Event()
                lease_watcher = threading.Thread(
                    target=_watch_training_client,
                    args=(self.connection, lease_stopped),
                    kwargs=dict(on_disconnect=getattr(state,"interrupted",None)),
                    name="tt-finetune-client-lease",
                    daemon=True,
                )
                lease_watcher.start()
                try:
                    response = state.run_job(request)
                finally:
                    lease_stopped.set()
                    lease_watcher.join(timeout=2.0)
            else:
                raise ValueError(f"unsupported service action: {action!r}")
        except Exception as error:
            response = {
                "status": "failed",
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        if state is not None and (state.retired_allocation_failure is not None or getattr(state,'retired_native_error',None)):
            response["device_allocation_failure"]=state.retired_allocation_failure
            response["runtime_usable"]=False
        try:
            self.wfile.write((json.dumps(response) + "\n").encode("utf-8"))
            self.wfile.flush()
        finally:
            if state is not None and (state.retired_allocation_failure is not None or getattr(state,'retired_native_error',None)):
                # The server is serial. Refuse further device work immediately;
                # use shutdown's required separate thread after response flush.
                threading.Thread(target=self.server.shutdown,
                    name="tt-finetune-retire-after-device-oom",daemon=True).start()


class UnixRuntimeServer(socketserver.UnixStreamServer):
    allow_reuse_address = True


def main() -> None:
    arguments = _arguments()
    arguments.socket.parent.mkdir(parents=True, exist_ok=True)
    arguments.info.parent.mkdir(parents=True, exist_ok=True)
    arguments.socket.unlink(missing_ok=True)
    stopped=threading.Event()
    if arguments.native_session:
        startup=json.loads(arguments.native_session.read_text())
        state=NativeRuntimeState(arguments.fingerprint,arguments.info,arguments.socket,startup)
        threading.Thread(target=_watch_native_headroom,args=(state,stopped),
            daemon=True,name='tt-finetune-native-host-headroom').start()
    else:
        state=RuntimeState(arguments.fingerprint,arguments.info,arguments.socket)
    with UnixRuntimeServer(str(arguments.socket), RequestHandler) as server:
        server.runtime_state = state  # type: ignore[attr-defined]
        os.chmod(arguments.socket, 0o600)
        try:
            server.serve_forever(poll_interval=0.25)
        finally:
            stopped.set()


if __name__ == "__main__":
    main()
