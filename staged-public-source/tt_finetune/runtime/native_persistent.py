"""Session ownership for the existing Native worker inside runtime_service.

No numerical operations, device tensors, prepared workspaces or training state
are cached here. The child retains the original reset/card flock descriptors
and aggregate HOST claim until the entire process exits. Closing a job socket
does not release device ownership. There is no queue: busy sessions stay busy.
"""
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid


def _hash(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def process_token(pid):
    try:
        values = Path(f'/proc/{int(pid)}/stat').read_text().rpartition(')')[2].split()
        return None if values[0] == 'Z' else values[19]
    except (OSError, ValueError, IndexError):
        return None


def _atomic(path, value):
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def _root(profile):
    root = Path(profile['lock_state'])/'native-services'
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise RuntimeError('Native session registry must be private to its user')
    return root


@contextmanager
def _lock(path, *, nonblocking=False):
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield


def session_identity(binding, profile, lane):
    from .native_compiler import source_fingerprint
    from .native_runtime_artifact import NativeRuntimeSource
    source = NativeRuntimeSource.packaged()
    verified = source.verify()
    document = dict(schema='NATIVE_PROCESS_SESSION_IDENTITY_V1',
        source_fingerprint=source_fingerprint(), runtime=binding.manifest['runtime'],
        runtime_source=verified, python=dict(executable=str(Path(sys.executable).resolve()),
            version=sys.version, base_prefix=str(Path(sys.base_prefix).resolve())),
        launch_profile=dict(path=profile['profile_path'], sha256=profile['profile_sha256']),
        device=lane, lease_namespace=dict(global_lock=profile['global_lock'], lock_state=profile['lock_state']))
    from .native_qualified_sdk_repairs import runtime_compatibility
    repair=runtime_compatibility(binding.manifest)
    if repair is not None:document['SDK_descriptor_repair']=repair
    return dict(fingerprint=_hash(document), document=document)


def _record(directory):
    try:
        value = json.loads((directory/'current.json').read_text())
        if process_token(value['pid']) != value['process_token']:
            return None
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _info(record):
    try:
        value = json.loads(Path(record['info']).read_text())
        if (value['pid'] != record['pid'] or value['fingerprint'] != record['fingerprint']
                or value.get('executor') != 'native_worker.run'):
            raise ValueError('Native session identity differs from registry')
        return value
    except (OSError, KeyError) as error:
        raise RuntimeError('Cannot establish Native session ownership') from error


def _retire(record, profile, *, owned_job=None, interrupted=False):
    """Called only under the session's submission lock; never kill a peer job."""
    info = _info(record)
    if info.get('active_job') and info['active_job'] != owned_job:
        raise RuntimeError('Native session is busy; its existing owner was preserved')
    pid = record['pid']
    current=process_token(pid)
    if current is not None and current!=record['process_token']:
        raise RuntimeError('Native session PID was reused; no signal was sent')
    owned_live=current==record['process_token']
    if owned_live:
        if os.getpgid(pid)!=pid:
            raise RuntimeError('Native session no longer owns its recorded process group')
        os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic()+15
    while process_token(pid) == record['process_token'] and time.monotonic() < deadline:
        time.sleep(.05)
    if process_token(pid) == record['process_token']:
        os.killpg(pid, signal.SIGKILL)
        deadline = time.monotonic()+5
        while process_token(pid) == record['process_token'] and time.monotonic() < deadline:
            time.sleep(.05)
    if process_token(pid) == record['process_token']:
        raise RuntimeError('Native service did not retire; its ownership remains held')
    # Like isolated supervision, retire descendants of the process we just
    # verified. Never signal a replacement process that reused this PID.
    if owned_live and process_token(pid) in (None,record['process_token']):
        try:
            os.killpg(pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    from .native_launch import device_idle, device_health
    try:
        device_idle(record['lane']['device']); device_health(record['lane'])
    except BaseException as error:
        quarantine = Path(profile['lock_state'])/f"card-{record['lane']['index']}-quarantine.json"
        _atomic(quarantine, dict(session=record, reason=str(error)))
        raise
    if interrupted:
        _atomic(Path(profile['lock_state'])/f"card-{record['lane']['index']}-quarantine.json",
            dict(session=record,job=owned_job,reason='Native active request interrupted before qualified completion'))
    # Only this exact owned socket is removed after actual process retirement.
    Path(record['socket']).unlink(missing_ok=True)


def retire_idle_native_services(profile):
    """Safe idle boundary before cold Source preparation or isolated work.

    A nonblocking submission lock protects the idle check through retirement.
    Another client's active service is skipped, never interrupted or queued.
    """
    root = _root(profile)
    with _lock(root/'registry.lock'):
        for lane in profile['devices']:
            directory = root/f"card-{lane['index']}"
            if not directory.is_dir():
                continue
            try:
                with _lock(directory/'submit.lock', nonblocking=True):
                    record = _record(directory)
                    if record is not None:
                        if _info(record).get('active_job'):
                            continue
                        _retire(record, profile)
                        (directory/'current.json').unlink(missing_ok=True)
            except BlockingIOError:
                continue


def _start(binding, profile, lane, directory, identity):
    from .native_launch import card_lease, worker_environment, device_idle, device_health
    from ..service_client import request
    session = directory/'sessions'/uuid.uuid4().hex
    session.mkdir(parents=True, mode=0o700)
    socket_path = Path('/tmp')/f'ttf-native-{os.getuid()}-{uuid.uuid4().hex[:24]}.sock'
    if socket_path.exists():
        raise RuntimeError('Unexpected existing Native session socket')
    info = session/'info.json'
    with card_lease({**profile, 'devices':[lane]}, retire_persistent=False) as (selected, descriptors, paths):
        startup = dict(schema='NATIVE_PROCESS_SESSION_V1', identity=identity, lane=selected,
            profile=dict(path=profile['profile_path'], sha256=profile['profile_sha256']),
            lease_descriptors=descriptors, lease_paths=paths,
            required_environment=dict(TT_METAL_HOME=lane['metal_root'], TT_METAL_RUNTIME_ROOT=lane['metal_root']),
            quarantine_path=str(Path(profile['lock_state'])/f"card-{lane['index']}-quarantine.json"),
            host_budget_gib=profile.get('host_budget_gib',16),
            minimum_host_headroom_gib=max(10,profile.get('minimum_host_headroom_gib',10)))
        startup_path=session/'startup.json'; _atomic(startup_path,startup)
        env = worker_environment(binding, selected, profile, job=session)
        log = (session/'runtime.log').open('x')
        try:
            process = subprocess.Popen([sys.executable, '-B', '-m', 'tt_finetune.runtime_service',
                '--socket',str(socket_path),'--fingerprint',identity['fingerprint'],'--info',str(info),
                '--native-session',str(startup_path)], env=env, stdout=log, stderr=subprocess.STDOUT,
                pass_fds=descriptors, start_new_session=True)
        finally:
            log.close()
        token = process_token(process.pid)
        record = dict(pid=process.pid,process_token=token,socket=str(socket_path),info=str(info),
            fingerprint=identity['fingerprint'],lane=selected,lease_descriptors=descriptors,
            lease_paths=paths,session=str(session))
        deadline=time.monotonic()+30
        try:
            while time.monotonic()<deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'Native session exited during startup: {session}/runtime.log')
                if socket_path.exists():
                    status=request(socket_path,dict(action='status'),timeout_seconds=.5)
                    if status.get('fingerprint')==identity['fingerprint'] and status.get('runtime_usable'):
                        _atomic(directory/'current.json',record)
                        _atomic(Path(profile['lock_state'])/f"card-{lane['index']}-ram.json",
                            dict(pid=process.pid,host_budget_gib=profile.get('host_budget_gib',16),card_index=lane['index']))
                        return record
                time.sleep(.05)
            raise TimeoutError('Native session did not become ready')
        except BaseException:
            process.terminate()
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=5)
            try:
                device_idle(selected['device']); device_health(selected)
            except BaseException as error:
                _atomic(Path(profile['lock_state'])/f"card-{lane['index']}-quarantine.json",
                    dict(session=str(session),reason=str(error)))
                raise
            socket_path.unlink(missing_ok=True)
            raise
    # Parent closes only its inherited-descriptor copies. Child keeps locks.


@contextmanager
def _session(binding, profile):
    root = _root(profile)
    selected_lock = None
    try:
        with _lock(root/'registry.lock'):
            for lane in profile['devices']:
                directory=root/f"card-{lane['index']}"; directory.mkdir(exist_ok=True,mode=0o700)
                stream=(directory/'submit.lock').open('a')
                try: fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    stream.close();continue
                try:
                    identity=session_identity(binding,profile,lane)
                    record=_record(directory)
                    if record is not None:
                        status=_info(record)
                        if status.get('active_job'):
                            stream.close();continue
                        if record['fingerprint']!=identity['fingerprint'] or not status.get('runtime_usable'):
                            _retire(record,profile);record=None
                    if record is None:
                        try: record=_start(binding,profile,lane,directory,identity)
                        except RuntimeError as error:
                            if str(error).startswith('No idle healthy Blackhole'):
                                stream.close();continue
                            raise
                    selected_lock=stream
                    break
                except BaseException:
                    stream.close();raise
            else:
                raise RuntimeError('No idle compatible Native session/card; busy owners were preserved')
        yield record
    finally:
        if selected_lock is not None: selected_lock.close()


@contextmanager
def borrow_preparation_lease(record, *, job):
    """Borrow the same open file descriptions while the session owns submission."""
    from array import array
    import socket

    from .native_runtime_artifact import require_inherited_native_lease

    descriptors = array('i')
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(30)
        connection.connect(record['socket'])
        connection.sendall((json.dumps(dict(action='native_preparation_lease',
            job_id=job.name, engine_fingerprint=record['fingerprint'])) + '\n').encode())
        data, control, flags, _ = connection.recvmsg(
            1, socket.CMSG_SPACE(2 * descriptors.itemsize), socket.MSG_CMSG_CLOEXEC,
        )
        for level, kind, value in control:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                descriptors.frombytes(value[:len(value) - len(value) % descriptors.itemsize])
        try:
            if data != b'\x01':
                with connection.makefile('rb') as response:
                    reason = json.loads(data + response.readline())
                raise RuntimeError(reason['error'])
            if flags & socket.MSG_CTRUNC or len(descriptors) != 2:
                raise RuntimeError('Native preparation lease did not transfer its two ownership descriptors')
            paths = tuple(record['lease_paths'])
            require_inherited_native_lease(descriptors, paths)
            yield record['lane'], tuple(descriptors), paths
        finally:
            for descriptor in descriptors:
                os.close(descriptor)
            if data == b'\x01':
                connection.sendall(b'\x02')
                with connection.makefile('rb') as response:
                    completed = json.loads(response.readline())
                if completed.get('status') != 'preparation_released':
                    raise RuntimeError(completed.get('error', 'Native preparation lease did not complete safely'))


def run_persistent_native(*,binding,profile,request,job,reserved_session=None):
    """Submit a fresh immutable request to one serial, fully owned process."""
    from ..service_client import request as service_request
    from .native_launch import available_bytes, device_health, GIB
    owner = _session(binding, profile) if reserved_session is None else nullcontext(reserved_session)
    with owner as record:
        if reserved_session is not None and (process_token(record['pid']) != record['process_token']
                or session_identity(binding, profile, record['lane'])['fingerprint'] != record['fingerprint']):
            raise RuntimeError('Native training differs from the session reserved for its preparation')
        request['context'].update(device=record['lane']['device'],
            lease_descriptors=record['lease_descriptors'],lease_paths=record['lease_paths'],
            log_path=str(job/'runtime.log'),runtime_environment=dict(
                TT_METAL_HOME=record['lane']['metal_root'],TT_METAL_RUNTIME_ROOT=record['lane']['metal_root']))
        request_path=job/'request.json';_atomic(request_path,request)
        timeout=float(profile.get('timeout_seconds',86400))
        if not math.isfinite(timeout) or timeout<=0:
            raise ValueError('Native service timeout must be positive and finite')
        payload=dict(action='train',job_id=job.name,engine_fingerprint=record['fingerprint'],
            cache_key=request['binding']['sha256'],request_path=str(request_path),
            request_sha256=hashlib.sha256(request_path.read_bytes()).hexdigest())
        from .native_progress import NativeProgressReader,finish_progress_monitor
        progress=NativeProgressReader.for_job(job)
        def monitor():
            if available_bytes()<max(10,profile.get('minimum_host_headroom_gib',10))*GIB:
                raise RuntimeError('HOST RESOURCE LIMIT: Native session lost its 10 GiB reserve')
            device_health(record['lane'])
            if progress is not None:progress.drain()
            if process_token(record['pid'])!=record['process_token']:
                raise RuntimeError('Native session exited before its owned job completed')
        try:
            response=service_request(record['socket'],payload,
                timeout_seconds=timeout,monitor=monitor)
            finish_progress_monitor(progress,job,completed=response.get('status')=='completed')
        except BaseException:
            _retire(record,profile,owned_job=job.name,interrupted=True)
            raise
        _atomic(job/'persistent-response.json',response)
        if response.get('status')!='completed':
            _retire(record,profile,owned_job=job.name)
            from ..errors import classify_runtime_error,TTOutOfMemoryError
            detail=response.get('error','Native persistent job failed')
            if response.get('device_allocation_failure') is not None:
                error=TTOutOfMemoryError('Actual device allocation OOM: '+detail)
                error.allocation_details=response['device_allocation_failure']
                raise error
            raise classify_runtime_error(detail)
        return dict(service_pid=record['pid'],fingerprint=record['fingerprint'],
            executor='native_worker.run',fresh_request=True,process_cache_reuse=True,
            prepared_executable_reuse_proven=False,session_lease_retained_after_job=True,
            response=response)
