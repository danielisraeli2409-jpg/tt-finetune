"""Safe idle registration of an existing workstation lease namespace.

A metadata bridge, not a queue or a new owner. Old controllers keep their exact
profiles and flock paths. Installed jobs join those same locks. Registration
never retires workers, resets cards, changes live profiles or opens a TT device.
"""
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat

SCHEMA = 'tt-finetune-registered-lease-namespace-v1'


def installation_state_root(value=None):
    if value is not None:
        return Path(value).expanduser().absolute()
    configured = os.environ.get('XDG_STATE_HOME')
    base = Path(configured).expanduser() if configured else Path.home() / '.local/state'
    if not base.is_absolute():
        base = Path.home() / '.local/state'
    return base / 'tt-finetune/native'


def _host_identity():
    value = Path('/etc/machine-id').read_text().strip().lower()
    if re.fullmatch('[0-9a-f]{32}', value) is None:
        raise ValueError('Lease registration needs the actual local machine identity')
    return dict(machine_id_sha256=hashlib.sha256(value.encode()).hexdigest(), uid=os.getuid())


def _record_path(state, host):
    return Path(state) / 'lease-namespaces' / (host['machine_id_sha256'] + '.json')


def _identity(path, *, directory=False):
    path = Path(path)
    info = path.lstat()
    if ((not stat.S_ISDIR(info.st_mode) if directory else not stat.S_ISREG(info.st_mode))
            or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o022):
        raise ValueError('Lease namespace requires owned regular paths without writable aliases')
    # Btrfs st_dev may be renumbered after a reboot. Persist the filesystem
    # and subvolume identity as well; live flock/fd checks still use st_dev.
    actual = path.resolve(strict=True)
    mounts = []
    unescape = lambda value: re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value)
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields = line.split()
        mount = Path(unescape(fields[4]))
        # Btrfs mountinfo reports the filesystem device, while stat reports
        # a distinct device number for each subvolume. Check the mounted path
        # itself, including bind mounts, before using its root/type identity.
        if actual.is_relative_to(mount) and mount.stat().st_dev == info.st_dev:
            mounts.append((len(mount.parts), unescape(fields[3]), fields[fields.index('-') + 1]))
    if not mounts:
        raise ValueError('Lease guard has no actual filesystem mount identity')
    _, root, filesystem = max(mounts)
    return dict(device=info.st_dev, inode=info.st_ino,
                filesystem_id=os.statvfs(path).f_fsid, filesystem_type=filesystem, mount_root=root)


def _same_identity(saved, current):
    """Legacy records remain strict; new records survive mount renumbering."""
    if not isinstance(saved, dict):
        return False
    legacy = {'device', 'inode'}
    stable = {'filesystem_id', 'filesystem_type', 'mount_root'}
    if set(saved) not in (legacy, legacy | stable):
        return False
    if any(type(saved[key]) is not int for key in legacy) or saved['inode'] != current['inode']:
        return False
    if set(saved) == legacy:
        return saved['device'] == current['device']
    return all(saved[key] == current[key] for key in stable)


def _read(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) & 0o022 or info.st_size > 1024**2):
            raise ValueError('Lease registration metadata must be an owned bounded regular file')
        raw = stream.read(1024**2 + 1)
    return raw, json.loads(raw)


def _read_registered(state, host):
    path = _record_path(state, host)
    if not path.exists() and not path.is_symlink():
        return None
    _identity(path.parent, directory=True)
    raw, value = _read(path)
    if value.get('schema') != SCHEMA or value.get('host') != host:
        raise ValueError('Registered lease namespace belongs to another host or schema')
    namespace = value.get('namespace', {})
    for key in ('global_lock', 'lock_state'):
        owner = namespace.get(key, {})
        location = Path(owner.get('path', ''))
        if not location.is_absolute() or not _same_identity(owner.get('identity'), _identity(location, directory=key == 'lock_state')):
            raise ValueError('Registered lease namespace path or inode changed')
    devices = value.get('devices', {})
    if not isinstance(devices, dict) or not devices:
        raise ValueError('Registered lease namespace has no verified physical-card mapping')
    indices = []
    for identity, lane in devices.items():
        if (not isinstance(identity, str) or not identity or type(lane.get('index')) is not int
                or lane['index'] < 0 or not isinstance(lane.get('bdf'), str)):
            raise ValueError('Registered lease physical-card mapping differs')
        lock = lane.get('card_lock', {})
        expected = Path(namespace['lock_state']['path']) / f"card-{lane['index']}.lock"
        if lock.get('path') != str(expected) or not _same_identity(lock.get('identity'), _identity(expected)):
            raise ValueError('Registered physical-card guard path or inode changed')
        indices.append(lane['index'])
    if len(set(indices)) != len(indices):
        raise ValueError('Registered physical cards share a lease index')
    return dict(document=value, path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def registered_namespace(state, devices):
    """Metadata lookup by actual host, stable card identity and original BDF."""
    receipt = _read_registered(state, _host_identity())
    if receipt is None:
        return None
    mapping = receipt['document']['devices']
    indices = {}
    for lane in devices:
        saved = mapping.get(lane['identity'])
        if (saved is None or saved['bdf'] != lane['bdf']
                or saved.get('stable_id') != lane.get('stable_id')
                or lane.get('minimum_link_width', 0) < saved.get('minimum_link_width', 1)):
            raise ValueError('Physical card needs idle registration before joining the existing lease namespace')
        indices[lane['identity']] = saved['index']
    return dict(receipt=receipt, indices=indices,
                global_lock=receipt['document']['namespace']['global_lock']['path'],
                lock_state=receipt['document']['namespace']['lock_state']['path'])


@contextmanager
def _guard(path, *, create=False):
    path = Path(path)
    flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if create else 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, 'a+b') as stream:
        before = _identity(path)
        if (os.fstat(fd).st_dev, os.fstat(fd).st_ino) != (before['device'], before['inode']):
            raise ValueError('Lease guard changed while opening')
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Lease namespace registration requires idle guards; active work was preserved: ' + str(path)) from error
        yield stream
        if _identity(path) != before:
            raise ValueError('Lease guard changed while held')
        # Close only this fd; never unlock another process's inherited owner.


def _profiles(paths):
    from .native_runtime_install import SCHEMA as PROFILE_SCHEMA
    if isinstance(paths, (str, Path)):
        paths = [paths]
    result = []
    for candidate in paths:
        path = Path(candidate).expanduser().absolute()
        raw, value = _read(path)
        if value.get('schema') != PROFILE_SCHEMA:
            raise ValueError('Legacy registration requires existing exact Native launch profiles')
        headroom = value.get('minimum_host_headroom_gib', 10)
        if type(headroom) not in (int, float) or not 10 <= headroom < float('inf'):
            raise ValueError('Legacy profile cannot weaken the existing 10 GiB HOST reserve')
        result.append(dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), document=value))
    if not result:
        raise ValueError('Lease registration requires at least one existing profile')
    return result


def register_legacy_lease_namespace(profile_paths, *, state_root=None, discovery=None):
    """Register exact existing guards at a fully idle boundary, without reset.

    Supply one complete profile or the immutable per-card profiles covering all
    currently discovered cards. No current profile or accepted artifact is edited.
    Busy reset/card/build guards fail immediately; they are never retired.
    """
    from . import native_launch
    from .native_runtime_install import _private_directory, _publish, _encoded, discover_devices
    profiles = _profiles(profile_paths)
    discovered = (discovery or discover_devices)()
    if not discovered:
        raise ValueError('Cannot register a lease namespace without verified local Blackhole metadata')
    found = {lane['identity']: lane for lane in discovered}
    if len(found) != len(discovered):
        raise ValueError('Duplicate actual physical-card identity')
    namespaces = {(str(Path(p['document']['global_lock']).expanduser().absolute()),
                   str(Path(p['document']['lock_state']).expanduser().absolute())) for p in profiles}
    if len(namespaces) != 1:
        raise ValueError('Profiles must describe one exact shared-reset/card namespace')
    global_lock, lock_state = next(iter(namespaces))
    _identity(lock_state, directory=True)
    _identity(global_lock)
    mapped = {}
    for profile in profiles:
        for lane in profile['document'].get('devices', ()):
            matches = [value for value in discovered if value['bdf'] == lane.get('bdf')
                       and value['device'] == lane.get('device')
                       and (not lane.get('stable_id') or value.get('stable_id') == lane['stable_id'])]
            if len(matches) != 1 or type(lane.get('index')) is not int or lane['index'] < 0:
                raise ValueError('Legacy profile differs from actual local device/by-id/BDF identity')
            actual = matches[0]
            selected = dict(index=lane['index'], bdf=actual['bdf'],
                            minimum_link_width=max(lane.get('minimum_link_width', 1), actual.get('minimum_link_width', 1)),
                            **(dict(stable_id=actual['stable_id']) if actual.get('stable_id') else {}))
            if actual['identity'] in mapped and mapped[actual['identity']] != selected:
                raise ValueError('Profiles disagree on the same physical card')
            mapped[actual['identity']] = selected
    if set(mapped) != set(found) or len({lane['index'] for lane in mapped.values()}) != len(mapped):
        raise ValueError('Registration needs exact distinct legacy indices for every discovered physical card')
    state = _private_directory(installation_state_root(state_root))
    host = _host_identity()
    with _guard(state / 'installation.lock', create=True):
        previous = _read_registered(state, host)
        if previous:
            old = previous['document']
            if (old['namespace']['global_lock']['path'] != global_lock
                    or old['namespace']['lock_state']['path'] != lock_state):
                raise ValueError('An existing registered namespace cannot be silently replaced')
            for identity, lane in mapped.items():
                if identity in old['devices'] and old['devices'][identity]['index'] != lane['index']:
                    raise ValueError('A registered physical card cannot move to another lock index')
        default_state = _private_directory(state / 'hardware-locks')
        roots = {Path(lock_state), default_state}
        resets = {Path(global_lock), default_state / 'shared-reset.lock'}
        with ExitStack() as stack:
            for reset in sorted(resets):
                stack.enter_context(_guard(reset, create=reset.parent == default_state))
            # Builds acquire this guard before HOST admission. Match that order
            # nonblocking, so no background preparation gets stranded.
            for directory in sorted(roots):
                stack.enter_context(_guard(directory / 'native-host-build.lock', create=True))
            for directory in sorted(roots):
                stack.enter_context(_guard(directory / 'host-admission.lock', create=True))
                indices = {int(p.stem.removeprefix('card-')) for p in directory.glob('card-*.lock')
                           if p.stem.removeprefix('card-').isdecimal()}
                if directory == Path(lock_state):
                    indices.update(lane['index'] for lane in mapped.values())
                for index in sorted(indices):
                    stack.enter_context(_guard(directory / f'card-{index}.lock', create=False))
            if native_launch.available_bytes() < 10 * native_launch.GIB:
                raise RuntimeError('HOST RESOURCE LIMIT: lease registration preserves 10 GiB headroom')
            for identity, actual in found.items():
                native_launch.device_health({**actual, 'index': mapped[identity]['index'],
                                              'minimum_link_width': mapped[identity]['minimum_link_width']})
                native_launch.device_idle(actual['device'])
            if (discovery or discover_devices)() != discovered:
                raise ValueError('Physical device metadata changed during idle registration')
            for profile in profiles:
                if hashlib.sha256(_read(profile['path'])[0]).hexdigest() != profile['sha256']:
                    raise ValueError('Legacy profile changed during idle registration')
            devices = dict(previous['document']['devices']) if previous else {}
            for identity, lane in mapped.items():
                path = Path(lock_state) / f"card-{lane['index']}.lock"
                devices[identity] = dict(lane, card_lock=dict(path=str(path), identity=_identity(path)))
            namespace = dict(global_lock=dict(path=global_lock, identity=_identity(global_lock)),
                             lock_state=dict(path=lock_state, identity=_identity(lock_state, directory=True)))
            originals = {p['path']: p['sha256'] for p in profiles}
            if previous:
                originals = {**previous['document']['source_profiles'], **originals}
            document = dict(schema=SCHEMA, host=host, namespace=namespace, devices=devices,
                source_profiles=originals, registration_scope='IDLE_EXISTING_GUARDS_AND_METADATA_ONLY',
                active_profiles_modified=False, workers_retired_or_reset=False,
                numerical_or_physical_training_acceptance=False)
            directory = _private_directory(state / 'lease-namespaces')
            target = directory / (host['machine_id_sha256'] + '.json')
            encoded = _encoded(document)
            if not target.exists() or target.read_bytes() != encoded:
                _publish(target, encoded)
            return dict(path=str(target), sha256=hashlib.sha256(encoded).hexdigest(),
                        status='REGISTERED_IDLE_LEASE_NAMESPACE_ONLY', namespace=namespace,
                        devices=devices, numerical_or_physical_training_acceptance=False)


def validate_installed_profile_namespace(profile):
    """Reject old installed profiles after registration; legacy profiles remain unchanged."""
    proof = profile.get('installation_proof', {})
    if proof.get('scope') != 'INSTALLED_PATHS_AND_SEALED_PAYLOADS_ONLY':
        return
    path = profile.get('profile_path')
    if not path:
        raise ValueError('Installed profile lacks its immutable user-state path')
    state = Path(path).parent.parent
    receipt = _read_registered(state, _host_identity())
    if receipt is None:
        return
    document = receipt['document']
    if (profile.get('global_lock') != document['namespace']['global_lock']['path']
            or profile.get('lock_state') != document['namespace']['lock_state']['path']):
        raise ValueError('Stale installed profile names another hardware lease namespace')
    pin = proof.get('lease_namespace_registration')
    if pin != dict(path=receipt['path'], sha256=receipt['sha256']):
        raise ValueError('Installed lease namespace registration changed; regenerate an automatic profile')
    for lane in profile.get('devices', ()):
        identity = lane.get('stable_id') or ('pci-' + lane.get('bdf', ''))
        original = document['devices'].get(identity)
        if (original is None or original['index'] != lane.get('index')
                or original['bdf'] != lane.get('bdf') or original.get('stable_id') != lane.get('stable_id')):
            raise ValueError('Installed physical-card lease no longer matches its registered guards')
