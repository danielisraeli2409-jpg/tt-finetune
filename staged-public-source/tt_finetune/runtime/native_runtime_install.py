"""Metadata-only discovery and private setup of an installed Native runtime.

No device client, device descriptor, numerical kernel or reset is used here.
Installation readiness is explicitly separate from execution qualification.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import uuid


SCHEMA='tt-finetune-native-launch-profile-v1'
INDEX_SCHEMA='tt-finetune-stable-card-lock-indices-v1'
BDF=re.compile(r'[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]')


def _sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _encoded(value):
    return (json.dumps(value,sort_keys=True,indent=2)+'\n').encode()


def _sync_directory(path):
    descriptor=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def _private_directory(path):
    path=Path(path)
    path.mkdir(parents=True,exist_ok=True,mode=0o700)
    info=path.lstat()
    if (not stat.S_ISDIR(info.st_mode)or info.st_uid!=os.getuid()
            or stat.S_IMODE(info.st_mode)&0o022):
        raise ValueError('Native installation state needs an owned non-writable-by-others directory')
    return path.resolve(strict=True)


def _publish(path,data,*,immutable=False):
    pending=path.with_name('.pending-'+uuid.uuid4().hex)
    try:
        with pending.open('xb')as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        if immutable:
            try:os.link(pending,path)
            except FileExistsError:
                if path.is_symlink()or path.read_bytes()!=data:
                    raise ValueError('Immutable Native installation profile changed')
        else:os.replace(pending,path)
        _sync_directory(path.parent)
    finally:pending.unlink(missing_ok=True)


def pci_link_metadata(pci):
    """Reject stale sysfs nodes whose PCI configuration is no longer readable."""
    pci=Path(pci)
    with (pci/'config').open('rb') as stream:
        identity=stream.read(4)
    width=int((pci/'current_link_width').read_text())
    speed=(pci/'current_link_speed').read_text().strip()
    if identity!=bytes.fromhex('521e40b1') or width not in (1,2,4,8,16,32) or speed=='Unknown':
        raise RuntimeError('Blackhole PCI configuration/link is unavailable')
    return width,speed


def discover_devices(*,dev_root=Path('/dev/tenstorrent'),sys_class=Path('/sys/class/tenstorrent'),is_character=None):
    """Read only sysfs/by-id metadata; never open a character device."""
    dev_root,sys_class=Path(dev_root),Path(sys_class)
    is_character=is_character or (lambda path:path.is_char_device())
    aliases={}
    for alias in sorted((dev_root/'by-id').glob('*')):
        if not alias.is_symlink():continue
        try:target=alias.resolve(strict=True)
        except FileNotFoundError:continue
        aliases.setdefault(target,[]).append(alias.name)
    devices=[];seen=set()
    for node in sorted(sys_class.glob('tenstorrent!*')):
        number=node.name.removeprefix('tenstorrent!')
        if not number.isdecimal():continue
        device=dev_root/number
        try:
            actual=device.resolve(strict=True);pci=node.resolve(strict=True).parent.parent
            if not is_character(actual):continue
            if actual.parent!=dev_root.resolve(strict=True)or actual.name!=number:
                raise ValueError('Blackhole node and sysfs identity disagree')
            vendor=(pci/'vendor').read_text().strip().lower()
            product=(pci/'device').read_text().strip().lower()
            if vendor!='0x1e52'or product!='0xb140':continue
            width,speed=pci_link_metadata(pci)
        except (OSError,RuntimeError):
            continue  # Hot removal is checked again by the real lease guard.
        if not BDF.fullmatch(pci.name)or width<1:
            raise ValueError('Blackhole PCI metadata is incomplete')
        names=aliases.get(actual,[])
        if len(names)>1:raise ValueError('Blackhole has ambiguous stable by-id aliases')
        stable=names[0]if names else None
        identity=stable or ('pci-'+pci.name.lower())
        if identity in seen:raise ValueError('Duplicate Blackhole physical identity')
        seen.add(identity)
        devices.append(dict(device=str(actual),bdf=pci.name.lower(),identity=identity,
            **(dict(stable_id=stable)if stable else{}),minimum_link_width=width,
            discovered_link_speed=speed,hardware_device_id=product))
    return sorted(devices,key=lambda lane:(lane['bdf'],lane['identity']))


def _qualified_runtime():
    try:
        from tt_finetune_runtime import qualified_runtime
    except ModuleNotFoundError as error:
        if error.name=='tt_finetune_runtime':return None
        raise  # An incomplete/corrupt payload install must not become a fallback.
    return qualified_runtime()


def _runtime_paths(runtime):
    bundle=Path(runtime['bundle_root']).resolve(strict=True)
    bundle_id=runtime['bundle_id']
    if (not isinstance(bundle_id,str)or re.fullmatch('[0-9a-f]{64}',bundle_id)is None
            or runtime['manifest_sha256']!=bundle_id
            or runtime.get('execution_or_numerical_admission')is not False):
        raise ValueError('Runtime resolver must provide its sealed unqualified installation identity')
    paths={key:Path(runtime[key]).resolve(strict=True)for key in (
        'sdk_root','sdk_metal_root','immutable_metal_runtime','sfpi_root','sfpi_compiler')}
    if any(not path.is_relative_to(bundle)for path in paths.values()):
        raise ValueError('Qualified runtime dependency escapes its sealed bundle')
    if paths['sdk_metal_root']!=(paths['sdk_root']/'tt-metal').resolve(strict=True):
        raise ValueError('Qualified SDK Metal root differs from its plugin')
    plugin=paths['sdk_root']/'pjrt_plugin_tt.so';compiler=paths['sfpi_compiler']
    if (_sha(plugin)!=runtime['PJRT_sha256']or _sha(compiler)!=runtime['sfpi_compiler_sha256']
            or not os.access(compiler,os.X_OK)):
        raise ValueError('Qualified PJRT or SFPI compiler identity changed')
    compatibility=[Path(path).resolve(strict=True)for path in runtime.get('compat_library_directories',())]
    if any(not path.is_relative_to(bundle)or not path.is_dir()for path in compatibility):
        raise ValueError('Private compatibility libraries escape their sealed bundle')
    return paths,bundle_id,plugin,compatibility


def _indices(state,devices):
    path=state/'card-indices.json'
    if path.is_symlink():raise ValueError('Native stable-card registry cannot be redirected')
    value=json.loads(path.read_text())if path.exists()else dict(schema=INDEX_SCHEMA,indices={})
    if value.get('schema')!=INDEX_SCHEMA or not isinstance(value.get('indices'),dict):
        raise ValueError('Native stable-card lock registry differs')
    mapping=value['indices']
    if (any(not isinstance(key,str)or not key or type(index)is not int or index<0
            for key,index in mapping.items())or len(set(mapping.values()))!=len(mapping)):
        raise ValueError('Native stable-card lock indices are ambiguous')
    changed=not path.exists()
    for lane in devices:
        if lane['identity']not in mapping:
            mapping[lane['identity']]=max(mapping.values(),default=-1)+1;changed=True
    if changed:_publish(path,_encoded(value))
    return mapping


def _overlay(base,identity,paths,bundle_id):
    root=_private_directory(base/bundle_id)
    token=hashlib.sha256(identity.encode()).hexdigest()[:24]
    final=root/token
    links={name:paths['sdk_metal_root']/name for name in ('tools','tt_metal','ttnn')}
    links['runtime']=paths['immutable_metal_runtime']
    if any(not target.is_dir()for target in links.values()):
        raise ValueError('Qualified runtime lacks its immutable Metal source tree')
    if not final.exists()and not final.is_symlink():
        pending=Path(tempfile.mkdtemp(prefix='.pending-'+token+'-',dir=root))
        try:
            (pending/'generated').mkdir(mode=0o700)
            for name,target in links.items():(pending/name).symlink_to(target,target_is_directory=True)
            _sync_directory(pending/'generated');_sync_directory(pending)
            os.rename(pending,final);_sync_directory(root)
        finally:
            if pending.exists():shutil.rmtree(pending)
    if (final.is_symlink()or not final.is_dir()
            or {path.name for path in final.iterdir()}!=set(links)|{'generated'}
            or (final/'generated').is_symlink()or not(final/'generated').is_dir()):
        raise ValueError('Private per-card Metal overlay changed')
    for name,target in links.items():
        link=final/name
        if not link.is_symlink()or link.resolve(strict=True)!=target.resolve(strict=True):
            raise ValueError('Private per-card immutable runtime source link changed')
    return final,token


def automatic_runtime_profile(args,*,state_root=None,discovery=None,resolver=None):
    """Prepare installed paths only; never grant candidate/native acceptance."""
    devices=(discovery or discover_devices)()
    if not devices:return None
    runtime=(resolver or _qualified_runtime)()
    if runtime is None:return None  # Source-only installs may omit binary wheels.
    paths,bundle_id,plugin,compatibility=_runtime_paths(runtime)
    from .native_lease_namespace import installation_state_root, registered_namespace
    root=installation_state_root(state_root)
    state=_private_directory(root.expanduser().absolute())
    lockfd=os.open(state/'installation.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(lockfd,'a+b')as installation:
        fcntl.flock(installation,fcntl.LOCK_EX)
        registered=registered_namespace(state,devices)
        mapping=registered['indices'] if registered is not None else _indices(state,devices)
        lanes=[]
        overlays=_private_directory(state/'metal-roots');caches=_private_directory(state/'metal-cache')
        for device in devices:
            overlay,token=_overlay(overlays,device['identity'],paths,bundle_id)
            cache_base=_private_directory(caches/bundle_id)
            cache=_private_directory(cache_base/token)
            lane={key:value for key,value in device.items()if key!='identity'}
            lane.update(index=mapping[device['identity']],metal_root=str(overlay),metal_cache=str(cache),
                        files={str(paths['sfpi_compiler']):runtime['sfpi_compiler_sha256']})
            lanes.append(lane)
        locks=(Path(registered['lock_state']) if registered is not None
               else _private_directory(state/'hardware-locks'))
        profiles=_private_directory(state/'profiles')
        profile=dict(schema=SCHEMA,allow_integration_candidates=False,
            lock_state=str(locks),global_lock=(registered['global_lock'] if registered is not None
                                              else str(locks/'shared-reset.lock')),
            host_budget_gib=16,minimum_host_headroom_gib=10,maximum_joint_host_gib=40,
            timeout_seconds=86400,devices=lanes,
            files={str(plugin):runtime['PJRT_sha256'],str(paths['sfpi_compiler']):runtime['sfpi_compiler_sha256']},
            compat_library_directories=list(map(str,compatibility)),
            installation_proof=dict(scope='INSTALLED_PATHS_AND_SEALED_PAYLOADS_ONLY',bundle_id=bundle_id,
                runtime_manifest_sha256=runtime['manifest_sha256'],sfpi_version=runtime['sfpi_version'],
                installation_ready=True,hardware_execution_observed=False,
                numerical_or_physical_acceptance=False,source_or_system_libraries_modified=False,
                writable_Metal_generated_and_cache_are_private_per_physical_card=True))
        if registered is not None:
            receipt=registered['receipt']
            profile['installation_proof']['lease_namespace_registration']=dict(
                path=receipt['path'],sha256=receipt['sha256'])
        encoded=_encoded(profile);identity=hashlib.sha256(encoded).hexdigest()
        path=profiles/(identity+'.json');_publish(path,encoded,immutable=True)
        from native_engine.installed_sdk import profile_fields
        extra=profile_fields(runtime)
        if extra is not None:
            profile=dict(profile,base_launch_profile=dict(path=str(path),sha256=identity),**extra)
            encoded=_encoded(profile)
            identity=hashlib.sha256(encoded).hexdigest()
            path=profiles/(identity+'.json')
            _publish(path,encoded,immutable=True)
        return dict(profile,profile_path=str(path),profile_sha256=identity)


def register_legacy_lease_namespace(profile_paths, *, state_root=None, discovery=None):
    """At an idle boundary, join exact existing per-card/shared-reset guards."""
    from .native_lease_namespace import register_legacy_lease_namespace as register
    return register(profile_paths,state_root=state_root,discovery=discovery)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Register existing Blackhole lease guards at an idle boundary')
    parser.add_argument('--register-legacy-profile',action='append',type=Path,required=True,
                        help='Exact existing profile; repeat for per-card profiles covering every discovered card')
    parser.add_argument('--state-root',type=Path)
    options=parser.parse_args()
    print(json.dumps(register_legacy_lease_namespace(options.register_legacy_profile,
                     state_root=options.state_root),indent=2))
