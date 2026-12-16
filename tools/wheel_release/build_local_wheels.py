#!/usr/bin/env python3
"""Build coordinated local tt-finetune wheels without mutating the checkout.

All binary SDK bytes live in independently owned payload wheels and are joined
in a private content-addressed cache. The public package name/API/version stay
unchanged. No build/install hook launches a compiler, runtime, or device client.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import re
import stat
import sys
import tarfile
import tempfile
import time
import tomllib
import zipfile
import runpy

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]
sys.path.insert(0,str(HERE))
from runtime_resolver import SCHEMA,canonical,safe_name,safe_link,sha256

BLOCK=1024*1024
MAX_WHEEL_BYTES=100_000_000
PAYLOAD_BYTES=89_000_000
CORE_ROOTS={'__init__.py','_runtime_bootstrap.py','adapters.py','capabilities.py','cli.py',
 '_terminal.py','_diagnostics.py','config.py','data_inspector.py','environment.py','errors.py','foundation.py','memory.py',
 'model.py','multi_adapter.py','targeting.py','trainer.py','training_control.py','api_config.py',
 'public_contract.py','public_config.py'}
DATA_ROOTS={'data.py','data_pipeline.py'}
PATCH_FILES=['tt_finetune/_runtime_bootstrap.py','tt_finetune/runtime/native_runtime_artifact.py']


def atomic_bytes(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,pending=tempfile.mkstemp(prefix='.'+path.name+'.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb')as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(pending,path)
        fd=os.open(path.parent,os.O_DIRECTORY|os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if os.path.exists(pending):os.unlink(pending)


def host_admission(needed_disk,path):
    mem={line.split(':',1)[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    if mem['MemAvailable']<10*1024**3:raise RuntimeError('HOST RESOURCE LIMIT: less than10GiB headroom')
    if shutil.disk_usage(path).free<needed_disk:raise RuntimeError('Insufficient disk for bounded local wheel build')


def sdk_inventory(root):
    rows=[]
    for parent,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=sorted(name for name in dirs if name!='__pycache__')
        for name in sorted([*dirs,*files]):
            p=Path(parent)/name
            if '__pycache__'in p.parts or p.suffix in('.pyc','.pyo'):continue
            rel=safe_name(p.relative_to(root).as_posix());info=p.lstat();mode=stat.S_IMODE(info.st_mode)
            if stat.S_ISREG(info.st_mode):
                row=dict(path=rel,kind='file',mode=mode,bytes=info.st_size,sha256=sha256(p),mtime_ns=info.st_mtime_ns)
            elif stat.S_ISDIR(info.st_mode):row=dict(path=rel,kind='directory',mode=mode)
            elif stat.S_ISLNK(info.st_mode):
                target=os.readlink(p);safe_link(rel,target);row=dict(path=rel,kind='symlink',mode=mode,target=target)
            else:raise ValueError('Unsupported SDK member '+str(p))
            rows.append(row)
    # Parent-first deterministic ordering is also the safe streaming extraction order.
    rows.sort(key=lambda row:row['path'])
    return rows


class CountingWriter:
    def __init__(self,stream):self.stream=stream;self.count=0
    def write(self,value):self.count+=len(value);return self.stream.write(value)
    def flush(self):return self.stream.flush()


def make_sdk_stream(root,entries,cache,source_map=None):
    source_map={}if source_map is None else source_map
    identity=hashlib.sha256(canonical(entries)).hexdigest();directory=cache/identity
    directory.mkdir(parents=True,exist_ok=True)
    receipt=directory/'archive.json';archive=directory/'sdk.tar.gz'
    if receipt.is_file()and archive.is_file():
        saved=json.loads(receipt.read_text())
        if saved['sha256']!=sha256(archive):raise ValueError('Cached SDK payload changed')
        return archive,saved
    fd,pending=tempfile.mkstemp(prefix='.sdk-stream-',dir=directory)
    try:
        with os.fdopen(fd,'wb')as output:
            with gzip.GzipFile(fileobj=output,mode='wb',compresslevel=6,mtime=0,filename='')as compressed:
                counter=CountingWriter(compressed)
                with tarfile.open(fileobj=counter,mode='w|',format=tarfile.PAX_FORMAT)as tar:
                    for row in entries:
                        info=tarfile.TarInfo(row['path']);info.uid=info.gid=0;info.uname=info.gname=''
                        info.mode=row['mode'];info.mtime=row.get('mtime_ns',0)//1_000_000_000
                        if row['kind']=='directory':info.type=tarfile.DIRTYPE;tar.addfile(info)
                        elif row['kind']=='symlink':info.type=tarfile.SYMTYPE;info.linkname=row['target'];tar.addfile(info)
                        else:
                            info.size=row['bytes']
                            with source_map.get(row['path'],root/row['path']).open('rb')as incoming:tar.addfile(info,incoming)
                expanded=counter.count
            output.flush();os.fsync(output.fileno())
        os.replace(pending,archive)
        saved=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha256(archive),archive_bytes=expanded,
                   inventory_sha256=identity,files=sum(row['kind']=='file'for row in entries))
        atomic_bytes(receipt,canonical(saved)+b'\n')
        return archive,saved
    finally:
        if os.path.exists(pending):os.unlink(pending)


def patched_source(source):
    overrides={};before={}
    def replace(relative,old,new):
        path=source/relative;text=overrides.get(relative,path.read_bytes()).decode()
        if new in text and (old not in text or new.startswith(old)):
            return  # Already integrated into the current production source.
        if text.count(old)!=1:raise ValueError(f'{relative}: relocation seam count {text.count(old)}')
        before.setdefault(relative,sha256(path));overrides[relative]=text.replace(old,new).encode()
    replace('tt_finetune/_runtime_bootstrap.py',
      '    return Path(__file__).resolve().parent / "_runtime" / "site-packages"',
      '''    embedded=Path(__file__).resolve().parent / "_runtime" / "site-packages"
    if embedded.is_dir():return embedded
    try:
        from tt_finetune_runtime import default_site_packages
    except ModuleNotFoundError as error:
        if error.name!='tt_finetune_runtime':raise
        return embedded  # Existing source-only/documentation behavior.
    return default_site_packages()''')
    replace('tt_finetune/runtime/native_runtime_artifact.py',
      '        package = Path(__file__).resolve().parents[1]\n        return cls(',
      '        package = Path(__file__).resolve().parents[1]\n        from .._runtime_bootstrap import bundled_site_packages\n        return cls(')
    replace('tt_finetune/runtime/native_runtime_artifact.py',
      '            package / "_runtime" / "site-packages" / "pjrt_plugin_tt",',
      '            bundled_site_packages() / "pjrt_plugin_tt",')
    # Original kernel math/descriptors are unchanged; only SDK resource resolution moves.
    replacements={
      'tt_lang_two_axis_softcap.py':("dependency.ROOT.parent/'_runtime/site-packages/pjrt_plugin_tt/tt-metal'","bundled_site_packages()/'pjrt_plugin_tt/tt-metal'"),
      'tt_lang_two_axis_query_chunk.py':("Path(__file__).resolve().parents[1]/'_runtime/site-packages/pjrt_plugin_tt/tt-metal/tt_metal/hw/inc/api/compute/eltwise_unary/binop_with_scalar.h'","bundled_site_packages()/'pjrt_plugin_tt/tt-metal/tt_metal/hw/inc/api/compute/eltwise_unary/binop_with_scalar.h'"),
      'tt_lang_sdk_finite_mask_forward.py':("Path(__file__).resolve().parents[1] / '_runtime/site-packages/pjrt_plugin_tt/tt-metal'","bundled_site_packages() / 'pjrt_plugin_tt/tt-metal'"),
      'tt_lang_two_axis_bf16_score.py':("ROOT.parent/'_runtime/site-packages/pjrt_plugin_tt/tt-metal'","bundled_site_packages()/'pjrt_plugin_tt/tt-metal'"),
      'tt_lang_streaming_row_carry.py':("Path(__file__).resolve().parents[1]/'_runtime/site-packages/pjrt_plugin_tt/tt-metal/ttnn/cpp/ttnn/kernel_lib'","bundled_site_packages()/'pjrt_plugin_tt/tt-metal/ttnn/cpp/ttnn/kernel_lib'"),
      'tt_lang_two_axis_frozen_score.py':("Path(native_forward.__file__).resolve().parents[1]/'_runtime/site-packages/pjrt_plugin_tt/tt-metal'","bundled_site_packages()/'pjrt_plugin_tt/tt-metal'"),
      'tt_lang_two_axis_native_backward.py':("Path(carry.__file__).resolve().parents[1]/'_runtime/site-packages/pjrt_plugin_tt/tt-metal'","bundled_site_packages()/'pjrt_plugin_tt/tt-metal'"),
      'tt_lang_two_axis_native_forward.py':("Path(carry.__file__).resolve().parents[1]/'_runtime/site-packages/pjrt_plugin_tt/tt-metal'","bundled_site_packages()/'pjrt_plugin_tt/tt-metal'"),
      'tt_lang_two_axis_fp32_probability.py':("ROOT.parent/'_runtime/site-packages/pjrt_plugin_tt/tt-metal'","bundled_site_packages()/'pjrt_plugin_tt/tt-metal'"),
    }
    for name,(old,new)in replacements.items():
        relative='tt_finetune/kernels/'+name;replace(relative,old,new)
        replace(relative,'from pathlib import Path\n','from pathlib import Path\nfrom tt_finetune._runtime_bootstrap import bundled_site_packages\n')
    return overrides,before


def owner(path):
    p=Path(path);name=p.name
    if p.parts[0]in('blacksmith','blackhole_training','native_engine'):return 'tt-finetune-engine'
    if p.parts[0]!='tt_finetune':raise ValueError(path)
    if len(p.parts)==2:
        if name in CORE_ROOTS or name=='README.md':return 'tt-finetune-core'
        if name in DATA_ROOTS:return 'tt-finetune-data'
        return 'tt-finetune-engine'
    if p.parts[1]=='text_data':return 'tt-finetune-data'
    if p.parts[1]=='kernels':return 'tt-finetune-kernels'
    if p.parts[1]=='docs':return 'tt-finetune-core'
    return 'tt-finetune-engine'


def source_files(source):
    policy_path=source/'tt_finetune'/'_distribution_policy.py'
    include=(runpy.run_path(str(policy_path))['include_distribution_path']
             if policy_path.is_file() else lambda path: True)
    rows=[]
    for package in ('tt_finetune','blackhole_training','blacksmith','native_engine'):
        for path in sorted((source/package).rglob('*')):
            rel=path.relative_to(source)
            if ('_runtime'in rel.parts or '__pycache__'in rel.parts or path.suffix in('.pyc','.pyo')
                    or any(part.endswith('.egg-info')for part in rel.parts)):continue
            if path.is_symlink():raise ValueError('Unexpected package source symlink: '+str(rel))
            if path.is_file() and include(rel.as_posix()):rows.append((rel.as_posix(),path))
    return rows


def component_wheel_options(files):
    # A platform-specific data DSO makes the wheel platform-specific. All
    # tt_finetune code components still share PURELIB: on Fedora a split
    # purelib/platlib scheme would otherwise split the regular package.
    native=any(name.endswith('.so')or '.so.'in Path(name).name for name,_,_ in files)
    return dict(platform=native,purelib=True)


def license_members(dist):
    """Use the reviewed file list for each component, including payload shards."""
    root = HERE / 'notices'
    inventory = json.loads((root/'inventory.json').read_bytes())
    if dist == 'tt-finetune':
        role = 'base'
    elif dist == 'tt-finetune-runtime' or re.fullmatch(r'tt-finetune-runtime-payload-\d+', dist):
        role = 'runtime'
    else:
        role = dist.removeprefix('tt-finetune-')
    members = inventory['packages'][role]
    if (len(members) != len(set(members)) or
            not {'LICENSE-tt-finetune.txt', 'NOTICE-tt-finetune.txt'}.issubset(members)):
        raise ValueError(f'Invalid notice inventory for {dist}')
    for member in sorted(members):
        path = root / safe_name(member)
        if path.resolve(strict=True) != path or any(ord(c) < 32 for c in member):
            raise ValueError(f'Unsafe license path {member!r}')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != inventory['files'][member]:
            raise ValueError(f'Changed notice {member}')
        yield member, data


def wheel(dist,version,files,destination,*,requires=(),extras=(),entrypoints=None,
          platform=False,purelib=None,portable=False):
    normalized=dist.replace('-','_')
    target = 'manylinux_2_39_x86_64' if portable else 'linux_x86_64'
    tag = f'cp312-cp312-{target}' if platform else 'py3-none-any'
    final=destination/f'{normalized}-{version}-{tag}.whl'
    fd,pending=tempfile.mkstemp(prefix='.'+normalized+'-',suffix='.whl.tmp',dir=destination);os.close(fd)
    records=[]
    def put(z,path,value,mode=0o644):
        if isinstance(value,Path):
            with value.open('rb')as incoming:zinfo_write(z,path,incoming,mode,records)
        elif isinstance(value,bytes):zinfo_write(z,path,io.BytesIO(value),mode,records)
        else:zinfo_write(z,path,value,mode,records)
    try:
        with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_STORED if dist.startswith('tt-finetune-runtime-payload-')else zipfile.ZIP_DEFLATED,compresslevel=None if dist.startswith('tt-finetune-runtime-payload-')else 6,allowZip64=True)as z:
            for path,value,mode in sorted(files):put(z,path,value,mode)
            info=f'{normalized}-{version}.dist-info'
            metadata=f'Metadata-Version: 2.4\nName: {dist}\nVersion: {version}\nSummary: TT-Finetune training on Tenstorrent Blackhole\nRequires-Python: >=3.12,<3.13\n'
            metadata+=''.join(f'Requires-Dist: {r}\n'for r in requires)
            for extra,deps in extras:
                metadata+=f'Provides-Extra: {extra}\n'+''.join(f'Requires-Dist: {dep}; extra == "{extra}"\n'for dep in deps)
            for relative, data in license_members(dist):
                put(z, info+'/licenses/'+relative, data)
                metadata += f'License-File: {relative}\n'
            metadata += ('Project-URL: Homepage, https://tt-finetune.is-a.dev\n'
                         'Description-Content-Type: text/markdown\n\n'
                         'TT-Finetune provides supervised fine-tuning on Tenstorrent Blackhole. '
                         'Install the `tt-finetune` package to select the matching components. '
                         'This build targets CPython 3.12 on Linux x86-64.\n')
            put(z,info+'/METADATA',metadata.encode())
            put(z,info+'/WHEEL',f'Wheel-Version: 1.0\nGenerator: tt-finetune-local-components\nRoot-Is-Purelib: {str(not platform if purelib is None else purelib).lower()}\nTag: {tag}\n'.encode())
            if entrypoints:put(z,info+'/entry_points.txt',('[console_scripts]\n'+''.join(f'{k} = {v}\n'for k,v in entrypoints.items())).encode())
            record=io.StringIO();csv.writer(record,lineterminator='\n').writerows([*records,[info+'/RECORD','','']])
            put(z,info+'/RECORD',record.getvalue().encode())
        if Path(pending).stat().st_size>=MAX_WHEEL_BYTES:raise ValueError(f'Wheel exceeds100MB: {dist}')
        with open(pending,'rb')as stream:os.fsync(stream.fileno())
        os.replace(pending,final)
        fd=os.open(destination,os.O_DIRECTORY|os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
        return dict(name=dist,path=str(final),bytes=final.stat().st_size,sha256=sha256(final),tag=tag)
    finally:
        if os.path.exists(pending):os.unlink(pending)


def zinfo_write(z,path,incoming,mode,records):
    safe_name(path);info=zipfile.ZipInfo(path,(2026,1,1,0,0,0));info.compress_type=z.compression
    info.external_attr=(stat.S_IFREG|mode)<<16;digest=hashlib.sha256();length=0
    with z.open(info,'w',force_zip64=True)as outgoing:
        while data:=incoming.read(BLOCK):outgoing.write(data);digest.update(data);length+=len(data)
    records.append([path,'sha256='+base64.urlsafe_b64encode(digest.digest()).decode().rstrip('='),length])


def elf_identity(path):
    dynamic=subprocess.run(['readelf','-d',str(path)],capture_output=True,text=True,check=True).stdout
    versions=subprocess.run(['readelf','--version-info',str(path)],capture_output=True,text=True,check=True).stdout
    return dict(sha256=sha256(path),bytes=path.stat().st_size,
        needed_libraries=sorted(set(re.findall(r'\(NEEDED\).*?\[(.*?)\]',dynamic))),
        required_version_names=sorted(set(re.findall(r'Name: ((?:GLIBC|GLIBCXX|CXXABI|GCC)_[0-9.]+)',versions))))


def qualified_entries(sdk,sdk_entries,sfpi,compat):
    compiler=sfpi/'compiler/bin/riscv-tt-elf-g++'
    if sha256(compiler)!='19ad92c775f0ef863cb2dcff0ed42eaf9a009e6bab4de8ef26c2f26790cfbe47':
        raise ValueError('Qualified private SFPI compiler changed')
    pjrt=sdk/'site-packages/pjrt_plugin_tt/pjrt_plugin_tt.so'
    if sha256(pjrt)!='6aba98b770415aeec79753072c21d247f8d4309bf4b004d1ed80e7d0bbcaec22':
        raise ValueError('Qualified PJRT candidate changed')
    entries=list(sdk_entries);sources={}
    entries.extend([dict(path='toolchains',kind='directory',mode=0o755),
        dict(path='toolchains/sfpi-7.71',kind='directory',mode=0o755),
        dict(path='compat',kind='directory',mode=0o755),
        dict(path='metal-overlay',kind='directory',mode=0o755),
        dict(path='metal-overlay/runtime',kind='directory',mode=0o755)])
    for row in sdk_inventory(sfpi):
        name=row['path'];copied={**row,'path':'toolchains/sfpi-7.71/'+name}
        entries.append(copied)
        if row['kind']=='file':sources[copied['path']]=sfpi/name
    for name in ('libmpi.so.40','libhwloc.so.15'):
        original=(compat/name).resolve(strict=True)
        target=sdk/'site-packages/pjrt_plugin_tt.libs'/original.name
        if not target.is_file()or sha256(original)!=sha256(target):
            raise ValueError('Qualified compatibility link does not match the exact SDK payload')
        entries.append(dict(path='compat/'+name,kind='symlink',mode=0o777,
                            target='../site-packages/pjrt_plugin_tt.libs/'+original.name))
    links={
      'metal-overlay/runtime/sfpi':'../../toolchains/sfpi-7.71',
      'metal-overlay/runtime/hw':'../../site-packages/pjrt_plugin_tt/tt-metal/runtime/hw',
      'metal-overlay/runtime/sfpi-version.cmake':'../../site-packages/pjrt_plugin_tt/tt-metal/runtime/sfpi-version.cmake',
      **{'metal-overlay/'+name:'../site-packages/pjrt_plugin_tt/tt-metal/'+name for name in ('tools','tt_metal','ttnn')}}
    entries.extend(dict(path=name,kind='symlink',mode=0o777,target=target)for name,target in links.items())
    entries.sort(key=lambda row:row['path'])
    version=subprocess.run([str(compiler),'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
    qualified=dict(sfpi_root='toolchains/sfpi-7.71',sfpi_compiler='toolchains/sfpi-7.71/compiler/bin/riscv-tt-elf-g++',
        sfpi_compiler_sha256=sha256(compiler),sfpi_version=version,
        sdk_root='site-packages/pjrt_plugin_tt',sdk_metal_root='site-packages/pjrt_plugin_tt/tt-metal',
        immutable_metal_runtime='metal-overlay/runtime',compat_library_directories=['compat'],
        PJRT_sha256=sha256(pjrt),platform_acceptance='LOCAL_FEDORA_CANDIDATE;NOT_UBUNTU_PORTABILITY',
        selected_ELF_dependency_evidence={
          'PJRT':elf_identity(pjrt),'private_SFPI_compiler':elf_identity(compiler),
          'XLA':elf_identity(sdk/'site-packages/_XLAC.cpython-312-x86_64-linux-gnu.so'),
          'TTMLIRRuntime':elf_identity(sdk/'site-packages/pjrt_plugin_tt/lib64/libTTMLIRRuntime.so')})
    return entries,sources,qualified


def build(source,directory,*,sdk_only=False,sfpi=None,compat=None,sdk_cache=None):
    source=source.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=True)
    host_admission(5*1024**3,directory)
    project=tomllib.loads((source/'pyproject.toml').read_text())['project'];version=project['version']
    sdk=source/'tt_finetune/_runtime';print('Inventorying exact SDK bytes',flush=True)
    sdk_entries=sdk_inventory(sdk)
    sfpi=Path(sfpi or source.parent/'reference-system-20261011/sfpi-7p71-001/sfpi').resolve(strict=True)
    compat=Path(compat or source.parent/'popular13-layer-lifetimes-20261010.7Jzzn6ht/compat-lib').resolve(strict=True)
    entries,sources,qualified=qualified_entries(sdk,sdk_entries,sfpi,compat)
    archive,seal=make_sdk_stream(sdk,entries,Path(sdk_cache).resolve()if sdk_cache else directory/'sdk-cache',sources)
    if sdk_entries!=sdk_inventory(sdk)or entries!=qualified_entries(sdk,sdk_entries,sfpi,compat)[0]:
        raise ValueError('SDK/toolchain changed during capture; no bundle authority published')
    payload_dir=directory/'payload-parts';payload_dir.mkdir(exist_ok=True)
    parts=[]
    with archive.open('rb')as incoming:
        index=0
        while data:=incoming.read(PAYLOAD_BYTES):
            index+=1;path=payload_dir/f'part-{index:03}.bin';atomic_bytes(path,data)
            parts.append(dict(index=index,package=f'tt_finetune_runtime_payload_{index:03}',resource='payload.bin',bytes=len(data),sha256=sha256(path)))
    manifest=dict(schema=SCHEMA,entries=entries,unpacked_file_bytes=sum(r['bytes']for r in entries if r['kind']=='file'),
        archive_bytes=seal['archive_bytes'],compressed_bytes=seal['bytes'],parts=parts,
        source_sdk_inventory_sha256=seal['inventory_sha256'],qualified_runtime=qualified,exclusions=['**/__pycache__/**','**/*.pyc','**/*.pyo'],
        hardware_compatibility=dict(architecture='x86_64',python_abi='cp312',accelerator='Blackhole',numerical_or_physical_acceptance=False))
    bundle_id=hashlib.sha256(canonical(manifest)).hexdigest();identity=dict(bundle_id=bundle_id)
    atomic_bytes(directory/'SDK_MANIFEST.json',canonical(manifest)+b'\n');atomic_bytes(directory/'SDK_IDENTITY.json',canonical(identity)+b'\n')
    distdir=directory/'dist';distdir.mkdir(exist_ok=True);wheels=[]
    for part in parts:
        dist=part['package'].replace('_','-')
        wheels.append(wheel(dist,version,[(part['package']+'/__init__.py',b'"""Exact-byte coordinated SDK payload; no import-time actions."""\n',0o644),
             (part['package']+'/payload.bin',payload_dir/f"part-{part['index']:03}.bin",0o644)],distdir,platform=True))
    runtime_files=[('tt_finetune_runtime/__init__.py',b'from .resolver import default_site_packages,bundle_root,qualified_runtime\n__all__=["default_site_packages","bundle_root","qualified_runtime"]\n',0o644),
        ('tt_finetune_runtime/resolver.py',HERE/'runtime_resolver.py',0o644),
        ('tt_finetune_runtime/_manifest.json',canonical(manifest)+b'\n',0o644),
        ('tt_finetune_runtime/_identity.json',canonical(identity)+b'\n',0o644)]
    wheels.append(wheel('tt-finetune-runtime',version,runtime_files,distdir,
        requires=[p['package'].replace('_','-')+'=='+version for p in parts],platform=True))
    source_seal=[];overrides,before=patched_source(source)
    if not sdk_only:
        groups={key:[]for key in ('tt-finetune-core','tt-finetune-data','tt-finetune-engine','tt-finetune-kernels')}
        for relative,path in source_files(source):
            data=overrides.get(relative,path)
            digest=hashlib.sha256(data).hexdigest()if isinstance(data,bytes)else sha256(data)
            mode=stat.S_IMODE(path.stat().st_mode)
            groups[owner(relative)].append((relative,data,mode))
            source_seal.append(dict(path=relative,source_sha256=sha256(path),installed_sha256=digest,component=owner(relative)))
        patch_root=directory/'integration-patch'
        for relative,data in overrides.items():atomic_bytes(patch_root/relative,data)
        atomic_bytes(patch_root/'BASELINE.json',canonical(before)+b'\n')
        # Distinct installed-file ownership, one current package/API and shared
        # source tree. Component versions are deliberately coordinated.
        for name,files in groups.items():
            requires=[]
            if name=='tt-finetune-core':requires=list(project['dependencies'])+[f'{n}=={version}'for n in ('tt-finetune-data','tt-finetune-engine','tt-finetune-kernels','tt-finetune-runtime')]
            elif name=='tt-finetune-engine':requires=[f'tt-finetune-kernels=={version}',f'tt-finetune-runtime=={version}']
            elif name=='tt-finetune-kernels':requires=[f'tt-finetune-runtime=={version}']
            wheels.append(wheel(name,version,files,distdir,requires=requires,**component_wheel_options(files)))
        wheels.append(wheel('tt-finetune',version,[],distdir,requires=[f'tt-finetune-core=={version}'],
            extras=project.get('optional-dependencies',{}).items(),entrypoints=project.get('scripts')))
        for row in source_seal:
            if sha256(source/row['path'])!=row['source_sha256']:raise ValueError('Package source changed during assembly: '+row['path'])
    # Read every actual wheel roster; installers must never have competing owners.
    owned={}
    for item in wheels:
        with zipfile.ZipFile(item['path'])as z:
            for name in z.namelist():
                if '.dist-info/'in name:continue
                if name in owned:raise ValueError(f'Duplicate installed ownership: {name}')
                owned[name]=item['name']
    receipt=dict(status='LOCAL_COORDINATED_WHEELS_BUILT;NOT_HARDWARE_OR_RELEASE_ACCEPTANCE',
        version=version,bundle_id=bundle_id,sdk_archive=seal,sdk_file_count=seal['files'],
        wheels=wheels,source_files=source_seal,relocation_patch_baselines=before,
        all_wheels_below_100_decimal_MB=all(x['bytes']<MAX_WHEEL_BYTES for x in wheels),
        duplicate_installed_file_ownership=False,canonical_or_shared_source_modified=False,
        publication=False,SDK_exact_bytes_preserved=True,numerical_or_device_acceptance=False)
    atomic_bytes(directory/'BUILD_RESULT.json',canonical(receipt)+b'\n')
    print(json.dumps(dict(wheels=len(wheels),bundle_id=bundle_id,dist=str(distdir),max_bytes=max(w['bytes']for w in wheels)),indent=2),flush=True)
    return receipt


def build_component(source,directory,name,*,portable=False):
    """Rebuild one Python/engine/kernel component without repacking the SDK."""
    allowed=('tt-finetune-core','tt-finetune-data','tt-finetune-engine','tt-finetune-kernels')
    if name not in allowed:raise ValueError('Component must be one of '+', '.join(allowed))
    source=source.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=True)
    host_admission(64*1024*1024,directory)
    project=tomllib.loads((source/'pyproject.toml').read_text())['project'];version=project['version']
    overrides,_=patched_source(source);files=[];seals=[]
    for relative,path in source_files(source):
        if owner(relative)!=name:continue
        value=overrides.get(relative,path)
        files.append((relative,value,stat.S_IMODE(path.stat().st_mode)))
        seals.append(dict(path=relative,source_sha256=sha256(path),installed_sha256=(hashlib.sha256(value).hexdigest()if isinstance(value,bytes)else sha256(value))))
    requires=[]
    if name=='tt-finetune-core':requires=list(project['dependencies'])+[f'{n}=={version}'for n in ('tt-finetune-data','tt-finetune-engine','tt-finetune-kernels','tt-finetune-runtime')]
    elif name=='tt-finetune-engine':requires=[f'tt-finetune-kernels=={version}',f'tt-finetune-runtime=={version}']
    elif name=='tt-finetune-kernels':requires=[f'tt-finetune-runtime=={version}']
    if name=='tt-finetune-engine':
        sealed=json.loads((source/'native_engine/_deferred_identity.json').read_bytes())
        requires.extend(f'{package}=={version}' for package in sealed['requires'])
    dist=directory/'dist';dist.mkdir(exist_ok=True)
    result=wheel(name,version,files,dist,requires=requires,portable=portable,**component_wheel_options(files))
    for row in seals:
        if sha256(source/row['path'])!=row['source_sha256']:raise ValueError('Source changed during component assembly')
    atomic_bytes(directory/'COMPONENT_BUILD_RESULT.json',canonical(dict(status='ONE_LOCAL_COMPONENT_BUILT;NOT_FULL_COORDINATED_ACCEPTANCE',
        wheel=result,source_files=seals,SDK_recompressed=False,other_component_wheels_modified=False,publication=False))+b'\n')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--sdk-only',action='store_true')
    parser.add_argument('--sfpi',type=Path);parser.add_argument('--compat',type=Path)
    parser.add_argument('--sdk-cache',type=Path);parser.add_argument('--component')
    args=parser.parse_args()
    if args.component:build_component(args.source,args.output,args.component)
    else:build(args.source,args.output,sdk_only=args.sdk_only,sfpi=args.sfpi,compat=args.compat,sdk_cache=args.sdk_cache)

if __name__=='__main__':main()
