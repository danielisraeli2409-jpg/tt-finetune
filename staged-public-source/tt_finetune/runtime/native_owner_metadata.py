"""Isolate SDK-dependent owner-table verification in a CPU-only child.

This moves the existing checks without changing their mathematics, evidence,
source pins or gates. No training, Source capture or device operation occurs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SCHEMA = 'ISOLATED_SOURCE_OWNER_METADATA_VERIFICATION_V1'


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def _no_device_fds():
    for fd in Path('/proc/self/fd').iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith('/dev/tenstorrent/'):
            raise RuntimeError('CPU owner verification must not own a Blackhole descriptor')


def semantic_observations(value):
    """Keep verified numerical relations stable across fresh verifier processes.

    Five existing full-table validators attach an ephemeral compiler log pin.
    That diagnostic is retained in the immutable child result, but its filename
    and observational text are not the source/CPP/port relation being proved.
    Everything else, including every source/artifact/constructor pin, remains.
    """
    if isinstance(value, list):
        return [semantic_observations(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for name, item in value.items():
        if name == 'metadata_compile_log':
            if (value.get('full_actual_source_factory_tables_and_typed_ports_verified') is not True
                    or not isinstance(item, dict) or set(item) != {'path', 'sha256'}
                    or not isinstance(item['path'], str) or not Path(item['path']).is_absolute()
                    or not isinstance(item['sha256'], str)
                    or re.fullmatch('[0-9a-f]{64}', item['sha256']) is None):
                raise ValueError('Unrepresented metadata compiler diagnostic in owner relation')
            result[name] = dict(scope='EPHEMERAL_DEVICELESS_METADATA_COMPILER_DIAGNOSTIC',
                                raw_log_pin_retained_in_isolated_worker_result=True)
        else:
            result[name] = semantic_observations(item)
    return result


def verify_isolated(authority, capture):
    from .native_compiler import source_identity
    from .native_literal_constants import metadata_worker_environment
    from .native_public_admission import NativeAdmissionError

    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    if available < 10 * 1024**3:
        raise RuntimeError('HOST resource admission requires10GiB available before owner verification')
    cache = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache')))
    directory = cache / 'tt-finetune' / 'owner-verification'
    directory.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix='review-', dir=directory))
    sources = source_identity()
    request = job / 'request.json'
    output = job / 'result.json'
    _write(request, dict(schema=SCHEMA, authority=authority.identity, capture=capture,
                         source_files=sources, output=str(output)))
    request_hash = _sha(request)
    environment = metadata_worker_environment()
    temporary = job / 'host-temp'
    temporary.mkdir()
    environment['TMPDIR'] = str(temporary)
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    with (job / 'runtime.log').open('x') as stream:
        done = subprocess.run([sys.executable, '-B', '-m', __name__, str(request)],
                              env=environment, cwd=job, close_fds=True, timeout=600,
                              stdout=stream, stderr=subprocess.STDOUT)
    if _sha(request) != request_hash or source_identity() != sources:
        raise RuntimeError('Owner verification source/request changed during the isolated check')
    result = json.loads(output.read_text()) if output.is_file() else None
    if (not isinstance(result, dict) or result.get('schema') != SCHEMA
            or result.get('request_sha256') != request_hash
            or result.get('authority') != authority.identity):
        raise RuntimeError('Owner metadata verification failed; inspect ' + str(job / 'runtime.log'))
    if result.get('status') == 'NATIVE_ADMISSION_FAILED':
        raise NativeAdmissionError(result['admission_status'], result['detail'])
    if (done.returncode or result.get('status') != 'VERIFIED'
            or result.get('device_descriptors') != []):
        raise RuntimeError('Owner metadata verification failed; inspect ' + str(job / 'runtime.log'))
    return semantic_observations(result['owner_observations'])


def _worker(request_path):
    from .native_compiler import source_identity
    from .native_public_admission import (
        NativeAdmissionError, _current, read_authority,
        _verify_observed_owners_in_process,
    )
    path = Path(request_path)
    document = json.loads(path.read_text())
    if document.get('schema') != SCHEMA or os.environ.get('PJRT_DEVICE') != 'CPU':
        raise ValueError('Owner metadata worker requires its CPU-only request')
    _no_device_fds()
    authority = _current(read_authority())
    if authority.identity != document['authority'] or source_identity() != document['source_files']:
        raise ValueError('Owner metadata worker source/authority differs from its parent')
    result = dict(schema=SCHEMA, authority=authority.identity, request_sha256=_sha(path))
    try:
        result.update(status='VERIFIED', owner_observations=
                      _verify_observed_owners_in_process(authority, document['capture']))
    except NativeAdmissionError as error:
        result.update(status='NATIVE_ADMISSION_FAILED', admission_status=error.status,
                      detail=error.detail)
    _no_device_fds()
    result['device_descriptors'] = []
    _write(document['output'], result)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Expected the immutable owner metadata request')
    _worker(sys.argv[1])
