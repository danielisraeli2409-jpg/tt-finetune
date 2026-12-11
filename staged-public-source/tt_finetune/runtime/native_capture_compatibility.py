"""Explicitly reviewed metadata-only successors of completed Source capture.

This does not authorize new mathematics, inputs, physical layouts or binaries.
The package authority must name every changed byte before reuse is possible.
"""
from copy import deepcopy
import json


def verify_metadata_successor(source, *, request, admission, source_files):
    from .native_public_admission import (
        _fail, _id, _relative, _source_fingerprint, read_authority,
    )
    authority = read_authority()
    if admission.get('authority') != authority.identity:
        _fail('NATIVE_SOURCE_AUTHORITY_MISMATCH', 'Capture successor selected a different authority')
    authority.verify_source(source_files, admission['runtime_source_manifest_sha256'])
    previous = source.get('reviewed_native_preparation_admission', {})
    old = previous.get('admission', {})
    original_files = source.get('package_sources', {})
    original_fingerprint = _source_fingerprint(original_files)
    if source.get('source_sha256') != original_fingerprint:
        _fail('NATIVE_SOURCE_AUTHORITY_MISMATCH', 'Original capture source identity changed')
    # Runtime construction and numerical execution remain the exact same scope.
    for key in ('contract', 'runtime_source_manifest_sha256', 'runtime_elf_sha256',
                'HOST_compiler_sha256', 'runtime_construction'):
        if old.get(key) != admission.get(key):
            _fail('NATIVE_SOURCE_AUTHORITY_MISMATCH', 'Capture successor changed ' + key)
    original_request = deepcopy(request)
    expected_policy = dict(contract='TT_NATIVE_REVIEWED_PUBLIC_AUTHORITY_V1',
                           authority=authority.identity)
    if original_request.get('reviewed_native_public_policy') != expected_policy:
        _fail('NATIVE_SOURCE_AUTHORITY_MISMATCH', 'Capture successor lacks current request policy')
    original_request['reviewed_native_public_policy']['authority'] = old.get('authority')
    if previous.get('public_request_sha256') != _id(original_request):
        _fail('NATIVE_SOURCE_AUTHORITY_MISMATCH', 'Capture successor changed the training request')
    changes = {name: dict(before=original_files.get(name), after=source_files.get(name))
               for name in original_files.keys() | source_files.keys()
               if original_files.get(name) != source_files.get(name)}
    for item in authority.document.get('completed_source_metadata_successors', []):
        proof = json.loads(_relative(authority.package, item).read_text())
        if (proof.get('schema') == 'REVIEWED_COMPLETED_SOURCE_METADATA_SUCCESSOR_V1'
                and proof.get('state') == 'MAIN_REVIEW_COMPLETED'
                and proof.get('original_execution_source_fingerprint') == original_fingerprint
                and proof.get('execution_source_fingerprint') == _source_fingerprint(source_files)
                and proof.get('original_authority_identity') == old.get('authority')
                and proof.get('source_changes') == changes
                and proof.get('numerical_execution_changed') is False
                and proof.get('physical_and_numerical_instance_gates_preserved') is True):
            return item
    _fail('NATIVE_SOURCE_AUTHORITY_MISMATCH', 'No reviewed exact metadata-only capture successor')
