"""Explicit NEW input identity for exact, consumed original CPU creator bytes.

The missing whole capture remains missing. This is a separately checked derived
input contract, never a replacement hash or a claim of original-file integrity.
No training/device readback may become an input through this mechanism.
"""
import copy
import hashlib
import json
from pathlib import Path

ORIGIN = 'ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS'
read = lambda p: json.loads(Path(p).read_text())


def pin(path):
    path = Path(path)
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(path=str(path.resolve()), sha256=digest)


def consumed(program):
    keys = set()
    for sequence in program['blocks'].values():
        for op in sequence:
            key = op.get('initializer')
            if key is None or op.get('dynamic_role') is not None:
                continue
            assert op['kind'] in ('create_owned_host', 'create_borrowed_host'), 'UNKNOWN_INITIALIZER_CONSUMER'
            keys.add(key)
    key = program.get('decay_factory', {}).get('initializer')
    if key is not None:
        keys.add(key)
    return {k: program['initializers'][k] for k in keys
            if program['initializers'][k]['kind'] == 'CPU_creator_segment'}


def check_selection(program, report):
    selected = consumed(program)
    assert set(selected) == set(report['selected']), 'CONSUMER_SET_CHANGED'
    for key, recipe in selected.items():
        row = report['selected'][key]
        assert recipe == row['original'], 'CONSUMED_INITIALIZER_RECIPE_CHANGED'
        assert recipe['origin'] == row['donor']['origin'] == ORIGIN
        assert recipe['bytes'] == row['donor']['bytes'] > 0
        assert recipe['sha256'] == row['donor']['sha256']
        assert recipe['offset'] >= 0
        assert recipe['offset'] + recipe['bytes'] <= report['logical_bytes']
    assert len(selected) == report['selected_initializer_keys']
    return selected


def validate(recovery_path, original_program, derived_program):
    report = read(recovery_path)
    assert report['status'] == 'EXACT_CONSUMED_CPU_INITIALIZER_WORDS_PREPARED;NEW_IDENTITY_NOT_HARDWARE_ADMITTED'
    assert report['every_consumed_CPU_initializer_signed_byte_exact']
    assert report['original_whole_capture_or_hash_NOT_reconstructed']
    assert report['unconsumed_capture_or_Device_readback_bytes_NOT_restored']
    assert report['numerical_reference_or_hardware_acceptance'] is False
    original_file = report['original_whole_file']
    assert original_program['CPU_initializer_source'] == original_file
    assert not Path(original_file['path']).exists(), 'ORIGINAL_WHOLE_CAPTURE_STATE_CHANGED;REVIEW_REQUIRED'
    assert pin(report['parent_program']['path']) == report['parent_program']
    parent = read(report['parent_program']['path'])
    selected = check_selection(original_program, report)
    assert consumed(parent) == selected
    inverse = copy.deepcopy(derived_program)
    flag = inverse.pop('experimental_exact_consumed_CPU_initializer_words')
    assert flag['contract'] == 'ALL_CONSUMED_CPU_CREATOR_RANGES_SIGNED_BYTES_EXACT_V1'
    assert flag['authority'] == pin(recovery_path)
    assert flag['original_whole_capture_missing'] and flag['new_input_artifact_identity_explicit']
    assert inverse['CPU_initializer_source'] == report['new_sparse_input_artifact']
    inverse['CPU_initializer_source'] = original_file
    assert inverse == original_program, 'NEW_INPUT_BINDING_CHANGED_NUMERICAL_GRAPH_OR_POLICY'
    artifact = report['new_sparse_input_artifact']
    assert pin(artifact['path']) == artifact
    assert artifact['sha256'] != original_file['sha256']
    assert Path(artifact['path']).stat().st_size == report['logical_bytes']
    seen = set()
    with Path(artifact['path']).open('rb') as f:
        for recipe in selected.values():
            key = (recipe['offset'], recipe['bytes'], recipe['sha256'])
            if key in seen:
                continue
            seen.add(key)
            f.seek(recipe['offset'])
            remaining = recipe['bytes']
            digest = hashlib.sha256()
            while remaining:
                data = f.read(min(remaining, 8 << 20))
                assert data, 'CONSUMED_INPUT_TRUNCATED'
                remaining -= len(data)
                digest.update(data)
            assert digest.hexdigest() == recipe['sha256'], 'CONSUMED_INPUT_SIGNED_BYTES_CHANGED'
    return dict(contract='EXACT_CONSUMED_CPU_INPUT_EQUIVALENCE_V1',
        recovery=pin(recovery_path), new_input_artifact=artifact,
        consumed_initializer_keys=len(selected), distinct_ranges=len(seen),
        original_whole_capture_integrity='MISSING;NOT_PASSED_OR_RECONSTRUCTED',
        inverse_numerical_graph_and_all_policies_exact=True,
        all_consumed_original_CPU_signed_bytes_exact=True,
        new_independent_numerical_physical_lifecycle_acceptance='PENDING')
