"""Reconnect original byte-only whole-tile head transport on exact Source chains."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess

from .optimization import pin, read, save
from .original_optimizer_loader import original_module, original_reference


PASS_NAME = 'original_direct_head_tile_transport'
CONTRACT = 'ALIGNED_HEAD_SPLIT_MERGE_WHOLE_TILE_PERMUTATION_V1'
GEOMETRY_FIELDS = ('B', 'H', 'S', 'D', 'kind', 'direction')
SINGLE_DEVICE = dict(mesh=dict(x=1, y=1), offset=dict(x=0, y=0), chip_ids=[0], out=dict(global_id=0))


def _checked(identity):
    path = Path(identity['path'])
    if pin(path) != {key: identity[key] for key in ('path', 'sha256')}:
        raise ValueError(f'Original head-tile dependency changed: {path}')
    return path


def _geometry(row):
    return tuple(row[name] for name in GEOMETRY_FIELDS)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def source_signature(doc, target):
    """Keep the full typed objects and exact effect order, ignoring local tensor names."""
    root, = doc['programs']
    ports = {target['input_id']: 0, target['intermediate_id']: 1, target['output_id']: 2}
    start = target['operation']

    def locally_named(value):
        if isinstance(value, dict):
            if 'global_id' in value and 'desc' in value:
                return dict(value, global_id=ports.setdefault(value['global_id'], len(ports)))
            return {name: locally_named(field) for name, field in value.items()}
        if isinstance(value, list):
            return [locally_named(field) for field in value]
        return value

    operations = []
    for index in target['removed_operations']:
        op = root['operations'][index]
        operations.append([index - start, op['type_type'], locally_named(op['type'])])
    return sha256(_canonical(dict(schema_hash=doc['schema_hash'], operations=operations)).encode()).hexdigest()


def _sites(program, select, authority):
    used = {op['binary_id'] for block in program['blocks'].values()
            for op in block if op['kind'] == 'submit' and op['program'] == 0}
    for i, module in enumerate(program['modules']):
        if module['image']['binary_id'] not in used:
            continue
        doc = read(_checked(module['metadata']))
        if doc['schema_hash'] != authority['schema_hash'] or len(doc['programs']) != 1:
            continue
        root, = doc['programs']
        if root['private']:
            continue
        matches = [target for target in select(doc)
                   if _geometry(target) == _geometry(authority['geometry'])]
        if len(matches) != 1:
            continue
        target, = matches
        if source_signature(doc, target) != authority['source_signature']:
            continue
        # The current verified Source chain can reuse its existing logical device.
        devices = [op['type'] for op in root['operations'][:target['operation']]
                   if op['type_type'] == 'GetDeviceOp']
        if devices and devices[-1] == SINGLE_DEVICE:
            yield i, module, doc, target


def _component(export, authority):
    native, = [row for row in export['cases'] if row['geometry'] == authority['geometry']]
    native = dict(native)
    keys = ('image', 'metadata', 'component', 'execution', 'contract', 'actual_program')
    native.update({key: original_reference(native[key]) for key in keys})
    paths = {key: _checked(native[key]) for key in keys}
    result = read(paths['component'])
    receipt = read(paths['execution'])
    inputs = read(paths['contract'])['inputs']
    case, = [row for row in result['cases'] if row['geometry'] == native['geometry']]
    actual = read(paths['actual_program'])
    proof = case['proof']
    if (result['status'] != 'DIRECT_HEAD_TILE_TRANSPORT_NATIVE_COMPONENT_WORD_PASS;BF16_PHYSICAL_SIGNED_ZERO_PASS;MODEL_PENDING'
            or result['ATen_fallback'] or receipt['observed']['exit_code'] != 0
            or receipt['observed']['safety_event'] is not None or not receipt['source_runtime_inputs_unchanged']
            or not native['physical_BF16_negative_zero'] or not case['physical_signed_zero_seed_independently_verified']
            or native['geometry'] not in inputs['cases'] or case['geometry'] != actual['geometry']
            or not case['comparisons']
            or not all(row['bit_exact'] and row['finite'] for row in case['comparisons'].values())
            or [row['source'] for row in native['descriptor']['kernels']]
               != [row['cpp_source'] for row in actual['program']['kernels']]
            or proof['contract'] != CONTRACT or not proof['raw_word_transport'] or proof['numerical_compute']):
        raise ValueError('Original head-tile component loses its exact checked transport evidence')
    return native


def _link(tool, native, module, doc, target, directory):
    root, = doc['programs']
    operations = root['operations']
    source = operations[target['operation']]['type']['in']
    destination = operations[target['permutation_operation']]['type']['out']
    proof = dict(target, contract=CONTRACT, collapsed_input=source['desc']['shape'],
                 collapsed_output=[target['B'] * target['H'] * target['S'], target['D']],
                 selected_single_mesh_device=dict(mesh=[1, 1], offset=[0, 0], chip_ids=[0], global_id=0))
    raw = _checked(module['image'])
    binary = module['image']['binary_id']
    proof_path, candidate = directory/f'B{binary}.proof.json', directory/f'B{binary}.ttnn'
    save(proof_path, proof)
    result = subprocess.run([tool['helper']['path'], tool['schema']['path'], str(raw),
                             native['image']['path'], str(proof_path), str(candidate)],
                            check=True, capture_output=True, text=True, timeout=90)
    receipt = json.loads(result.stdout)
    if (not receipt['all_original_bytes_preserved']
            or candidate.read_bytes()[receipt['original_payload_offset']:] != raw.read_bytes()):
        raise ValueError('Original linker changed the preserved Source binary payload')
    return dict(original=module, image=dict(pin(candidate), binary_id=binary),
                target=target, proof=pin(proof_path), original_linker_receipt=receipt)


def _verify_overlay(original, candidate, target, native):
    old, = original['programs']
    new, = candidate['programs']
    excluded = ('operations',)
    if (candidate['schema_hash'] != original['schema_hash']
            or _canonical({k:v for k,v in old.items() if k not in excluded})
            != _canonical({k:v for k,v in new.items() if k not in excluded})):
        raise ValueError('Original head-tile linker changed the external module ABI')
    before, after = old['operations'], new['operations']
    removed, first = set(target['removed_operations']), target['operation']
    unchanged = [op for i, op in enumerate(before) if i not in removed]
    if _canonical(unchanged) != _canonical(after[:first] + after[first + 2:]):
        raise ValueError('Original head-tile linker changed non-target signed operations')
    empty, generic = after[first:first + 2]
    source = before[first]['type']['in']
    destination = before[target['permutation_operation']]['type']['out']
    dtype = target['kind']
    memory = destination['desc']['layout']['memory_desc']['memory_config']
    descriptor = dict(io_tensors=[source, destination], additional_args=[], additional_args_type=[],
                      program_type='ProgramDescriptor', program=native['descriptor'])
    if (empty['type_type'] != 'EmptyOp' or empty['type']['out'] != destination
            or empty['type']['shape'] != destination['desc']['shape']
            or empty['type']['dtype'] != dtype or empty['type']['layout'] != 'Tile'
            or empty['type']['memcfg'] != memory or empty['type']['device'] != SINGLE_DEVICE['out']
            or generic['type_type'] != 'GenericOp' or _canonical(generic['type']) != _canonical(descriptor)):
        raise ValueError('Original direct transport changed the typed input/output or device bindings')


def restore(program, *, source_root, directory, metadata_helper):
    """Replace only the proved private chain, preserving every outer schedule field."""
    if program['schema'] != 'experimental_compact_training_program_variants_v3' or program['trace_replay']:
        return None
    resource = pin(Path(__file__).parent/'resources/original-head-tile-transport.json')
    authority = read(resource['path'])
    if any(program['geometry'].get(axis) != authority['geometry'][axis] for axis in ('B', 'S')):
        return None

    def artifact(name):
        identity = authority[name]
        return original_reference(dict(identity, path=str(source_root / identity['path'])))

    selector = artifact('selector')
    _checked(selector)
    original = original_module('check_head_tile_transport_4675')
    if Path(original.__file__).resolve() != Path(selector['path']).resolve():
        raise ValueError('Original head-tile selector loaded from a different source')
    sites = list(_sites(program, original.select, authority))
    if not sites:
        return None

    export, build = artifact('export'), artifact('linker_build')
    native = _component(read(_checked(export)), authority)
    tool = read(_checked(build))
    for name in ('source', 'helper', 'header', 'schema', 'raw_clone'):
        tool[name] = original_reference(tool[name])
        _checked(tool[name])
    tool_dependencies = [tool[name] for name in ('source', 'helper', 'header', 'schema', 'raw_clone')]
    dependencies = [resource, selector, export, build, *tool_dependencies, metadata_helper]
    dependencies.extend(native[name] for name in ('image', 'metadata', 'component', 'execution', 'contract', 'actual_program'))

    from tt_finetune.native_compiler_metadata import extract

    directory.mkdir()
    changes = [_link(tool, native, module, document, target, directory)
               for _, module, document, target in sites]
    metadata = directory/'metadata'
    request = directory/'METADATA_REQUEST.json'
    save(request, dict(helper=metadata_helper, output=str(metadata), images=[row['image'] for row in changes]))
    extract(request)
    reports = read(metadata/'index.json')

    modules = list(program['modules'])
    for (position, _, document, target), change in zip(sites, changes, strict=True):
        identity = reports[change['image']['sha256']]
        _verify_overlay(document, read(_checked(identity)), target, native)
        modules[position] = dict(modules[position], image=change['image'], metadata=identity)
        change['metadata'] = identity

    review = directory/'REVIEW.json'
    save(review, dict(contract=CONTRACT, changed_modules=changes,
        implementation_dependencies=dependencies, all_outer_runtime_fields_unchanged=True,
        all_non_target_operations_signed_exact=True, external_module_abi_exact=True,
        component_qualification_only_current_full_step_pending=True))
    return dict(program, modules=modules), review
