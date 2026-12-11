"""Bind original plural physical optimizer exports to their actual generation.

Metadata only: this neither creates optimizer values nor proves completion.
The unchanged source initializer owns restore; the C++ writer reads every
physical lane only after its actual terminal command queue has completed.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


CONTRACT = 'SOURCE_TYPED_FINAL_EXPORT_PARALLEL_PHI_OWNERS_BY_BLOCK_V1'
SCHEMA = 'plural_typed_optimizer_arenas_v1'


def _sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def final_source_body(program, steps):
    schedule = program['variant_schedule']
    startup = schedule['startup']
    if steps == 1:
        return 'first'
    if steps <= len(startup) + 1:
        return startup[steps - 2]['block']
    return schedule['cycle'][(steps - len(startup) - 2) % len(schedule['cycle'])]['block']


def bind_typed_terminal_owners(program, *, steps):
    """Validate the pinned source layout and select real final-export labels.

    All numerical bodies, initializers, phi bindings and state values remain
    unchanged. This only selects which already-existing final owners to read.
    """
    if 'public_optimizer_terminal_owners' in program:
        raise ValueError('Plural and singular Native terminal ownership are mutually exclusive')
    owner = program['public_typed_optimizer_terminal_owners']
    if (not isinstance(owner, dict) or owner.get('contract') != CONTRACT
            or owner.get('source_final_bindings_preserved') is not True
            or not _sha(owner.get('source_identity'))
            or not _sha(owner.get('terminal_layout_sha256'))):
        raise ValueError('Typed terminal owners need their complete original source binding')
    pin = owner.get('state_layout')
    if (not isinstance(pin, dict) or set(pin) != {'path', 'sha256'}
            or not isinstance(pin['path'], str) or not pin['path'] or not _sha(pin['sha256'])):
        raise ValueError('Typed terminal owners need a pinned source state layout')
    path = Path(pin['path']).resolve(strict=True)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin['sha256']:
        raise ValueError('Typed terminal source state layout identity changed')
    manifest = json.loads(raw)['source_typed_optimizer_lanes']
    if (not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA
            or manifest.get('source_identity') != owner['source_identity']
            or manifest.get('sha256') != owner['terminal_layout_sha256']
            or manifest.get('one_homogeneous_terminal_ABI_compatible') is not False):
        raise ValueError('Typed terminal source identity or canonical layout differs')
    unhashed = deepcopy(manifest)
    digest = unhashed.pop('sha256')
    if hashlib.sha256(json.dumps(unhashed, sort_keys=True).encode()).hexdigest() != digest:
        raise ValueError('Typed terminal canonical source manifest hash differs')
    lanes, expected = owner.get('lanes'), manifest.get('lanes')
    if (not isinstance(lanes, list) or not isinstance(expected, list)
            or len(lanes) < 2 or len(lanes) != len(expected)):
        raise ValueError('Typed terminal ownership must include every original precision lane')
    body = final_source_body(program, steps)
    bodies = {'first'} | {row['block'] for row in
        program['variant_schedule']['startup'] + program['variant_schedule']['cycle']}
    labels, names = [], []
    for index, (lane, source) in enumerate(zip(lanes, expected, strict=True)):
        if (not isinstance(lane, dict) or not isinstance(source, dict)
                or source.get('lane') != index or lane.get('lane') != index
                or source.get('tensor_key') != f'optimizer_state.lane_{index}'
                or any(lane.get(key) != source.get(key) for key in
                       ('tensor_key', 'dtype', 'shape', 'parameter_names'))
                or source.get('dtype') not in ('torch.bfloat16', 'torch.float32')
                or source.get('plane_order') != ['parameter', 'first_moment', 'second_moment']):
            raise ValueError('Typed terminal lane changes source precision, p/m/v planes or logical parameters')
        shape = source.get('shape')
        parameters = source.get('parameter_names')
        owners = lane.get('owners')
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(n) is not int for n in shape)
                or not 0 < shape[0] < 2**32 or shape[0] % 768 or shape[1] != 32
                or not isinstance(parameters, list) or not parameters
                or any(not isinstance(name, str) or not name for name in parameters)
                or not isinstance(owners, dict) or set(owners) != bodies
                or any(type(label) is not int or not 0 <= label < 2**64 for label in owners.values())):
            raise ValueError('Typed terminal physical shape or source body owner is incomplete')
        labels.append(owners[body])
        names.extend(parameters)
    order = manifest.get('source_global_parameter_order')
    if (len(set(labels)) != len(labels) or len(set(names)) != len(names)
            or not isinstance(order, list) or len(order) != len(names) or set(order) != set(names)):
        raise ValueError('Typed terminal lanes alias an owner or omit original parameters')
    initial = program.get('initial_optimizer_step', 0)
    if initial:
        resume = program.get('resume_identity') or {}
        if (resume.get('initial_optimizer_step') != initial
                or resume.get('typed_optimizer_layout') != dict(
                    schema=SCHEMA, source_identity=owner['source_identity'],
                    terminal_layout_sha256=owner['terminal_layout_sha256'])):
            raise ValueError('Typed resume source initializer is bound to a different physical layout')
    program['experimental_owned_forward']['final_optimizer_state_cells'] = labels
    return labels
