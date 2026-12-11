"""Bind original 12401 completion points to Fit's stock preparation."""

import json
from math import prod

from .interface_owner_retirement import STOCK_LIFETIMES
from . import original_large_upload_selector as original
from .structural import pin, read

PROOF_KEY = 'original_prelaunch_large_upload_lifetimes'
UPLOAD_THRESHOLD_BYTES = 1 << 30  # Original 12401 CLI default.
SIMULATION_STEPS = (4, 5, 24, 65)


def _direct_initializer(program, creator, identity):
    if not isinstance(identity, str) or creator.get('initializer') != identity or 'dynamic_role' in creator:
        return False
    recipe = program['initializers'].get(identity)
    return (recipe is not None
            and recipe['bytes'] == creator['bytes'] == prod(creator['shape']) * creator['itemsize']
            and recipe.get('data_type_enum') == creator['data_type_enum']
            and recipe.get('itemsize') == creator['itemsize'])


def _select(program):
    lifetime = program.get(STOCK_LIFETIMES, {})
    direct = 'direct_placement_scope' in program
    if (program.get('trace_replay') is not False
            or program.get('all_submit_inputs_MAY_READ_WRITE') is not True
            or program.get('no_physical_alias_or_readonly_credit') is not True
            or program.get('pre_backward_completion_retirement', {}).get('points')
            or any(key in program for key in ('evaluation_schedule', 'terminal_evaluation',
                'checkpoint_schedule', 'geometry_variants', 'input_window_variants', 'source_execution_variants'))
            or lifetime.get('contract') != 'COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1'
            or lifetime.get('genuine_CQ_completion_before_release') is not True
            or lifetime.get('initial_snapshot_and_all_opaque_cache_pins_still_owned') is not True
            or lifetime.get('synchronized_warm_forward_completion_lifetimes')
            or direct and program['device_schedule']['mode'] != 'full_step_resident'):
        return program, []
    schedule = program['variant_schedule']
    if (lifetime['first_completion_keep_cells'] != program['completion_keep_cells']['first']
            or lifetime['variant_completion_keep_cells'] != {
                row['block']: row['completion_keep_cells'] for row in schedule['startup'] + schedule['cycle']}):
        return program, []
    if not __debug__:
        raise RuntimeError('Original large-upload lifetime checks require Python assertions')
    try:
        selected, added = original.candidate(
            program, UPLOAD_THRESHOLD_BYTES, identity_field='initializer' if direct else 'source_call')
    except AssertionError as error:
        # The original CLI expects an upload and asserts when none match.
        if error.args:
            raise
        return program, []
    for point in added:
        sequence = program['blocks'][point['block']]
        index = point['before_event']
        cell, = sequence[index]['inputs']
        definitions = [(i, op) for i, op in enumerate(sequence) if cell in op['outputs']]
        if (len(definitions) != 1 or definitions[0][0] >= index
                or definitions[0][1]['kind'] not in ('create_owned_host', 'create_borrowed_host')):
            return program, []
        _, creator = definitions[0]
        if direct and not _direct_initializer(program, creator, point['direct_initializer']):
            return program, []
        if not direct and creator['source_call'] != point['source_creator_call']:
            return program, []
    return selected, added


def prepare(program, *, directory):
    selected, added = _select(program)
    if not added:
        return program
    original_points = program[STOCK_LIFETIMES]['owner_policy']['points']
    simulation = dict(selected, owner_completion_retirement=selected[STOCK_LIFETIMES]['owner_policy'])
    simulation.setdefault('pre_backward_completion_retirement', dict(points=[]))
    checks = [original.simulate(simulation, count) for count in SIMULATION_STEPS]
    receipt = directory / 'ORIGINAL_LARGE_UPLOAD_LIFETIMES.json'
    with receipt.open('x') as stream:
        json.dump(dict(selector=pin(original.__file__), additions=added, simulations=checks,
            previous_point_order=[[point['block'], point['before_event']] for point in original_points]), stream, indent=2)
        stream.write('\n')
    return dict(selected, **{PROOF_KEY: pin(receipt)})


def verify(program):
    if 'direct_placement_scope' in program:
        from .preparation_lifetimes import decode_direct_lifetimes

        program = decode_direct_lifetimes(program)
    identity = program[PROOF_KEY]
    if pin(identity['path']) != identity:
        raise ValueError('Original large-upload lifetime proof changed')
    receipt = read(identity['path'])
    if (receipt['selector'] != pin(original.__file__) or
            tuple(row['steps'] for row in receipt['simulations']) != SIMULATION_STEPS or
            not all(row['all_future_inputs_phi_sources_and_cache_pins_available'] for row in receipt['simulations'])):
        raise ValueError('Original large-upload lifetime verification changed')
    lifetime = dict(program[STOCK_LIFETIMES])
    policy = lifetime['owner_policy']
    points = {(point['block'], point['before_event']): point for point in policy['points']}
    lifetime['owner_policy'] = dict(policy, points=[points[tuple(key)] for key in receipt['previous_point_order']])
    del lifetime['large_upload_completion_boundaries'], lifetime['large_upload_threshold_bytes']
    before = dict(program, **{STOCK_LIFETIMES: lifetime})
    del before[PROOF_KEY]
    candidate_program, added = _select(before)
    if dict(candidate_program, **{PROOF_KEY: identity}) != program or added != receipt['additions']:
        raise ValueError('Original large-upload lifetime selection did not reproduce')
    return before
