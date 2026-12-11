"""Select existing dependency cuts by disposable output geometry, not model names.

The byte score selects cuts only. It is not a physical capacity estimate or
permission to free an owner: unchanged source dependency sets and the runtime's
real ownership mechanism remain authoritative.
"""
import argparse
import copy
import json
import math
from pathlib import Path
from exact_consumed_CPU_authority9153 import read, pin
from plan_streamed_owner_retirement_1678 import simulate


def output_bytes(desc):
    layout = desc['layout']['memory_desc']
    if layout['storage_type'] != 'Device':
        return 0
    item = {'BFloat16': 2, 'Float32': 4, 'Int32': 4, 'UInt32': 4,
            'Float16': 2, 'UInt16': 2, 'UInt8': 1}[layout['data_type']]
    shape = list(desc['shape'])
    tile = layout['tile_shape']
    for offset, width in ((1, tile['x']), (2, tile['y'])):
        if len(shape) >= offset:
            shape[-offset] = (shape[-offset] + width - 1) // width * width
    return math.prod(shape) * item


def select(program, threshold):
    assert type(threshold) is int and threshold > 0
    metadata = program['experimental_compile_load_lifetimes']['owner_policy']
    available = {(x['block'], x['before_event']): x for x in metadata['points']}
    existing = {(x['block'], x['before_event']): x
                for x in program['owner_completion_retirement']['points']}
    initial = {c for op in program['blocks']['initialization'] for c in op['outputs']}
    observer = program['experimental_owned_forward']
    pins = initial | set(observer['optimizer_state_cells']) | set(observer['final_optimizer_state_cells'])
    pins |= set(program['bootstrap_cache_input_cells_retained_through_device_close'])
    modules = {}
    for row in program['modules']:
        assert pin(row['metadata']['path']) == row['metadata']
        modules[row['image']['binary_id']] = read(row['metadata']['path'])['programs']
    added, scores = [], []
    for block in sorted({key[0] for key in available} - {'initialization'}):
        pending = {}
        for at, op in enumerate(program['blocks'][block]):
            key = block, at
            if key in existing:
                keep = set(existing[key]['keep_cells']) | pins
                pending = {c: n for c, n in pending.items() if c in keep}
            elif key in available and op['kind'] == 'submit':
                keep = set(available[key]['keep_cells']) | pins
                score = sum(n for c, n in pending.items() if c not in keep)
                if score >= threshold:
                    point = copy.deepcopy(available[key])
                    point.update(keep_cells=sorted(keep),
                                 reason='EXISTING_SOURCE_DEPENDENCY_CUT_SELECTED_BY_DEAD_OUTPUT_GEOMETRY')
                    added.append(point)
                    scores.append(dict(block=block, before_event=at,
                                       disposable_output_geometry_bytes=score))
                    pending = {c: n for c, n in pending.items() if c in keep}
            if op['kind'] == 'submit':
                outputs = modules[op['binary_id']][op['program']]['outputs']
                assert len(outputs) == len(op['outputs'])
                for cell, port in zip(op['outputs'], outputs, strict=True):
                    pending[cell] = output_bytes(port['desc'])
    return added, scores


def main():
    ap = argparse.ArgumentParser()
    for key in ('binding', 'output'):
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--interval-bytes', type=int, default=512 << 20)
    a = ap.parse_args()
    binding = read(a.binding)
    assert binding['program'] == pin(binding['program']['path'])
    original = read(binding['program']['path'])
    added, scores = select(original, a.interval_bytes)
    assert added
    new = copy.deepcopy(original)
    new['owner_completion_retirement']['points'] += added
    new['owner_completion_retirement']['points'].sort(key=lambda x: (x['block'], x['before_event']))
    flag = dict(contract='SOURCE_METADATA_DEPENDENCY_PRESSURE_CUTS_V1', interval_bytes=a.interval_bytes,
                added_points=added, selection_scores=scores,
                estimates_only_select_existing_dependency_cuts=True,
                all_initial_observer_opaque_and_periodic_roots_preserved=True,
                no_numerical_kernel_allocator_reserve_or_runtime_change=True)
    new['experimental_source_pressure_dependency_cuts'] = flag
    checks = [simulate(new, n) for n in (4, 5, 24, 65)]
    # Exercise a real future dependency, rather than merely dropping an unused observer.
    point = added[0]
    op = new['blocks'][point['block']][point['before_event']]
    victim = next(c for c in op['inputs'] if c in point['keep_cells'] and
                  c not in new['bootstrap_cache_input_cells_retained_through_device_close'])
    try:
        simulate(new, 5, (point['block'], point['before_event'], victim))
    except AssertionError as error:
        negative = dict(removed_future_input=victim, rejection=str(error))
    else:
        raise AssertionError('REMOVED_FUTURE_INPUT_WAS_NOT_REJECTED')
    inverse = copy.deepcopy(new)
    inverse.pop('experimental_source_pressure_dependency_cuts')
    inverse['owner_completion_retirement'] = original['owner_completion_retirement']
    assert inverse == original
    a.output.mkdir()
    (a.output / 'PROGRAM.json').open('x').write(json.dumps(new, indent=2) + '\n')
    proof = dict(status='EXISTING_DEPENDENCY_CUTS_SELECTED;ACTUAL_MEMORY_AND_NUMERICS_PENDING',
                 parent=pin(a.binding), program=pin(a.output / 'PROGRAM.json'),
                 selector=pin(__file__), added_count=len(added), scores=scores,
                 interval_bytes=a.interval_bytes, simulations=checks, negative=negative,
                 all_numerical_operations_and_original_owner_points_unchanged=True)
    (a.output / 'PRESSURE_CUT_PROOF.json').open('x').write(json.dumps(proof, indent=2) + '\n')
    binding.update(program=proof['program'], pressure_dependency_parent=pin(a.binding),
                   pressure_dependency_proof=pin(a.output / 'PRESSURE_CUT_PROOF.json'))
    (a.output / 'RESULT.json').open('x').write(json.dumps(binding, indent=2) + '\n')
    print('EXISTING_SOURCE_PRESSURE_CUTS_BOUND', len(added), 'HARDWARE_PENDING', flush=True)


if __name__ == '__main__':
    main()
