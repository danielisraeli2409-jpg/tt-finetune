"""Bound pending wrapper generations at actual streamed-owner transitions.

Reuse fixed-point liveness and the genuine CQ completion/retirement mechanism.
No numerical instruction, module, data, dtype, optimizer or RNG change. A small
private copy of the qualified counter input is read only for CQ completion;
it never becomes an input to the numerical training graph.
"""
import argparse
from bisect import bisect_right
import copy
import json
from pathlib import Path

from compile_variant_completion_liveness_685 import backward
from qualify_reporting_followup import sha, save

R = Path(__file__).resolve().parent
M = R / 'modular-compiled-training-20261028-001'
SCHEMA = 'streamed_owner_completion_retirement_v1'
read = lambda path: json.loads(Path(path).read_text())
pin = lambda path: dict(path=str(path), sha256=sha(path))


def compile_policy(program, capture):
    assert not program['trace_replay'] and program['all_submit_inputs_MAY_READ_WRITE']
    assert program['no_physical_alias_or_readonly_credit']
    assert len(program['scalar_module']['definition']['HOST_counter_vector']) == 32
    markers = {m['label']: m['next_call'] for m in capture['markers']}
    begins = [(markers[f'step{i}_input_prepare_begin'], i) for i in range(1, 6)]
    pins = set(program['bootstrap_cache_input_cells_retained_through_device_close'])
    rows = [('first', program['completion_indices']['first'],
             program['completion_keep_cells']['first'])]
    rows += [(r['block'], r['completion_index'], r['completion_keep_cells'])
             for r in program['variant_schedule']['startup'] + program['variant_schedule']['cycle']]
    old_points = program['pre_backward_completion_retirement']['points']
    points = []

    def keep_at(block, index, keep):
        seq = program['blocks'][block]
        live = backward(seq[index:], set(keep)) | pins
        # Existing out-of-graph CQ reads remain explicit consumers too.
        for old in old_points:
            if old['block'] == block and old['before_event'] >= index:
                live |= backward(seq[index:old['before_event']], {old['scalar_cell']})
        return sorted(live)

    initial_keep = keep_at('first', 0, program['completion_keep_cells']['first'])
    points.append(dict(block='initialization', before_event=len(program['blocks']['initialization']),
                       keep_cells=initial_keep, reason='initialization_generation_complete'))
    for block, completion, keep in rows:
        seq = program['blocks'][block]
        source_begin = min(op['source_call'] for op in seq)
        source_step = begins[bisect_right([b[0] for b in begins], source_begin) - 1][1]
        optimizer_call = markers[f'step{source_step}_optimizer_begin']
        optimizer_index = next(i for i, op in enumerate(seq) if op['source_call'] >= optimizer_call)
        assert 0 < optimizer_index < completion
        boundaries = {optimizer_index: 'original_optimizer_phase_boundary'}
        previous = None
        owners = set()
        for index, op in enumerate(seq[:completion]):
            if 'initializer' not in op:
                continue
            initializer = program['initializers'][op['initializer']]
            if initializer['kind'] != 'source_defined_streamed_identity_v1':
                continue
            owner = initializer['layer']
            assert type(owner) is int and 0 <= owner < 1 << 17
            owners.add(owner)
            if previous is not None and owner != previous:
                boundaries[index] = 'streamed_source_owner_transition'
            previous = owner
        assert len(owners) > 1, 'OWNER_REGIONS_NOT_REPRESENTED'
        for index, reason in sorted(boundaries.items()):
            assert 0 < index < completion
            points.append(dict(block=block, before_event=index,
                               keep_cells=keep_at(block, index, keep), reason=reason))
    return dict(schema=SCHEMA, anchor='private_qualified_counter_input_copy',
                anchor_shape=[32], anchor_dtype='Float32', anchor_bytes=128,
                anchor_untilize=False, anchor_blocking=True, points=points,
                no_training_graph_or_numerical_input_change=True,
                original_step_and_RNG_commit_boundaries_unchanged=True,
                all_opaque_bootstrap_cache_input_pins_retained=sorted(pins))


def simulate(program, steps, drop=None):
    cells, maximum, released = set(), 0, 0
    schedule = program['variant_schedule']
    prefix = 1 + len(schedule['startup'])
    new = {(p['block'], p['before_event']): p for p in program['owner_completion_retirement']['points']}
    old = {(p['block'], p['before_event']): p for p in program['pre_backward_completion_retirement']['points']}
    pins = set(program['bootstrap_cache_input_cells_retained_through_device_close'])

    def retire(keep):
        nonlocal released
        assert pins <= set(keep), 'OPAQUE_CACHE_PIN_REMOVED'
        released += len(cells - set(keep))
        cells.intersection_update(keep)

    def control(block, index):
        point = new.get((block, index))
        if point:
            keep = set(point['keep_cells'])
            if drop and drop[:2] == (block, index):
                keep.remove(drop[2])
            retire(keep)
        point = old.get((block, index))
        if point:
            assert point['scalar_cell'] in cells, 'MISSING_EXISTING_CQ_SCALAR'
            retire(point['keep_cells'])

    def execute(block, completion=None, keep=None):
        nonlocal maximum
        seq = program['blocks'][block]
        for index, op in enumerate(seq):
            control(block, index)
            assert set(op['inputs']) <= cells, ('MISSING_DECLARED_INPUT', block, index)
            cells.update(op['outputs'])
            maximum = max(maximum, len(cells))
            if index == completion:
                retire(keep)
        control(block, len(seq))

    def bind(bindings):
        assert all(b['kind'] == 'scalar' or b['source'] in cells for b in bindings), 'MISSING_PHI_SOURCE'
        cells.update(b['destination'] for b in bindings)

    execute('initialization')
    for step in range(1, steps + 1):
        if step == 1:
            execute('first', program['completion_indices']['first'], program['completion_keep_cells']['first'])
        else:
            row = schedule['startup'][step - 2] if step <= prefix else schedule['cycle'][(step - prefix - 1) % len(schedule['cycle'])]
            bind(row['entry_bindings'] if step < prefix + len(schedule['cycle']) + 1 else row['bindings'])
            execute(row['block'], row['completion_index'], row['completion_keep_cells'])
    final = schedule['startup_final_bindings'] if steps == prefix else schedule['cycle'][(steps-prefix-1) % len(schedule['cycle'])]['final_bindings']
    bind(final)
    execute('finalization')
    return dict(steps=steps, maximum_defined_cells=maximum, final_cells=len(cells),
                retired_handles=released, all_future_inputs_phi_sources_and_cache_pins_available=True)


def validate(base, run, program, build):
    from validate_normalized_phase_composition_1505 import validate as previous
    from build_streamed_owner_runtime_1679 import changes
    parent_pin = run['owner_retirement_parent_run']
    assert base.pin(parent_pin['path']) == parent_pin
    parent_run = base.read(parent_pin['path'])
    assert base.pin(parent_run['program']['path']) == parent_run['program']
    parent = base.read(parent_run['program']['path'])
    expected = copy.deepcopy(parent)
    capture = Path(run['candidate_capture']['path']).parent / 'LINEAGE_EVENTS_013.json'
    expected['owner_completion_retirement'] = compile_policy(parent, base.read(capture))
    assert expected == program
    parent_build_pin = build['owner_retirement_parent_build']
    assert base.pin(parent_build_pin['path']) == parent_build_pin
    parent_build = base.read(parent_build_pin['path'])
    source, _ = changes(Path(parent_build['source']['path']).read_text())
    assert source == Path(build['source']['path']).read_text()
    assert build['inverse_owner_retirement_rewrite_exact']
    paths = previous(base, parent_run, parent, parent_build)
    proof_pin = run['owner_retirement_proof']
    assert base.pin(proof_pin['path']) == proof_pin
    proof = base.read(proof_pin['path'])
    assert proof['program'] == run['program'] and proof['parent_run'] == parent_pin
    assert all(s['all_future_inputs_phi_sources_and_cache_pins_available'] for s in proof['simulations'])
    assert proof['missing_future_input_negative_rejected']
    return paths + [Path(__file__), R/'build_streamed_owner_runtime_1679.py',
                    Path(parent_pin['path']), Path(parent_run['program']['path']), capture,
                    Path(proof_pin['path']), Path(parent_build_pin['path']),
                    Path(parent_build['source']['path']), Path(build['source']['path'])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    run = read(args.run)
    assert pin(run['program']['path']) == run['program']
    parent = read(run['program']['path'])
    assert parent['original_numerical_payloads_modified'] is False
    capture = Path(run['candidate_capture']['path']).parent/'LINEAGE_EVENTS_013.json'
    program = copy.deepcopy(parent)
    program['owner_completion_retirement'] = compile_policy(parent, read(capture))
    simulations = [simulate(program, n) for n in sorted({1+len(program['variant_schedule']['startup']), 5, 24, 65})]
    point = program['owner_completion_retirement']['points'][0]
    victim = min(set(point['keep_cells']) - set(parent['bootstrap_cache_input_cells_retained_through_device_close']))
    try:
        simulate(program, 5, ('initialization', point['before_event'], victim))
    except AssertionError:
        pass
    else:
        raise AssertionError('REMOVED_FUTURE_INPUT_NOT_REJECTED')
    args.output.mkdir()
    save(args.output/'PROGRAM.json', program)
    proof = args.output/'OWNER_RETIREMENT_REVIEW.json'
    save(proof, dict(status='HOST_LIVENESS_ONLY;NOT_HARDWARE_OR_NUMERICAL_ACCEPTANCE',
                     parent_run=pin(args.run), parent_program=run['program'],
                     program=pin(args.output/'PROGRAM.json'), simulations=simulations,
                     missing_future_input_negative_rejected=True, producer=pin(Path(__file__)),
                     private_anchor_never_used_as_training_input=True,
                     actual_genuine_blocking_CQ_required_before_any_retirement=True))
    run.update(program=pin(args.output/'PROGRAM.json'), owner_retirement_parent_run=pin(args.run),
               owner_retirement_proof=pin(proof))
    save(args.output/'RUN.json', run)
    print('STREAMED_OWNER_RETIREMENT_HOST_READY', len(program['owner_completion_retirement']['points']),
          'points;all future reads preserved;hardware unqualified')


if __name__ == '__main__':
    main()
