"""Original 1678 lifetime compiler and simulator shared by Fit.

The original Capture marker interface remains available. A linked Fit program
passes the final optimizer phase partitions instead of inferring those
boundaries from Source call IDs. Retirement and simulation are unchanged.
"""

from bisect import bisect_right

from .liveness import backward

SCHEMA = 'streamed_owner_completion_retirement_v1'


def compile_policy(program, capture=None, *, phase_partitions=None):
    assert not program['trace_replay'] and program['all_submit_inputs_MAY_READ_WRITE']
    assert program['no_physical_alias_or_readonly_credit']
    assert len(program['scalar_module']['definition']['HOST_counter_vector']) == 32
    if phase_partitions is None:
        markers = {m['label']: m['next_call'] for m in capture['markers']}
        begins = [(markers[f'step{i}_input_prepare_begin'], i) for i in range(1, 6)]
    pins = set(program['bootstrap_cache_input_cells_retained_through_device_close'])
    rows = [('first', program['completion_indices']['first'],
             program['completion_keep_cells']['first'])]
    rows += [(r['block'], r['completion_index'], r['completion_keep_cells'])
             for r in program['variant_schedule']['startup'] + program['variant_schedule']['cycle']]
    # The direct program omits the optional policy when it has no prior CQ
    # reads. If present, its explicit consumers still participate in liveness.
    old_points = program.get('pre_backward_completion_retirement', {'points': []})['points']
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
        if phase_partitions is None:
            source_begin = min(op['source_call'] for op in seq)
            source_step = begins[bisect_right([b[0] for b in begins], source_begin) - 1][1]
            optimizer_call = markers[f'step{source_step}_optimizer_begin']
            optimizer_index = next(i for i, op in enumerate(seq) if op['source_call'] >= optimizer_call)
        else:
            # The original phase compiler supplies this boundary after linking.
            # Synthetic Source call IDs can no longer locate the optimizer.
            optimizer, = [part for part in phase_partitions[block]
                          if part['phase'] == 'gradient_processing_clipping_and_AdamW']
            optimizer_index = optimizer['start_event']
        assert 0 < optimizer_index < completion
        boundaries = {optimizer_index: 'original_optimizer_phase_boundary'}
        previous = None
        owners = set()
        for index, op in enumerate(seq[:completion]):
            if 'initializer' not in op:
                continue
            initializer = program['initializers'][op['initializer']]
            if initializer['kind'] == 'source_defined_streamed_identity_v1':
                owner = initializer['layer']
            elif ('direct_placement_scope' in program
                  and initializer.get('source_protocol') == 'STREAMED_DESTINATION_IDENTITY_TAG_V1'
                  and initializer['kind'] == 'original_literal_prefix_zero_tail_v1'
                  and 'source_layer' in initializer):
                owner = initializer['source_layer']
            else:
                continue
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
    period = len(schedule['cycle'])
    cycle_start = None
    step = 1
    while step <= steps:
        # A complete, repeated cycle with the same live owners will make
        # the same transfers, retirements and validations. Use its exact
        # release count, and execute every non-periodic prefix and suffix.
        if period and step > prefix + period and (step - prefix - 1) % period == 0:
            remaining_cycles = (steps - step + 1) // period
            if remaining_cycles and cycle_start is not None and cells == cycle_start[0]:
                released += remaining_cycles * (released - cycle_start[1])
                step += remaining_cycles * period
                continue
            cycle_start = cells.copy(), released
        if step == 1:
            execute('first', program['completion_indices']['first'], program['completion_keep_cells']['first'])
        else:
            row = schedule['startup'][step - 2] if step <= prefix else schedule['cycle'][(step - prefix - 1) % len(schedule['cycle'])]
            bind(row['entry_bindings'] if step < prefix + len(schedule['cycle']) + 1 else row['bindings'])
            execute(row['block'], row['completion_index'], row['completion_keep_cells'])
        step += 1
    final = schedule['startup_final_bindings'] if steps == prefix else schedule['cycle'][(steps-prefix-1) % len(schedule['cycle'])]['final_bindings']
    bind(final)
    execute('finalization')
    return dict(steps=steps, maximum_defined_cells=maximum, final_cells=len(cells),
                retired_handles=released, all_future_inputs_phi_sources_and_cache_pins_available=True)
