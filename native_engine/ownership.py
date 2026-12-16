"""Original all-defined-owner binding with existing typed Source extensions.

The common owned-execution contract originates in
prepare_composite_owned_binding_6069.py. Existing Source input, periodic-body,
evaluation and typed-state adaptations are retained without numerical changes.
"""
from pathlib import Path
from hashlib import sha256
import json
import re
from .original_optimizer_loader import original_module
from .structural import read, pin
from .planning import device_module_clock
from .source_inputs import (source_input_prelude, input_preparation_end,
                            post_prepare_lookup_transport)


def select_streamed_identity_resets(program):
    """Allow the original runtime to compact eligible streamed reset owners."""
    if any(value.get('kind') in ('source_defined_streamed_identity_v1', 'source_defined_periodic_streamed_identity_v1')
           for value in program['initializers'].values()):
        program['experimental_compact_streamed_identity_resets'] = True


def reserve_fixed_optimizer_snapshots(program):
    """Keep the original fixed-geometry snapshot pool ahead of arena sizing."""
    if not any(key in program for key in (
            'geometry_variants', 'input_window_variants', 'source_execution_variants',
            'experimental_bounded_physical_phi_cycles')):
        program['experimental_owned_forward']['preallocate_persistent_state_phi_snapshots'] = True


def _owned_arena_boundary(program, failure, *, metadata=False):
    error = failure.get('error')
    phase = failure.get('phase')
    if (failure.get('status') != 'FAILED'
            or failure.get('device_close_failure_owners_quarantined') is not False
            or not isinstance(error, str) or not isinstance(phase, str)
            or not error.startswith('OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;')):
        return None
    stock = failure.get('compile_load_failure')
    if metadata:
        from .stock_metadata_workspace import COMPLETE_CONTRACT, FIELD

        if (not isinstance(stock, dict)
                or stock.get('contract') != 'ORIGINAL_STOCK_METADATA_PREPARATION_BOUNDARY_V1'
                or stock.get('genuine_CQ_drain') is not True
                or type(stock.get('numerical_submissions')) is not int
                or stock['numerical_submissions'] != 0 or stock.get('phase') != phase
                or program.get(FIELD, {}).get('contract') != COMPLETE_CONTRACT):
            return None
    elif stock is not None:
        return None
    match = re.fullmatch(r'step_[1-9][0-9]*_(first|startup_\d+|cycle_\d+)_(\d+)',
                         phase)
    if match is None:
        return None
    block, event = match[1], int(match[2])
    if block not in program['blocks'] or event >= len(program['blocks'][block]):
        return None
    return block, event


def original_dense_retirement_retry(program, failure, *, maximum_pending=None):
    """Use the original dense owner planner after a failed prelaunch allocation."""
    boundary = _owned_arena_boundary(program, failure)
    if boundary is None:
        return None
    planned = original_dense_retirement_at_boundary(program, boundary, maximum_pending=maximum_pending)
    if planned is None:
        return None
    candidate, receipt = planned
    return candidate, dict(receipt, failure=failure['error'], phase=failure['phase'])


def _direct_dense_destination_proof(program):
    """Identify original stable DPS wrappers split by Direct generation naming."""
    if ('direct_placement_scope' not in program
            or not any(item['kind'] == 'source_defined_dense_identity_v1'
                       for item in program['initializers'].values())):
        return None
    from collections import Counter

    modules = {item['image']['binary_id']: item['metadata'] for item in program['modules']}
    metadata = {}
    evidence = {}
    edges = {}
    schedule = program['variant_schedule']
    blocks = ['first', *(row['block'] for row in schedule['startup'] + schedule['cycle'])]
    for block in blocks:
        for event in program['blocks'][block]:
            if event['kind'] != 'submit' or len(set(event['outputs'])) == len(event['outputs']):
                continue
            identity = modules[event['binary_id']]
            path = identity['path']
            if path not in metadata:
                raw = Path(path).read_bytes()
                if sha256(raw).hexdigest() != identity['sha256']:
                    raise ValueError('Original dense destination metadata changed')
                metadata[path] = identity, json.loads(raw)['programs']
            if metadata[path][0] != identity:
                raise ValueError('Conflicting original dense destination metadata identities')
            entry = metadata[path][1][event['program']]
            inputs = list(zip(event['inputs'], entry['inputs'], strict=True))
            outputs = list(zip(event['outputs'], entry['outputs'], strict=True))
            counts = Counter(event['outputs'])
            repeated = {}
            for cell, port in outputs:
                if counts[cell] == 1:
                    continue
                identity_key = port['global_id'], port['desc']
                if repeated.setdefault(cell, identity_key) != identity_key:
                    raise ValueError('Repeated dense result changed its compiled tensor identity')
            for result, (global_id, descriptor) in repeated.items():
                # A functional repeated return has no declared DPS input and
                # supplies no owner edge. A matching shape alone is insufficient.
                matches = [cell for cell, port in inputs
                           if port['global_id'] == global_id and port['desc'] == descriptor]
                if (len(matches) != 1 or matches[0] == result
                        or descriptor['layout']['memory_desc']['storage_type'] != 'Device'):
                    continue
                previous = edges.setdefault(result, matches[0])
                if previous != matches[0]:
                    raise ValueError('Conflicting repeated dense destination producers')
                evidence[path] = identity
    if not edges:
        return None
    return (
        [dict(kind='cell', destination=result, source=original) for result, original in sorted(edges.items())],
        dict(contract='DIRECT_COMPILED_REPEATED_DPS_OWNER_PROVENANCE_V1',
             source=pin(__file__), selected_metadata=[evidence[path] for path in sorted(evidence)],
             descriptor_owner_edges=len(edges), no_cell_alias_or_physical_credit=True),
    )


def original_dense_retirement_at_boundary(program, boundary, *, maximum_pending=None):
    """Select the original owner cut before a caller's verified resource boundary."""
    from copy import deepcopy

    if (program['owner_completion_retirement']['points']
            or program.get('pre_backward_completion_retirement', {}).get('points')
            or program['variant_schedule']['retention'] != 'COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT'):
        return None
    block, event = boundary
    parent = deepcopy(program)
    del parent['owner_completion_retirement']
    parent.pop('pre_backward_completion_retirement', None)
    original = original_module("prepare_dense_owner_retirement_1910")
    phi_aware_transform = original_module("prepare_dense_owner_retirement_1920").transform

    def applicable(transform):
        densely_retired, selection = transform(parent, 1)
        prior = [point for point in densely_retired['owner_completion_retirement']['points']
                 if point['block'] == block and point['before_event'] <= event]
        counts = [len(row['owner_regions']) - 1 for row in selection['actual_regions']
                  if row['owner_regions']]
        return prior, counts

    transform = original.transform
    authority = transform
    destination_proof = None
    try:
        prior, counts = applicable(transform)
        if not prior:
            # The later original producer follows the explicit Phi/L1 layout
            # ownership edges into a recurrent body.
            transform = phi_aware_transform
            prior, counts = applicable(transform)
        authority = transform
        if not prior:
            proven = _direct_dense_destination_proof(parent)
            if proven is not None:
                edges, destination_proof = proven

                def with_compiled_destination_owners(value, pending):
                    schedule = value['variant_schedule']
                    # 1920's ownership walker consumes declared Phi edges.
                    # Feed compiler-proven provenance only to that analysis.
                    # Simulation and physical recording retain the exact real
                    # schedule, owner generations, reservations and aliases.
                    view = dict(value, variant_schedule=dict(schedule,
                        startup_final_bindings=[*schedule['startup_final_bindings'], *edges]))
                    selected, proof = phi_aware_transform(view, pending)
                    selected['variant_schedule'] = schedule
                    return selected, proof

                transform = with_compiled_destination_owners
                prior, counts = applicable(transform)
    except AssertionError:
        return None
    if not prior or not counts:
        return None
    # Use the least frequent original policy that places a boundary no later
    # than the real failing allocation, constrained by every observed body.
    pending = min(len(prior), min(counts))
    if maximum_pending is not None:
        pending = min(pending, maximum_pending)
    candidate, selection = transform(parent, pending)
    points = candidate['owner_completion_retirement']['points']
    if not any(point['block'] == block and point['before_event'] <= event for point in points):
        return None
    inverse = dict(candidate)
    inverse['owner_completion_retirement'] = program['owner_completion_retirement']
    if 'pre_backward_completion_retirement' in program:
        inverse['pre_backward_completion_retirement'] = program['pre_backward_completion_retirement']
    else:
        del inverse['pre_backward_completion_retirement']
    assert inverse == program, 'The original retirement pass may change only owner boundaries'
    from .preparation_lifetimes import simulate
    positive = [simulate(candidate, steps) for steps in (5, 24)]
    point = next(point for point in points if point['block'] == block
                 and point['before_event'] <= event)
    sequence = candidate['blocks'][block]
    required = set(sequence[point['before_event']]['inputs']) & set(point['keep_cells'])
    if not required:
        from .liveness import backward
        required = backward(sequence[point['before_event']:], set()) & set(point['keep_cells'])
    if not required:
        return None
    victim = (block, point['before_event'], min(required))
    try:
        simulate(candidate, 5, victim)
    except AssertionError as rejection:
        negative = str(rejection)
    else:
        raise ValueError('Original dense retirement did not reject a missing future input')
    from inspect import getfile
    receipt = dict(source=pin(getfile(authority)),
                   original_owner_selection=selection, simulations=positive,
                   removed_required_input=list(victim), negative=negative,
                   numerical_operations_and_reserves_unchanged=True,
                   actual_physical_fit_pending=True)
    if destination_proof is not None:
        receipt['compiled_destination_owner_provenance'] = destination_proof
    return candidate, receipt


def original_pre_backward_retirement_retry(program, failure=None):
    """Carry the original loss/backward cut into the device-owned retirement format."""
    from copy import deepcopy
    from inspect import getfile
    from .preparation_lifetimes import simulate

    original = original_module('plan_pre_backward_retirement_1491')

    boundary = _owned_arena_boundary(program, failure) if failure is not None else None
    ownership = program['owner_completion_retirement']
    if ((failure is not None and boundary is None) or ownership['points']
            or program.get('pre_backward_completion_retirement', {}).get('points')
            or program['variant_schedule']['retention'] != 'COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT'):
        return None
    schedule = program['variant_schedule']
    completions = [('first', program['completion_indices']['first'])]
    completions += [(row['block'], row['completion_index'])
                    for row in schedule['startup'] + schedule['cycle']]
    producers = {}
    for name, index in completions:
        sequence = program['blocks'][name]
        completion = sequence[index]
        if (completion['kind'] != 'to_host' or completion.get('blocking') is not True
                or len(completion['inputs']) != 1 or len(completion.get('readbacks', ())) != 1
                or completion['readbacks'][0]['shape'] != []):
            return None
        scalar, = completion['inputs']
        site = next((i for i in range(index - 1, -1, -1) if scalar in sequence[i]['outputs']), None)
        if site is None:
            return None
        producer = sequence[site]
        if producer is None or producer['kind'] != 'submit' or producer['program'] != 0:
            return None
        producers[name] = (site, producer['binary_id'])
    binary = producers['first'][1]
    selected = {bid for _, bid in producers.values()}
    policy_input = program
    if len(selected) > 1:
        # Fresh compilation gives exact first and recurring loss images
        # separate Binary identities. The original selector takes one
        # identity. Project only its verified call sites for selection.
        modules = {m['image']['binary_id']: m for m in program['modules']
                   if m['image']['binary_id'] in selected}
        if modules.keys() != selected:
            return None
        canonical = modules[binary]
        for module in modules.values():
            for key in ('image', 'metadata'):
                item = {k: v for k, v in module[key].items() if k != 'binary_id'}
                if item['sha256'] != canonical[key]['sha256'] or pin(item['path']) != item:
                    return None
        blocks = dict(program['blocks'])
        for name, (site, bid) in producers.items():
            if bid != binary:
                body = blocks[name].copy()
                body[site] = dict(body[site], binary_id=binary)
                blocks[name] = body
        policy_input = dict(program, blocks=blocks)
    try:
        phase_policy = original.policy(policy_input, binary)
    except (AssertionError, StopIteration):
        return None
    if boundary is None:
        affected = next((p for p in phase_policy['points'] if p['block'] == 'first'), None)
    else:
        block, event = boundary
        affected = next((p for p in phase_policy['points'] if p['block'] == block
                         and p['before_event'] <= event), None)
    if affected is None:
        return None
    # The same CQ boundary and keep set are already supported by the unified
    # runtime. Record device-ordered retirement without a new loss readback.
    points = [dict(block=p['block'], before_event=p['before_event'],
                   keep_cells=p['keep_cells'], reason='original_loss_to_backward_completion')
              for p in phase_policy['points']]
    candidate = dict(program, owner_completion_retirement=dict(ownership, points=points))
    simulation = dict(candidate)
    simulation.setdefault('pre_backward_completion_retirement', {'points': []})
    positive = [simulate(simulation, count) for count in (5, 24)]
    failed_block = affected['block']
    next_submit = candidate['blocks'][failed_block][affected['before_event']]
    required = sorted(set(next_submit['inputs']) & set(affected['keep_cells']))
    if not required:
        return None
    victim = (failed_block, affected['before_event'], required[0])
    try:
        simulate(simulation, 5, victim)
    except AssertionError as rejection:
        if rejection.args != (('MISSING_DECLARED_INPUT', failed_block, affected['before_event']),):
            raise
        negative = str(rejection)
    else:
        raise ValueError('Original loss/backward retirement accepted a missing future input')
    return candidate, dict(source=pin(getfile(original)), failure=(failure or {}).get('error'),
        phase=(failure or {}).get('phase'), selected_loss_producer_binary=binary,
        original_loss_backward_policy=phase_policy, device_owned_retirement_points=points,
        simulations=positive, removed_required_input=list(victim), negative=negative,
        numerical_operations_and_reserves_unchanged=True, actual_physical_fit_pending=True)


def refine_original_dense_retirement(parent, current, failure, *, tighten_interval=False):
    """Add original completion points for a measured arena boundary."""
    from copy import deepcopy
    from .preparation_lifetimes import simulate

    selected = original_dense_retirement_retry(parent, failure)
    if selected is None:
        return None
    proposed, receipt = selected
    policy = current["owner_completion_retirement"]
    existing = {(row["block"], row["before_event"]): row for row in policy["points"]}
    _, _, block_and_event = failure["phase"].split("_", 2)
    block, event = block_and_event.rsplit("_", 1)
    event = int(event)
    last_completion = max((index for name, index in existing
                           if name == block and index <= event), default=-1)
    if tighten_interval:
        regions = next(row["owner_regions"] for row in
                       receipt["original_owner_selection"]["actual_regions"] if row["block"] == block)
        outstanding = sum(last_completion <= row["before_event"] <= event for row in regions)
        if outstanding <= 1:
            return None
        selected = original_dense_retirement_retry(parent, failure, maximum_pending=outstanding - 1)
        if selected is None:
            return None
        proposed, receipt = selected
        receipt.update(last_completion_before_failure=last_completion,
                       source_regions_in_measured_interval=outstanding)
    combined = dict(existing)
    for row in proposed["owner_completion_retirement"]["points"]:
        key = (row["block"], row["before_event"])
        if key in combined and combined[key] != row:
            raise ValueError("Original owner completion proofs disagree")
        combined[key] = row
    bound = last_completion if tighten_interval else -1
    if not any(name == block and bound < index <= event
               for name, index in combined.keys() - existing.keys()):
        return None

    refined = deepcopy(current)
    refined["owner_completion_retirement"]["points"] = [
        combined[key] for key in sorted(combined)
    ]
    combined_simulations = [simulate(refined, steps) for steps in (5, 24)]
    victim = tuple(receipt["removed_required_input"])
    try:
        simulate(refined, 5, victim)
    except AssertionError as rejection:
        observed = rejection.args[0] if rejection.args else None
        if (not isinstance(observed, tuple) or len(observed) != 3
                or observed[:2] != ("MISSING_DECLARED_INPUT", victim[0])
                or observed[2] < victim[1]
                or victim[2] not in refined["blocks"][victim[0]][observed[2]]["inputs"]):
            raise
        negative = str(rejection)
    else:
        raise ValueError("Refined retirement accepted a missing future input")
    receipt.update(combined_simulations=combined_simulations, combined_negative=negative,
                   existing_completion_points_preserved=len(existing),
                   total_completion_points=len(combined))
    return refined, receipt


def _stock_dram_boundary(program, failure):
    from tt_finetune.memory import parse_tt_oom_boundary

    error = failure.get('error')
    phase = failure.get('phase')
    if (failure.get('status') != 'FAILED'
            or failure.get('device_close_failure_owners_quarantined') is not False
            or not isinstance(error, str) or not isinstance(phase, str)):
        return None
    boundary = parse_tt_oom_boundary(error)
    bank_request = re.search(r'across (\d+) banks, where each bank needs to store (\d+) B', error)
    match = re.fullmatch(r'step_[1-9][0-9]*_(first|startup_\d+|cycle_\d+)_(\d+)', phase)
    if not boundary or not bank_request or not match:
        return None
    banks, requested = map(int, bank_request.groups())
    block, event = match[1], int(match[2])
    if (banks != boundary['bank_count'] or banks * requested != boundary['request']
            or not boundary['largest'] < requested
            or block not in program['blocks'] or event >= len(program['blocks'][block])):
        return None
    return block, event, boundary


def original_pressure_retirement_retry(program, failure=None, *, interval_bytes=512 << 20):
    """Reuse the original dependency cuts after a verified fragmented allocation."""
    from copy import deepcopy

    error = (failure or {}).get('error')
    phase = (failure or {}).get('phase')
    if (program.get('schema') not in (
                'experimental_compact_training_program_variants_v3',
                'experimental_compact_native_device_template_scopes_v1',
            )
            or program.get('trace_replay') is not False
            or program.get('all_submit_inputs_MAY_READ_WRITE') is not True
            or program.get('no_physical_alias_or_readonly_credit') is not True
            or not program.get('experimental_compile_load_lifetimes', {}).get('owner_policy', {}).get('points')):
        return None
    existing = program['owner_completion_retirement']['points']
    if failure is None:
        boundary = None
    elif (failure.get('status') != 'FAILED'
          or failure.get('device_close_failure_owners_quarantined') is not False
          or not isinstance(error, str) or not isinstance(phase, str)):
        return None
    elif existing and (location := _owned_arena_boundary(program, failure)) is not None:
        block, event = location
        boundary = {key: int(value) for key, value in re.findall(r';([a-z_]+)=(\d+)', error)}
        requested = boundary.get('requested_aligned_per_bank', 0)
        if not 0 < boundary.get('largest_free_per_bank', 0) < requested <= boundary.get('free_per_bank', 0):
            return None
    else:
        location = _stock_dram_boundary(program, failure)
        if location is None:
            return None
        block, event, boundary = location
        if boundary['request'] > boundary['free_aggregate_bytes']:
            return None

    original = original_module('prepare_pressure_dependency_cuts9816')

    from .preparation_lifetimes import decode_direct_lifetimes, simulate

    # The original selector consumes explicit keep sets. Leave the runtime
    # representation intact when applying and verifying the selected cuts.
    points, scores = original.select(decode_direct_lifetimes(program), interval_bytes)
    if failure is None:
        preceding = [p for p in points if p['block'] == 'first']
    else:
        previous = max((p['before_event'] for p in existing if p['block'] == block and p['before_event'] <= event), default=-1)
        preceding = [p for p in points if p['block'] == block and previous < p['before_event'] <= event]
    if not preceding:
        return None
    candidate = deepcopy(program)
    candidate['owner_completion_retirement']['points'] = sorted(
        existing + points, key=lambda point: (point['block'], point['before_event']))
    simulation = dict(candidate)
    simulation.setdefault('pre_backward_completion_retirement', {'points': []})
    positive = [simulate(simulation, steps) for steps in (5, 24)]
    point = preceding[-1]
    block = point['block']
    inputs = candidate['blocks'][block][point['before_event']]['inputs']
    pins = set(candidate['bootstrap_cache_input_cells_retained_through_device_close'])
    required = set(inputs) & set(point['keep_cells']) - pins
    if not required:
        return None
    victim = (block, point['before_event'], min(required))
    try:
        simulate(simulation, 5, victim)
    except AssertionError as rejection:
        if not rejection.args or rejection.args[0] != ('MISSING_DECLARED_INPUT', *victim[:2]):
            raise
        negative = str(rejection)
    else:
        raise ValueError('Original pressure cuts did not reject a missing future input')
    receipt = dict(source=pin(original.__file__), failure=boundary, phase=phase,
                   original_interval_bytes=interval_bytes, selection_scores=scores,
                   simulations=positive, removed_required_input=list(victim), negative=negative,
                   numerical_operations_and_reserves_unchanged=True,
                   actual_physical_fit_pending=True)
    return candidate, receipt


def _original_streamed_source_points(program):
    policy = program['owner_completion_retirement']
    current = {(p['block'], p['before_event']) for p in policy['points']}
    owners = program['experimental_owned_forward']
    pins = {cell for op in program['blocks']['initialization'] for cell in op['outputs']}
    pins.update(owners['optimizer_state_cells'], owners['final_optimizer_state_cells'],
                program['bootstrap_cache_input_cells_retained_through_device_close'])
    active = {'first'}
    for part in ('startup', 'cycle'):
        active.update(v['block'] for v in program['variant_schedule'][part])
    points = [
        dict(p, keep_cells=sorted(set(p['keep_cells']) | pins))
        for p in program['experimental_compile_load_lifetimes']['owner_policy']['points']
        if p['block'] in active
        and (p['block'], p['before_event']) not in current
        and p['reason'] == 'streamed_source_owner_transition'
        and p['before_event'] < len(program['blocks'][p['block']])
        and program['blocks'][p['block']][p['before_event']]['kind'] == 'create_borrowed_host'
    ]
    return current, pins, points


def _verify_original_streamed_source_retry(program, points, selected, pins, **evidence):
    from .liveness import backward
    from .preparation_lifetimes import simulate

    policy = program['owner_completion_retirement']
    combined = sorted(policy['points'] + points, key=lambda p: (p['block'], p['before_event']))
    candidate = dict(program, owner_completion_retirement=dict(policy, points=combined))
    simulation = dict(candidate)
    simulation.setdefault('pre_backward_completion_retirement', {'points': []})
    positive = [simulate(simulation, steps) for steps in (5, 24)]
    block = selected['block']
    at = selected['before_event']
    sequence = program['blocks'][block]
    required = backward(sequence[at:], set()) & set(selected['keep_cells']) - pins
    if not required:
        return None
    victim = (block, at, min(required))
    try:
        simulate(simulation, 5, victim)
    except AssertionError as error:
        missing = error.args[0]
        if (not isinstance(missing, tuple) or len(missing) != 3
                or missing[:2] != ('MISSING_DECLARED_INPUT', block)
                or missing[2] < at or victim[2] not in sequence[missing[2]]['inputs']):
            raise
        negative = str(error)
    else:
        raise ValueError('Original source owner cut accepted a missing future input')
    return candidate, dict(
        source=pin(__file__), selected=selected, existing_completion_points_preserved=len(policy['points']),
        additional_source_transitions=len(points), simulations=positive,
        removed_required_input=list(victim), negative=negative,
        numerical_operations_and_reserves_unchanged=True, actual_physical_fit_pending=True, **evidence)


def _measured_source_tilize(program, block, event, failure, allocation):
    output_bytes = original_module('prepare_pressure_dependency_cuts9816').output_bytes
    from .source_prefix_initialization import _first_use_sites

    operation = program['blocks'][block][event]
    error = failure['error']
    padded = 'TilizeWithValPaddingDeviceOperation::create_output_tensors' in error
    aligned = 'TilizeDeviceOperation::create_output_tensors' in error
    if (operation['kind'] != 'toLayout' or allocation['request'] > allocation['free_aggregate_bytes']
            or 'LayoutConverter::handleHostInputLayoutNoTypecast' not in error or padded == aligned):
        return None
    creator = next((source for name, index, source in _first_use_sites(program, 1)
                    if (name, index) == (block, event)), None)
    if creator is None:
        return None
    layout = next(row for row in program['layouts'] if row['label'] == operation['layout'])
    metadata = next(row['metadata'] for row in program['modules']
                    if row['image']['binary_id'] == layout['binary_id'])
    if pin(metadata['path']) != metadata:
        raise ValueError('Original allocation layout metadata changed')
    target = read(metadata['path'])['programs'][layout['program']]['inputs'][layout['port']]['desc']
    memory = target['layout']['memory_desc']
    dtype = {0: 'Float32', 2: 'BFloat16'}.get(creator['data_type_enum'])
    if (dtype is None or target['shape'] != creator['shape'] or memory['data_type'] != dtype
            or memory['storage_type'] != 'Device' or target['shard_status'] != 'Unsharded'
            or memory['memory_config'] != dict(tensor_memory_layout='Interleaved', buffer_type='DRAM')
            or output_bytes(target) != allocation['request']
            or (padded and creator['bytes'] >= allocation['request'])
            or (aligned and creator['bytes'] != allocation['request'])):
        return None
    return dict(conversion_source_call=operation['source_call'], initializer_source_call=creator['source_call'],
                initializer=creator['initializer'], layout=layout, metadata=metadata,
                logical_source_bytes=creator['bytes'], padded_device_bytes=allocation['request'])


def _stock_compile_load_runtime(failure):
    error = failure.get('error')
    runtime = failure.get('prepared_program_worker', {}).get('runtime')
    if not isinstance(error, str) or not runtime:
        return None
    boundary = failure.get('compile_load_failure')
    if boundary is not None:
        if (failure.get('status') != 'FAILED' or failure.get('device_close_failure_owners_quarantined') is not False
                or not isinstance(boundary, dict)
                or boundary.get('contract') != 'ORIGINAL_STOCK_METADATA_PREPARATION_BOUNDARY_V1'
                or not failure.get('phase') or boundary.get('phase') != failure['phase']
                or boundary.get('genuine_CQ_drain') is not True
                or type(boundary.get('numerical_submissions')) is not int
                or boundary['numerical_submissions'] != 0):
            return None
    elif f"{runtime['path']}(tt_modular_run_compact_training_v2+0xdc07)" not in error:
        # Archived runtimes may have only the original pinned return address.
        return None
    runtime_identity = pin(runtime['path'])
    if runtime_identity['sha256'] != runtime['sha256']:
        raise ValueError('Measured compile/load runtime changed')
    return runtime_identity


def _measured_device_untilize(program, block, event, failure, allocation):
    output_bytes = original_module('prepare_pressure_dependency_cuts9816').output_bytes

    # The stock allocator checks contiguous space on each bank.
    sequence = program['blocks'][block]
    operation = sequence[event]
    error = failure['error']
    if (operation['kind'] != 'toLayout' or len(operation['inputs']) != 1
            or len(operation['outputs']) != 1
            or 'UntilizeDeviceOperation::create_output_tensors' not in error
            or 'LayoutConverter::handleDeviceInputLayoutNoTypecast' not in error
            or 'tt::runtime::toLayout(' not in error):
        return None
    runtime_identity = _stock_compile_load_runtime(failure)
    if runtime_identity is None:
        return None
    cell, = operation['inputs']
    producer_index = next((i for i in range(event - 1, -1, -1)
                           if cell in sequence[i]['outputs']), None)
    if producer_index is None:
        return None
    producer = sequence[producer_index]
    if producer['kind'] != 'submit' or producer['outputs'].count(cell) != 1:
        return None
    port = producer['outputs'].index(cell)
    layout = next(row for row in program['layouts'] if row['label'] == operation['layout'])
    metadata = {row['image']['binary_id']: row['metadata'] for row in program['modules']}
    source_pin, target_pin = metadata[producer['binary_id']], metadata[layout['binary_id']]
    for item in (source_pin, target_pin):
        if pin(item['path']) != item:
            raise ValueError('Measured untilize ABI metadata changed')
    source_ports = read(source_pin['path'])['programs'][producer['program']]['outputs']
    if len(source_ports) != len(producer['outputs']):
        return None
    source = source_ports[port]['desc']
    target = read(target_pin['path'])['programs'][layout['program']]['inputs'][layout['port']]['desc']
    memory = source['layout']['memory_desc']
    if (source['shard_status'] != 'Unsharded' or source['shape'] != source['local_shape']
            or source['mesh_shape'] != [1, 1] or memory['storage_type'] != 'Device'
            or memory['data_type'] not in ('BFloat16', 'Float32')
            or memory['memory_config'] != dict(tensor_memory_layout='Interleaved', buffer_type='DRAM')
            or memory['tile_shape'] != dict(y=32, x=32)):
        return None
    expected_layout = dict(source['layout'], memory_desc=dict(memory, tile_shape=dict(y=1, x=1)))
    if (target != dict(source, layout=expected_layout)
            or output_bytes(source) != allocation['request'] or output_bytes(target) != allocation['request']):
        return None
    return dict(conversion_source_call=operation['source_call'], producer_source_call=producer['source_call'],
                producer_event=producer_index, producer_binary=producer['binary_id'],
                producer_program=producer['program'], producer_output_port=port, input_cell=cell,
                source_descriptor=source, target_descriptor=target, layout=layout,
                source_metadata=source_pin, target_metadata=target_pin, runtime=runtime_identity)


def original_metadata_allocator_retirement_retry(program, failure, *, repeated_template=None):
    """Use the original compile/load owner drain at a measured SDK failure."""
    from .preparation_lifetimes import suffix_keeps

    boundary = _stock_dram_boundary(program, failure)
    metadata = program.get('experimental_compile_load_lifetimes', {})
    if (boundary is None or program.get('trace_replay') is not False
            or not program.get('all_submit_inputs_MAY_READ_WRITE')
            or not program.get('no_physical_alias_or_readonly_credit')
            or metadata.get('contract') != 'COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1'
            or metadata.get('genuine_CQ_completion_before_release') is not True
            or 'experimental_compiled_workspace_offsets' in program):
        return None
    block, failed_event, observed = boundary
    sequence = program['blocks'][block]
    evidence = {}
    reason = 'measured_compile_load_completion_before_submit'
    if sequence[failed_event]['kind'] != 'submit':
        from inspect import getfile
        output_bytes = original_module('prepare_pressure_dependency_cuts9816').output_bytes

        conversion = _measured_source_tilize(program, block, failed_event, failure, observed)
        if conversion is not None:
            evidence['measured_source_tilize'] = conversion
            evidence['workspace_dependencies'] = [pin(getfile(output_bytes)), conversion['metadata']]
            reason = 'measured_compile_load_completion_before_source_tilize'
        else:
            conversion = _measured_device_untilize(program, block, failed_event, failure, observed)
            if conversion is None:
                return None
            evidence['measured_device_untilize'] = conversion
            evidence['workspace_dependencies'] = [pin(getfile(output_bytes)), conversion['source_metadata'],
                                                  conversion['target_metadata'], conversion['runtime']]
            reason = 'measured_compile_load_completion_before_device_untilize'
    policy = metadata['owner_policy']
    preceding = [point['before_event'] for point in policy['points']
                 if point['block'] == block and point['before_event'] <= failed_event]
    if not preceding or max(preceding) == failed_event:
        return None
    completion_keeps = {'first': metadata['first_completion_keep_cells'],
                        **metadata['variant_completion_keep_cells']}
    if block not in completion_keeps:
        return None
    pins = set(program['bootstrap_cache_input_cells_retained_through_device_close'])
    pins.update(metadata.get('initialization_observer_roots', ()))
    repeated = None
    if repeated_template is not None and sequence[failed_event]['kind'] == 'submit':
        from .repeated_preparation_retirement import repeated_stock_submit_sites

        repeated = repeated_stock_submit_sites(program, failure, repeated_template, block, failed_event)
    sites = {block: {failed_event}}
    if repeated:
        for name, event in repeated['matched_sites']:
            sites.setdefault(name, set()).add(event)
        evidence['repeated_stock_submit'] = repeated
        evidence['workspace_dependencies'] = [repeated[key] for key in (
            'implementation', 'previous_template', 'previous_failure', 'previous_empty_updates')]
    previous = program.get('pre_backward_completion_retirement', {}).get('points', ())
    points = []
    for name, events in sorted(sites.items()):
        past = [point for point in previous if point['block'] == name]
        keeps = suffix_keeps(program['blocks'][name], completion_keeps[name], pins, past, events)
        for event in sorted(events):
            cut_reason = (reason if (name, event) == (block, failed_event)
                          else 'matching_compile_load_completion_before_submit')
            points.append(dict(block=name, before_event=event, keep_cells=keeps[event], reason=cut_reason))
    selected, = [point for point in points if (point['block'], point['before_event']) == (block, failed_event)]
    simulation = dict(program, owner_completion_retirement=policy)
    checked = _verify_original_streamed_source_retry(
        simulation, points, selected, pins, phase=failure['phase'], failure=observed,
        preceding_metadata_completion=max(preceding), recorded_training_ownership_unchanged=True,
        physical_reclaimed_bytes_unmeasured=True, **evidence)
    if checked is None:
        return None
    plan, proof = checked
    return dict(program, experimental_compile_load_lifetimes=dict(
        metadata, owner_policy=plan['owner_completion_retirement'])), proof


def warm_forward_allocator_boundary(program, failure, worker_log):
    boundary = _stock_dram_boundary(program, failure)
    end = program.get('experimental_owned_forward', {}).get('end_event_exclusive')
    if (boundary is None or worker_log is None or type(end) is not int
            or boundary[0] != 'first' or boundary[1] >= end
            or failure['phase'] != f'step_1_first_{boundary[1]}'):
        return None
    if pin(worker_log['path']) != worker_log:
        raise ValueError('Native preparation worker log changed')
    log = Path(worker_log['path']).read_text(errors='replace')
    l1_marker = log.find('\nPRIVATE_L1_PREPARATION_REQUESTS ')
    allocator_error = next((line for line in failure['error'].splitlines()
                            if line.startswith('Out of Memory:')), '')
    if (l1_marker < 0 or not allocator_error or allocator_error not in log[l1_marker:]
            or '\nPRELAUNCH_MEMORY ' in log[l1_marker:]):
        return None
    return boundary, end


def original_warm_forward_retirement_retry(program, failure, worker_log):
    """Use the existing compile/load keep sets in the real forward check only."""
    from .preparation_lifetimes import suffix_keeps

    observed = warm_forward_allocator_boundary(program, failure, worker_log)
    if observed is None:
        return None
    (_, event, memory), end = observed
    policy = program.get('experimental_compile_load_lifetimes', {})
    if (policy.get('contract') != 'COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1'
            or policy.get('genuine_CQ_completion_before_release') is not True
            or policy.get('synchronized_warm_forward_completion_lifetimes')
            or program.get('trace_replay') is not False
            or program.get('no_physical_alias_or_readonly_credit') is not True
            or program.get('all_submit_inputs_MAY_READ_WRITE') is not True):
        return None
    keep_at = {point['before_event']: set(point['keep_cells'])
               for point in policy['owner_policy']['points']
               if point['block'] == 'first' and point['before_event'] <= end}
    if not any(index <= event for index in keep_at):
        return None
    observers = set(program['experimental_owned_forward']['output_labels'])
    pins = set(program['bootstrap_cache_input_cells_retained_through_device_close'])
    prefix = program['blocks']['first'][:end]
    old_points = [point for point in program.get('pre_backward_completion_retirement', {}).get('points', ())
                  if point['block'] == 'first' and point['before_event'] <= end]
    required = suffix_keeps(prefix, observers, pins, old_points, keep_at)
    if any(not set(labels) <= keep_at[index] for index, labels in required.items()):
        return None
    candidate = dict(program, experimental_compile_load_lifetimes=dict(
        policy, synchronized_warm_forward_completion_lifetimes=True))
    return candidate, dict(source=pin(__file__), phase=failure['phase'], failure=memory,
                           workspace_dependencies=[worker_log], warm_prefix_events=end,
                           source_keep_points=sorted(keep_at), original_warm_observers_preserved=sorted(observers),
                           genuine_queue_completion_required=True, actual_physical_fit_pending=True,
                           numerical_operations_and_reserves_unchanged=True,
                           recorded_training_ownership_unchanged=True)


def original_capacity_dependency_retirement_retry(program, failure):
    """Apply existing source owner cuts after observed live arena exhaustion."""
    from collections import defaultdict

    boundary = _owned_arena_boundary(program, failure)
    source = failure.get('allocator_failure_snapshot')
    source_policy = program.get('experimental_compile_load_lifetimes', {}).get('owner_policy')
    if (boundary is None or source is None or source_policy is None
            or 'experimental_device_prefix_initializers' not in program
            or 'experimental_compiled_workspace_offsets' in program):
        return None
    block, failed_event = boundary
    fields = {k: int(v) for k, v in re.findall(r';([a-z_]+)=(\d+)', failure['error'])}
    request = fields['requested_aligned_per_bank']
    if request <= fields['free_per_bank']:
        return None
    if pin(source['path']) != source:
        raise ValueError('Measured workspace ownership snapshot changed')
    snapshot = read(source['path'])
    roots = snapshot['physical_segments_base_and_per_bank_bytes']
    if (len(roots) != fields['segments']
            or sum(size for _, size in roots) != fields['reserved_per_bank']):
        raise ValueError('Workspace roots do not match the measured failure')
    kinds = snapshot['allocation_receipt_kind']
    live, bound = {}, defaultdict(list)
    for row in snapshot['allocation_receipts']:
        allocation = dict(zip(snapshot['allocation_receipt_columns'], row, strict=True))
        generation = tuple(allocation[k] for k in ('segment', 'address_per_bank', 'generation'))
        if allocation['kind'] == kinds['allocate']:
            live[generation] = allocation
        elif allocation['kind'] == kinds['retire']:
            del live[generation]
        elif allocation['kind'] == kinds['bind_cell']:
            bound[generation].append(allocation)
    if (len(live) != fields['live_buffers']
            or sum(a['bytes_per_bank'] for a in live.values()) != fields['live_per_bank']):
        raise ValueError('Workspace owners do not match the measured live arena')

    current, pins, points = _original_streamed_source_points(program)
    block_id = snapshot['allocation_receipt_blocks'].get(block)
    failed_update = int(failure['phase'].split('_')[1])
    if block_id is None:
        return None
    last = max((at for name, at in current if name == block and at <= failed_event), default=-1)
    selected = None
    for point in points:
        at = point['before_event']
        if point['block'] != block or not last < at <= failed_event:
            continue
        keep = set(point['keep_cells'])
        # Attributed ranges guide selection. Device completion and the real
        # allocator still determine whether any range can retire or be reused.
        attributed = sum(
            a['bytes_per_bank'] for g, a in live.items()
            if a['block'] == block_id and a['step'] == failed_update and a['event'] < at
            and bound[g] and all(
                v['block'] == block_id and v['step'] == failed_update
                and v['event'] < at and v['cell'] not in keep for v in bound[g])
        )
        if attributed >= request:
            selected = point, attributed
            break
    if selected is None:
        return None
    point, attributed = selected
    return _verify_original_streamed_source_retry(
        program, points, point, pins, workspace_dependencies=(source,), phase=failure['phase'],
        failure=failure['error'], attributed_bytes_per_bank=attributed)


def prepare_finite_reset_retirement(program):
    """Compose original completion points with their finite reset schedule."""
    if 'experimental_epoch_disjoint_reset_targets' not in program:
        return program
    loss_boundary = original_pre_backward_retirement_retry(program)
    if loss_boundary is None:
        return program
    candidate, loss_receipt = loss_boundary
    pressure_boundary = original_pressure_retirement_retry(candidate)
    checks = [loss_receipt]
    if pressure_boundary is not None:
        candidate, pressure_receipt = pressure_boundary
        checks.append(pressure_receipt)
    return dict(candidate, original_finite_reset_owner_retirement=checks)


def original_paged_phase_partitions(program, blocks, names, recording):
    """Reuse measured Source windows only for the same ordered instruction ABI."""
    authority = recording['measured_source_windows']
    if set(authority) != set(blocks):
        raise ValueError('Original paged Source windows describe different training bodies')
    partitions = {}
    for block in blocks:
        sequence = program['blocks'][block]
        abi = [(op['kind'], op['source_call'], op.get('binary_id'), op.get('program'),
                len(op['inputs']), len(op['outputs'])) for op in sequence]
        identity = sha256(json.dumps(abi, separators=(',', ':')).encode()).hexdigest()
        verified = authority[block]
        cuts = verified['cuts']
        if (identity != verified['ordered_instruction_abi_sha256'] or cuts[0] != 0
                or cuts[-1] != len(sequence) or len(cuts) != len(names)+1
                or not all(left < right for left, right in zip(cuts, cuts[1:]))):
            raise ValueError(f'Original measured Source windows did not reproduce for {block}')
        partitions[block] = [dict(phase=name, start_event=left, end_event_exclusive=right)
            for name,left,right in zip(names,cuts[:-1],cuts[1:],strict=True)]
    return partitions


def bind_original_paged_input_observer(program, geometry, *, optional=False):
    """Bind the original runtime's typed embedding-input snapshot."""
    # Original bind_original_input_diagnostic_7173.py. The snapshot
    # describes the numerical module's input port after the source conversion.
    forward = program['experimental_owned_forward']
    end = forward['end_event_exclusive']
    label, = forward['output_labels']
    event = program['blocks']['first'][end - 1]
    if (event['kind'] != 'toLayout' or event['outputs'] != [label]
            or program.get('experimental_exploratory_normalized_owned_binding', {}).get('contract')
            != 'EXPLICIT_PERFORMANCE_ONLY_NORMALIZED_OWNED_V1'):
        if optional:
            return None
        raise ValueError('Original bounded embedding observer has a different input boundary')
    layout, = (row for row in program['layouts'] if row['label'] == event['layout'])
    module, = (row for row in program['modules'] if row['image']['binary_id'] == layout['binary_id'])
    metadata = module['metadata']
    if pin(metadata['path']) != metadata:
        raise ValueError('Original bounded embedding observer metadata changed')
    descriptor = read(metadata['path'])['programs'][layout['program']]['inputs'][layout['port']]['desc']
    memory = descriptor['layout']['memory_desc']
    if (descriptor['shape'][:2] != [geometry['B'], geometry['S']]
            or memory['storage_type'] != 'Device' or memory['data_type'] != 'BFloat16'):
        if optional:
            return None
        raise ValueError('Original bounded embedding observer has a different source input descriptor')
    diagnostic = dict(
        contract='SOURCE_EXACT_MODULE_INPUT_DIAGNOSTIC_ONLY_V1',
        boundary_scope='EMBEDDING_INPUT_ONLY;NOT_DECODER_FORWARD_OR_GRADIENT_ACCURACY',
        end_event_exclusive=end, label=label, original_input_descriptor=descriptor)
    program['experimental_original_input_port_diagnostic'] = diagnostic
    return diagnostic


def owned_program(program,plan,lookup_path,directory):
    """Use the existing all-defined-owner contract; no early reuse credit."""
    from bisect import bisect_right
    from .structural import terminal_state_port
    directory=Path(directory)
    modules={x['image']['binary_id']:read(x['metadata']['path'])for x in program['modules']}
    names=('forward','head_loss_and_top_gradient','backward_with_rematerialization','gradient_processing_clipping_and_AdamW')
    if 'input_window_variants'in program:
        assert 'optimizer_update_windows'in plan,'Window phases require actual Source update metadata'
        names=('first_microbatch_forward','first_microbatch_head_loss_and_top_gradient',
            'first_backward_and_remaining_microbatch_training_accumulation','gradient_processing_clipping_and_AdamW')
        program['source_phase_label_contract']='ORDERED_MICROBATCH_SOURCE_REGIONS_V1'

    source_markers={x['label']:x['next_call']for x in read(plan['original_capture']['path'])['markers']}
    beginnings=sorted((v,int(k.split('_')[0][4:]))for k,v in source_markers.items()if k.startswith('step')and k.endswith('_input_prepare_begin'))
    partitions={};body_geometry={};blocks=['first']+[r['block']for r in program['variant_schedule']['startup']+program['variant_schedule']['cycle']]
    recording = program.get('source_HOST_creation_lowering', {}).get('original_paged_recorded_Full')
    if recording is not None:
        partitions = original_paged_phase_partitions(program, blocks, names, recording)
    # The original full-model input is an explicit dynamic creator, never a
    # captured decoder activation selected by shape alone.
    evolving_input='source_evolving_module_input'in plan
    if evolving_input:
        from tt_finetune.runtime.native_module_inputs import input_boundary
        lookup_creator,boundary,hidden_shape,_=input_boundary(program,plan,'first')
    else:
        lookup_creator,=[x for x in program['blocks']['first']if x.get('dynamic_role')=='token_lookup_rows']
        root,=lookup_creator['outputs']
        boundary,conversion=next((i,x)for i,x in enumerate(program['blocks']['first'])if x['kind']=='toLayout'and x['inputs']==[root])
        hidden_shape=lookup_creator['shape']
    preludes={block:source_input_prelude(program,plan,block)for block in blocks}
    preludes={block:proof for block,proof in preludes.items()if proof is not None}
    if preludes:program['source_device_input_prelude']=dict(
        contract='SOURCE_INPUT_PRODUCERS_PRESERVED_PER_BODY_V1',
        source_producer=next(iter(preludes.values()))['source_producer'],bodies=preludes)
    for block in blocks:
        sequence=program['blocks'][block];hidden=[];scalar=None
        if evolving_input:
            own_lookup,own_input_end,block_hidden_shape,_=input_boundary(program,plan,block)
        else:
            own_lookup,=[op for op in sequence if op.get('dynamic_role')=='token_lookup_rows']
            own_root,=own_lookup['outputs']
            own_input_end=next(i for i,op in enumerate(sequence)if op['kind']=='toLayout'and op['inputs']==[own_root])
            block_hidden_shape=own_lookup['shape']
        body_geometry[block]=dict(R=plan['geometry']['R'],B=block_hidden_shape[0],S=block_hidden_shape[1])
        if recording is not None:
            continue
        first=min(x['source_call']for x in sequence)
        step=program.get('body_source_update',{}).get(block,
            beginnings[bisect_right([v[0]for v in beginnings],first)-1][1])
        micro1=source_markers.get(f'step{step}_micro1_input_prepare_begin')
        if evolving_input:
            # The actual gather/module prefix is numerical forward work,
            # even though Source preparation produced its first hidden value.
            # Keep every original operation; only the phase label changes.
            input_return=sequence[own_input_end]['source_call']+1
        else:
            transport=post_prepare_lookup_transport(source_markers,step,own_lookup,sequence[own_input_end],plan['events'])
            input_return=input_preparation_end(source_markers,step,sequence[own_input_end]['source_call'],post_return_transport=transport)
            if transport is not None:program.setdefault('source_post_prepare_lookup_transports',{})[block]=transport
        # Use the recorded scalar loss readback for both input contracts.
        # A source head may return a vocabulary adjoint instead of a hidden
        # adjoint; that changes phase labels, not its numerical instructions.
        from tt_finetune.runtime.native_module_inputs import loss_submit_index
        source_loss = loss_submit_index(sequence, plan, step, modules)
        for index,operation in enumerate(sequence):
            if micro1 is not None and operation['source_call']>=micro1:break
            if index<=own_input_end or operation['source_call']<input_return:continue
            if operation['kind']!='submit':continue
            outputs=modules[operation['binary_id']]['programs'][operation['program']]['outputs']
            shapes=[x['desc']['shape']for x in outputs]
            if index == source_loss:
                scalar=index;break
            if block_hidden_shape in shapes:hidden.append(index)
        assert scalar is not None and hidden,'Source head/top-gradient phase boundary missing'
        first=min(x['source_call']for x in sequence)
        step=program.get('body_source_update',{}).get(block,
            beginnings[bisect_right([v[0]for v in beginnings],first)-1][1])
        optimizer=next(i for i,x in enumerate(sequence)if x['source_call']>=source_markers[f'step{step}_optimizer_begin'])
        cuts=[0,hidden[-1]+1,scalar+1,optimizer,len(sequence)]
        assert all(a<b for a,b in zip(cuts,cuts[1:])),cuts
        partitions[block]=[dict(phase=name,start_event=a,end_event_exclusive=b)for name,a,b in zip(names,cuts[:-1],cuts[1:],strict=True)]
    if 'first_gradient_observation'in plan:
        from tt_finetune.runtime.native_first_gradient_audit import bind_source_gradient_observation
        bind_source_gradient_observation(program,plan,modules)
    if 'source_sdk_descriptor_repair' in plan:
        program['source_sdk_descriptor_repair']=plan['source_sdk_descriptor_repair']
    phase=directory/'PHASE_PLAN.json';phase.write_text(json.dumps(dict(phase_partitions=partitions,source_lineage=plan['original_capture'],labels_are_source_schedule_regions_NOT_exclusive_math=True),indent=2)+'\n')
    if recording is not None:
        if evolving_input or any(row['kind'] == 'submit' for row in program['blocks']['first'][:boundary+1]):
            raise ValueError('Original paged embedding observer no longer precedes the decoder')
        forward_end, forward_labels = boundary+1, conversion['outputs']
        forward_boundary_proof = None
    else:
        forward_end=partitions['first'][0]['end_event_exclusive']
        forward_producer=program['blocks']['first'][forward_end-1]
        assert forward_producer['kind']=='submit'
        from tt_finetune.runtime.native_forward_boundary import forward_hidden_output
        forward_labels,forward_boundary_proof=forward_hidden_output(
            program['blocks']['first'],producer_index=forward_end-1,
            loss_index=partitions['first'][1]['end_event_exclusive']-1,
            modules=modules,hidden_shape=hidden_shape)
    if forward_boundary_proof is not None:
        label, = forward_labels
        if label not in forward_producer['outputs']:
            # The runtime derives the snapshot descriptor from the last
            # instruction of the diagnostic prefix. Bind that shorter prefix
            # to the real output producer. The whole training body and the
            # forward/head phase partition still include the later saves.
            first_body = program['blocks']['first']
            producer_index = next(i for i in range(forward_end - 1, -1, -1)
                                  if label in first_body[i]['outputs'])
            producer = first_body[producer_index]
            assert producer['kind'] == 'submit', 'Forward snapshot needs the actual numerical output descriptor'
            forward_boundary_proof.update(
                full_forward_phase_end_event_exclusive=forward_end,
                diagnostic_output_source_call=producer['source_call'],
                diagnostic_end_event_exclusive=producer_index + 1)
            forward_end = producer_index + 1
        program['source_forward_hidden_boundary']=forward_boundary_proof
    state_layout_path=Path(plan['original_capture']['path']).parent/'STATE_LAYOUT.json'
    state_layout=read(state_layout_path)
    typed_terminal=None
    if 'source_typed_optimizer_lanes'in state_layout:
        from tt_finetune.runtime.native_plural_terminal import bind_owned_states
        state_cells,final_optimizer_cells,typed_terminal=bind_owned_states(program,plan,
            blocks=blocks,layout_path=state_layout_path)
    else:
        state_cells=[];terminal_owners={}
        for block in blocks:
            first=min(x['source_call'] for x in program['blocks'][block])
            source_step=program.get('body_source_update',{}).get(block,
                beginnings[bisect_right([v[0] for v in beginnings],first)-1][1])
            route=terminal_state_port(program,source_step)
            state_cells.append(route['terminal_owner']);terminal_owners[block]=route['terminal_owner']
        initial={w for x in program['blocks']['initialization']for w in x['outputs']}
        if plan.get('optimizer_data_contract'):
            from tt_finetune.runtime.native_terminal_roles import original_merge_state_owner
            initial_owner,proof=original_merge_state_owner(program,plan,modules,terminal_state_port(program,1),initial)
            program['source_initial_optimizer_owner_proof']=proof
            program['source_future_optimizer_terminal_owners']=dict(
                initialized_source_owners=[initial_owner],
                future_numerical_output_owners=list(dict.fromkeys(root for root in state_cells if root not in initial)),
                every_terminal_owner_has_original_completed_submit_producer=True,
                future_initial_values_assumed=False,
                future_workspace_poison_and_terminal_completion_guards_required=True)
            state_cells=[initial_owner]
        elif ('geometry_variants' in program or 'input_window_variants' in program
              or 'source_execution_variants' in program
              or program['variant_schedule']['startup']
              or len(program['variant_schedule']['cycle']) > 1):
            # Distinct source bodies can expose a new logical terminal wrapper.
            # terminal_state_port already proved its actual numerical producer.
            # This also applies when only Source topology varies and geometry
            # is fixed. Never fabricate an initial value for a future output: runtime
            # guards it as poisoned owned workspace until terminal completion.
            known=[root for root in state_cells if root in initial]
            assert known and terminal_owners['first']in initial,'Source initial optimizer ownership is absent'
            program['source_future_optimizer_terminal_owners']=dict(
                initialized_source_owners=list(dict.fromkeys(known)),
                future_numerical_output_owners=list(dict.fromkeys(root for root in state_cells if root not in initial)),
                every_terminal_owner_has_original_completed_submit_producer=True,
                future_initial_values_assumed=False,
                future_workspace_poison_and_terminal_completion_guards_required=True)
            state_cells=known
        else:
            assert set(state_cells)<=initial,'Packed-state output needs explicit initial owner'
        if ('source_first_gradient_observation'in program
                and 'source_initial_optimizer_owner_proof'not in program):
            from tt_finetune.runtime.native_initialized_inplace_state import initialized_inplace_state_owner,CAPABILITY
            route=terminal_state_port(program,1)
            root,proof=initialized_inplace_state_owner(program,source_lineage=plan['original_capture'],
                layout_pin=pin(state_layout_path),producer_block=route['producer_block'],
                producer_event=route['producer_event'],root=route['terminal_owner'])
            assert root in state_cells,'Initialized optimizer proof does not cover retained state cells'
            program['source_initial_optimizer_owner_proof']=proof
            required=program.setdefault('required_runtime_capabilities',[])
            if CAPABILITY not in required:required.append(CAPABILITY)
        final_optimizer_cells=[terminal_owners[program['variant_schedule']['cycle'][0]['block']]]
    program['blocks']['finalization']=[]
    if evolving_input:
        if lookup_path is not None:raise ValueError('Evolving module program cannot bind a frozen lookup')
        proof=plan['source_evolving_module_input']
        program['source_evolving_module_input']=dict(contract=proof['document']['contract'],
            binding=proof['identity'],original_ID_conversion_and_module_math_preserved=True,
            generated_lookup_sources=False,HOST_lookup_or_cached_hidden_input=False)
    else:
        program['experimental_device_frozen_lookup']=dict(contract='RAW_NORMALIZED_TOKEN_IDS_TO_FROZEN_BF16_LOOKUP_V1',binding=pin(lookup_path))
        if 'input_window_variants'in program:
            count=max(len(row['microbatch_geometries'])for row in program['input_window_variants'])
            program['experimental_device_frozen_lookup']['input_groups']=[dict(microbatch=index,
                input_role=('input_ids'if index==0 else f'micro{index}.input_ids'),
                generated_role=('token_lookup_rows'if index==0 else f'micro{index}.token_lookup_rows'))for index in range(count)]

    # Original6953 compact streamed-identity reset policy. Eligibility is
    # checked by the unchanged runtime against each source protocol, dtype,
    # stride, tile/page extent and actual physical bank layout. Ineligible
    # owners retain their original full reset path; RNG generation is unchanged.
    select_streamed_identity_resets(program)
    program['experimental_owned_forward']=dict(contract='EXPLICIT_SOURCE_SCHEDULED_MULTISTEP_OWNED_PROGRAM_V1',training_steps=plan['source_training_steps'],
        end_event_exclusive=forward_end,output_labels=forward_labels,optimizer_state_cells=list(dict.fromkeys(state_cells)),
        final_optimizer_state_cells=final_optimizer_cells,phase_plan=pin(phase),actual_allocator_safety_reserve_bytes=1<<30,
        command_storage_bound_bytes=1<<30,numerical_images_and_arithmetic_unchanged=True)
    if recording is not None:
        bind_original_paged_input_observer(program, plan['geometry'])
    # Original6422 policy: reserve actual persistent-state bank/page snapshots
    # before the unchanged runtime sizes its workspace arena. Fixed-geometry
    # programs use the existing owned pool; periodic geometry keeps its
    # separately qualified physical transition policy.
    reserve_fixed_optimizer_snapshots(program)
    if 'geometry_variants'in program or 'input_window_variants'in program or 'source_execution_variants'in program:
        program['body_geometry']=body_geometry
        program['experimental_owned_geometry_schedule']=dict(
            contract='SOURCE_PROVEN_PERIODIC_BODIES_WITH_PRIVATE_RESET_PHI_BANKS_V1',
            exact_source_join_proof=program['source_geometry_schedule_proof'],
            arbitrary_unobserved_transitions_admitted=False,
            actual_geometry_preserved_without_padded_numerical_work=True)
    if typed_terminal is not None:
        program['public_typed_optimizer_terminal_owners']=typed_terminal
    else:
        program['public_optimizer_terminal_owners']=dict(
            contract='SOURCE_FINAL_EXPORT_PARALLEL_PHI_OWNER_BY_BLOCK_V1',
            owners=terminal_owners,source_final_bindings_preserved=True)
    program['experimental_conservative_owned_binding']=dict(
        contract='SOURCE_BOUND_ORIGINAL_ALL_DEFINED_OWNERS_IN_OWNED_EXECUTION_V1',
        original_all_defined_policy_preserved=True,
        no_early_wrapper_retirement_or_alias_credit=True,
        numerical_images_literal_and_unchanged=True)
    program['experimental_input_boundary_mode']='none';program['experimental_retain_input_diagnostic_target']=False
    program['experimental_device_module_clock'] = device_module_clock(program['blocks'][name] for name in blocks)
    program['owner_completion_retirement']=dict(schema='streamed_owner_completion_retirement_v1',anchor='private_qualified_counter_input_copy',
        anchor_shape=[32],anchor_dtype='Float32',anchor_bytes=128,anchor_untilize=False,anchor_blocking=True,
        no_training_graph_or_numerical_input_change=True,original_step_and_RNG_commit_boundaries_unchanged=True,
        points=[],scope='EXPLICIT_CONSERVATIVE_ALL_DEFINED_OWNERS;NO_EARLY_REUSE')
    return program
