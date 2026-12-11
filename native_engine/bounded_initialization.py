"""Original bounded initializer backing/lifetime preparation; training unchanged."""
import copy
import hashlib
import json
import os
from pathlib import Path
from .structural import pin, read
from .liveness import backward
from .preparation_lifetimes import simulate

CONTRACT = 'BOUNDED_SOURCE_INITIALIZER_BACKINGS_AFTER_GENUINE_CQ_V1'
ORIGINAL_PENDING_BACKING_TARGET = 4096 << 20


def _prefix_sha256(prefix, size, zeros):
    digest = hashlib.sha256(prefix)
    remaining = size - len(prefix)
    while remaining >= len(zeros):
        digest.update(zeros)
        remaining -= len(zeros)
    digest.update(zeros[:remaining])
    return digest.hexdigest()


def original_startup_literals(program):
    """Derive the original signed prefix format from immutable startup creators."""
    from compact_cpp_literal_initializers_2793 import identity, zero_range

    assert not program['trace_replay'] and program['all_submit_inputs_MAY_READ_WRITE']
    assert program['no_physical_alias_or_readonly_credit']
    store = program['CPU_initializer_source']
    source = Path(store['path'])
    creators = {
        op['initializer'] for op in program['blocks']['initialization']
        if op['kind'] in ('create_owned_host', 'create_borrowed_host') and 'initializer' in op
    }
    names = sorted(creators & program['initializers'].keys())
    initializers = dict(program['initializers'])
    restored = []
    zeros = bytes(4 << 20)
    with source.open('rb') as stream:
        fd = stream.fileno()
        initial = identity(os.fstat(fd))
        for name in names:
            row = initializers[name]
            if row['kind'] != 'CPU_creator_segment':
                continue
            assert row['origin'] == 'ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS'
            offset, size = row['offset'], row['bytes']
            assert 0 <= offset <= initial[2] and 0 < size <= min(16 << 30, initial[2] - offset)
            prefix = os.pread(fd, min(size, 64), offset)
            assert len(prefix) == min(size, 64)
            # Lowering already hashed each original creator. Comparing the
            # fully reconstructed payload avoids reading its large tail again.
            if _prefix_sha256(prefix, size, zeros) == row['sha256']:
                initializers[name] = dict(row, kind='original_literal_prefix_zero_tail_v1',
                    offset=0, literal_prefix=list(prefix), literal_prefix_bytes=len(prefix))
                restored.append(dict(initializer=name, bytes=size, original_source_sha256=row['sha256']))
        assert identity(os.fstat(fd)) == identity(source.stat()) == initial
    return initializers, dict(source=store, original_proof=pin(zero_range.__code__.co_filename),
        exact_creator_count=len(restored), original_independent_input_owners_preserved=True,
        changed_initializers=restored)


def restore_original_startup_literals(program, directory):
    initializers, restored = original_startup_literals(program)
    if not restored['exact_creator_count']:
        return program
    directory.mkdir()
    proof = directory / 'ORIGINAL_STARTUP_LITERALS.json'
    with proof.open('x') as stream:
        json.dump(restored, stream, indent=2)
        stream.write('\n')
    return dict(program, initializers=initializers, HOST_literal_storage_recipe=dict(
        contract='byte_verified_literal_prefix_zero_tail_v1',
        exact_current_source_proof=pin(proof), independent_backings_for_every_creator=True,
        no_tensor_alias_or_generation_credit=True,
        original_execution_instructions_and_numerical_images_unchanged=True))


def verify_original_startup_literals(program, original, proof):
    """Rebuild selected payload hashes without rereading the entire capture."""
    from compact_cpp_literal_initializers_2793 import zero_range

    if (proof['source'] != original['CPU_initializer_source']
            or program['CPU_initializer_source'] != original['CPU_initializer_source']
            or proof['original_proof'] != pin(zero_range.__code__.co_filename)
            or proof['original_independent_input_owners_preserved'] is not True):
        return False
    old, current = original['initializers'], program['initializers']
    restored = {row['initializer']: row for row in proof['changed_initializers']}
    if not restored or len(restored) != proof['exact_creator_count'] or old.keys() != current.keys():
        return False
    startup = {op['initializer'] for op in original['blocks']['initialization']
               if op['kind'] in ('create_owned_host', 'create_borrowed_host') and 'initializer' in op}
    changed = {name for name in old if old[name] != current[name]}
    if changed != restored.keys() or changed - startup:
        return False
    zeros = bytes(4 << 20)
    for name, receipt in restored.items():
        before, after = old[name], current[name]
        size = before['bytes']
        if (before['kind'] != 'CPU_creator_segment' or not 0 < size <= 16 << 30
                or before['sha256'] != receipt['original_source_sha256'] or size != receipt['bytes']):
            return False
        raw = after['literal_prefix']
        if len(raw) != min(size, 64) or any(type(v) is not int or not 0 <= v <= 255 for v in raw):
            return False
        if after != dict(before, kind='original_literal_prefix_zero_tail_v1',
                         offset=0, literal_prefix=raw, literal_prefix_bytes=len(raw)):
            return False
        if _prefix_sha256(bytes(raw), size, zeros) != before['sha256']:
            return False
    return True


def output_storage(program):
    modules, documents = {}, {}
    for module in program['modules']:
        metadata = module['metadata']
        path, digest = metadata['path'], metadata['sha256']
        key = path, digest
        if key not in documents:
            payload = Path(path).read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError('Initializer placement metadata changed: ' + path)
            documents[key] = json.loads(payload)
        modules[module['image']['binary_id']] = documents[key]
    def device(desc):
        storage = desc['layout']['memory_desc']['storage_type']
        assert storage in ('Host', 'Device'), 'UNKNOWN_OUTPUT_STORAGE'
        return storage == 'Device'
    layouts = {x['label']: device(modules[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc'])
               for x in program['layouts']}
    def spaces(op):
        if op['kind'] in ('create_owned_host', 'create_borrowed_host'):
            return [False]*len(op['outputs'])
        if op['kind'] == 'toLayout':
            return [layouts[op['layout']]]
        if op['kind'] == 'submit':
            return [device(x['desc']) for x in modules[op['binary_id']]['programs'][op['program']]['outputs']]
        assert op['kind'] == 'to_host', 'UNKNOWN_INITIALIZATION_OPERATION'
        return [False]*len(op['outputs'])
    return spaces


def compile_policy(program, target_bytes, *, add_points=True):
    assert target_bytes > 0 and not program['trace_replay']
    assert program['all_submit_inputs_MAY_READ_WRITE'] and program['no_physical_alias_or_readonly_credit']
    plan = dict(program, owner_completion_retirement=program['owner_completion_retirement'].copy())
    seq = plan['blocks']['initialization']
    policy = plan['owner_completion_retirement']
    assert all(p['block'] == 'initialization' for p in policy['points'])
    fixed = {p['before_event']: copy.deepcopy(p) for p in policy['points']}
    assert len(fixed) == len(policy['points']) and len(seq) in fixed
    assert all(p['block'] != 'initialization' for p in plan['pre_backward_completion_retirement']['points'])
    final_keep = set(fixed[len(seq)]['keep_cells'])
    pins = set(plan['bootstrap_cache_input_cells_retained_through_device_close'])
    spaces = output_storage(plan)
    # Each integer origin denotes one actual Bytes allocation; equal input
    # content receives no alias, deduplication or readonly ownership credit.
    cells, pending, sizes = {}, set(), {}
    points, samples, peak = {}, [], 0
    def total(origins):
        return sum(sizes[x] for x in origins)
    def origins(values):
        return set().union(*values) if values else set()
    def retire(index, point):
        nonlocal cells, pending
        keep = set(point['keep_cells'])
        assert pins <= keep
        before = total(pending)
        cells = {k: v for k, v in cells.items() if k in keep}
        pending = origins(list(cells.values()))
        points[index] = point
        samples.append(dict(before_event=index, before_backing_bytes=before,
                            retained_backing_bytes=total(pending), existing_point=index in fixed))
    for index, op in enumerate(seq):
        if index in fixed:
            retire(index, fixed[index])
        assert set(op['inputs']) <= cells.keys(), ('MISSING_INITIALIZER_INPUT', index)
        size = 0
        creator = op['kind'] in ('create_owned_host', 'create_borrowed_host')
        if creator:
            assert op.get('dynamic_role') is None and 'initializer' in op
            size = int(plan['initializers'][str(op['initializer'])]['bytes'])
        if add_points and index not in points and size and total(pending)+size > target_bytes:
            keep = backward(seq[index:], final_keep) | pins
            # Retain inputs to any later pre-existing control boundary as well.
            for old_index, old in fixed.items():
                if old_index >= index:
                    keep |= backward(seq[index:old_index], set(old['keep_cells']))
            point = dict(block='initialization', before_event=index, keep_cells=sorted(keep),
                         reason='bounded_HOST_initializer_backings_after_true_CQ_completion')
            retained = origins([v for k, v in cells.items() if k in keep])
            # Add a barrier only when something can actually be reclaimed.
            if total(retained) < total(pending):
                retire(index, point)
        input_origins = origins([cells[k] for k in op['inputs']])
        pending |= input_origins
        if creator:
            sizes[index] = size
            refs = {index}
            pending.add(index)
        else:
            refs = input_origins
        outputs = spaces(op)
        assert len(outputs) == len(op['outputs'])
        for label, on_device in zip(op['outputs'], outputs, strict=True):
            cells[label] = set() if on_device else set(refs)
            pending |= cells[label]
        peak = max(peak, total(pending))
    retire(len(seq), fixed[len(seq)])
    policy['points'] = [points[k] for k in sorted(points)]
    return plan, dict(target_pending_backing_bytes=target_bytes,
        predicted_peak_CPP_Bytes_backings=peak,
        final_live_CPP_Bytes_backings=total(pending), initialization_completions=len(points),
        added_completions=len(points)-len(fixed), points=samples,
        scope='CXX_BYTES_CELL_AND_INFLIGHT_REFERENCE_MODEL;NOT_TOTAL_RSS_OR_DEVICE_DRAM',
        actual_RSS_compiler_Torch_TTNN_copies_and_device_peaks_require_hardware_observation=True)


def normalize_simulation(program):
    simulated = program.copy()
    if 'pre_backward_completion_retirement' not in simulated:
        simulated['pre_backward_completion_retirement'] = {'points': []}
    else:
        policy = simulated['pre_backward_completion_retirement']
        assert isinstance(policy, dict) and isinstance(policy['points'], list), 'MALFORMED_EXISTING_COMPLETION_POLICY'
    return simulated


def transform(original, target):
    policy = original['experimental_compile_load_lifetimes'].copy()
    program = dict(original, experimental_compile_load_lifetimes=policy)
    assert policy['initialization_retirement_with_observer_roots']
    assert policy['contract'] == 'COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1'
    before_policy = policy['owner_policy']
    original_points = before_policy['points']
    policy['owner_policy'] = before_policy.copy()
    simulated = normalize_simulation(program)
    simulated['owner_completion_retirement'] = dict(before_policy,
        points=[x for x in original_points if x['block'] == 'initialization'])
    bounded, model = compile_policy(simulated, target)
    observers = set(program['experimental_owned_forward']['optimizer_state_cells']) | set(program['experimental_owned_forward']['final_optimizer_state_cells'])
    initial = bounded['owner_completion_retirement']['points']
    for point in initial:
        point['keep_cells'] = sorted(set(point['keep_cells']) | observers)
    policy['owner_policy']['points'] = [x for x in original_points if x['block'] != 'initialization'] + initial
    policy['owner_policy']['points'].sort(key=lambda x: (x['block'], x['before_event']))
    policy['bounded_initialization_retirement_contract'] = CONTRACT
    inverse = program.copy()
    inverse['experimental_compile_load_lifetimes'] = original['experimental_compile_load_lifetimes']
    assert inverse == original
    return program, model


def prepare(program, *, target_bytes, directory, allow_no_reclamation=False):
    """Original9331 preparation proof and transform, with a callable boundary."""
    assert type(target_bytes) is int and target_bytes > 0
    bounded, model = transform(program, target_bytes)
    if allow_no_reclamation and not model['added_completions']:
        return program
    program = bounded
    simulated = normalize_simulation(program)
    simulated['owner_completion_retirement'] = program['experimental_compile_load_lifetimes']['owner_policy']
    reviews = [simulate(simulated, n) for n in (4,5,24,65)]
    points = simulated['owner_completion_retirement']['points']
    sequence = program['blocks']['initialization']
    terminal, = (point for point in points if point['block'] == 'initialization'
                 and point['before_event'] == len(sequence))
    pins = set(program['bootstrap_cache_input_cells_retained_through_device_close'])
    for point in points:
        if (point['block'] != 'initialization'
                or point['reason'] != 'bounded_HOST_initializer_backings_after_true_CQ_completion'):
            continue
        boundary = point['before_event']
        # Original9331 includes the inputs carried into the first training
        # block even when the rest of initialization uses no earlier backing.
        suffix = sequence[boundary:]
        future_inputs = backward(suffix, set(terminal['keep_cells']))
        candidates = (future_inputs & set(point['keep_cells'])) - pins
        if candidates:
            victim = min(candidates & backward(suffix, set()) or candidates)
            break
    else:
        raise AssertionError('NO_BOUNDED_INITIALIZATION_POINT_WITH_REQUIRED_FUTURE_INPUT')
    try:
        simulate(simulated, 4, ('initialization', boundary, victim))
    except AssertionError as e:
        reason = e.args[0]
        if (not isinstance(reason, tuple) or len(reason) != 3
                or reason[0] != 'MISSING_DECLARED_INPUT'
                or (reason[1] != 'first' and
                    (reason[1] != 'initialization' or reason[2] < boundary))
                or victim not in program['blocks'][reason[1]][reason[2]]['inputs']):
            raise
        negative = dict(before_event=boundary, removed_required_input=victim,
                        missing_input_event=reason[2], rejection=str(e))
        if reason[1] != 'initialization':
            negative['missing_input_block'] = reason[1]
    else:
        raise AssertionError('REMOVED_FUTURE_INITIALIZER_INPUT_NOT_REJECTED')
    directory = Path(directory)
    directory.mkdir()
    with (directory / 'BOUNDED_INITIALIZATION_REVIEW.json').open('x') as stream:
        json.dump(dict(target_pending_backing_bytes=target_bytes,
            backing_memory_model=model, simulations=reviews,
            missing_future_input_negative=negative,
            all_optimizer_observer_roots_retained_at_every_initialization_point=True,
            no_recorded_training_lifetime_or_numerical_change=True,
            actual_device_acceptance=False), stream, indent=2)
        stream.write('\n')
    return program


def prepare_static_backings(program, *, directory, isolated_frozen_budget=None):
    """Apply the original bounded policy to source-owned static initializers."""
    policy = program.get('experimental_compile_load_lifetimes')
    if (program['trace_replay'] or not policy
            or not policy.get('initialization_retirement_with_observer_roots')
            or 'bounded_initialization_retirement_contract' in policy):
        return program
    sequence = program['blocks']['initialization']
    creators = [op for op in sequence
                if op['kind'] in ('create_owned_host', 'create_borrowed_host')]
    if any(op.get('dynamic_role') is not None or 'initializer' not in op for op in creators):
        return program
    accumulated_bytes = sum(int(program['initializers'][str(op['initializer'])]['bytes'])
                            for op in creators)
    if accumulated_bytes <= ORIGINAL_PENDING_BACKING_TARGET:
        return program
    if isolated_frozen_budget is not None:
        from .launch import GIB, available_bytes

        # This ceiling charges the full backing extent, even for reclaimable
        # private source views and zero pages. Retain the original completion
        # schedule only when the complete backing fits the existing budget.
        profile = isolated_frozen_budget
        budget = int(profile['host_budget_gib'] * GIB)
        reserve = int(max(10, profile['minimum_host_headroom_gib']) * GIB)
        available = available_bytes()
        if accumulated_bytes <= budget and accumulated_bytes + reserve <= available:
            directory = Path(directory)
            directory.mkdir()
            with (directory / 'ORIGINAL_INITIALIZER_RETENTION_SELECTION.json').open('x') as stream:
                json.dump(dict(full_independent_initializer_backing_extent=accumulated_bytes,
                               per_worker_host_budget_bytes=budget, available_host_bytes=available,
                               minimum_host_headroom_bytes=reserve,
                               original_completion_schedule_retained=True,
                               runtime_resource_guards_required=True), stream, indent=2)
                stream.write('\n')
            return program
    return prepare(program, target_bytes=ORIGINAL_PENDING_BACKING_TARGET, directory=directory,
                   allow_no_reclamation=True)
