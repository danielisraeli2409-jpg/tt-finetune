"""Original compile/load-only owner lifetime planning (1678/12989/12990/8253).

Preparation retirement requires real CQ completion. Recorded numerical work,
original opaque cache pins and final optimizer observers remain unchanged.
"""

from .original_optimizer_loader import original_module
import copy
import json
from itertools import groupby
from pathlib import Path
from .original_compile_load_preparation import bind_initialization_observers, compile_stock_lifetimes
from .original_linear_metadata_lifetimes import suffix_keeps
from .liveness import backward
from .original_streamed_owner_lifetimes import simulate
from .structural import pin,read

STATIC_TILE_CONTRACTS = Path(__file__).parent/'resources/normalization/original-static-tile-contracts.json'
PAGED_RECORDED_OWNERS = 'original_paged_recorded_observer_lifetimes'
FROZEN_RECORDED_OWNERS = 'original_frozen_recorded_observer_lifetimes'
DIRECT_FROZEN_RECORDED_OWNERS = 'original_direct_frozen_recorded_observer_lifetimes'


def encode_direct_lifetimes(program):
    """Serialize the verified direct keep sets as exact changes within each block."""
    if "direct_placement_scope" not in program:
        raise ValueError("Compact lifetime encoding requires the direct placement contract")
    lifetime = program["experimental_compile_load_lifetimes"]
    policy = lifetime["owner_policy"]
    if policy.get("keep_cell_encoding") == "block_delta_v1":
        return program
    if "keep_cell_encoding" in policy:
        raise ValueError("Unknown compile/load lifetime encoding")
    deltas = []
    seen_blocks = set()
    for block, points in groupby(policy["points"], key=lambda row: row["block"]):
        if block in seen_blocks:
            raise ValueError("Compile/load lifetime points must be grouped by block")
        seen_blocks.add(block)
        previous = set()
        previous_event = -1
        for point in points:
            event = point["before_event"]
            labels = point["keep_cells"]
            current = set(labels)
            if type(event) is not int or event <= previous_event or len(current) != len(labels):
                raise ValueError("Compile/load lifetime point is not an ordered unique keep set")
            delta = {name: value for name, value in point.items() if name != "keep_cells"}
            delta.update(add_keep_cells=sorted(current - previous),
                         remove_keep_cells=sorted(previous - current))
            deltas.append(delta)
            previous, previous_event = current, event
    return dict(program, experimental_compile_load_lifetimes=dict(lifetime,
        owner_policy=dict(policy, points=deltas, keep_cell_encoding="block_delta_v1")))


def decode_direct_lifetimes(program):
    """Restore explicit keep sets for the original physical planner proofs."""
    lifetime = program["experimental_compile_load_lifetimes"]
    policy = lifetime["owner_policy"]
    if "keep_cell_encoding" not in policy:
        return program
    if policy["keep_cell_encoding"] != "block_delta_v1" or "direct_placement_scope" not in program:
        raise ValueError("Unknown compile/load lifetime encoding")
    points = []
    for _, block in groupby(policy["points"], key=lambda row: row["block"]):
        current = set()
        for point in block:
            current.difference_update(point["remove_keep_cells"])
            current.update(point["add_keep_cells"])
            fields = {key: value for key, value in point.items()
                      if key not in ("add_keep_cells", "remove_keep_cells")}
            points.append(dict(fields, keep_cells=sorted(current)))
    explicit = {key: value for key, value in policy.items() if key != "keep_cell_encoding"}
    decoded = dict(program, experimental_compile_load_lifetimes=dict(lifetime,
        owner_policy=dict(explicit, points=points)))
    if encode_direct_lifetimes(decoded) != program:
        raise ValueError("Compile/load lifetime delta does not round-trip exactly")
    return decoded


def recorded_completion_contract(program):
    """Use the original fixed point at the actual recorded loss boundaries."""
    from tt_finetune.runtime.native_threefry_inputs import DIRECT_CONTRACT

    rng = program.get('original_compiled_threefry_inputs', {})
    scope = program.get("direct_placement_scope")
    phased = program.get("direct_phased_input_completion")
    direct = (scope is not None and phased is not None
              and rng.get("contract") == DIRECT_CONTRACT
              and scope["period"] > 1 and phased["period"] == scope["period"])
    captured = (rng.get("contract") == "ORIGINAL_COMPILED_THREEFRY_TYPED_INPUTS_V1"
                and program["geometry"] == dict(R=8, B=1, S=128)
                and program.get("initial_optimizer_step") == 0)
    if (not (captured or direct)
            or program['schema'] != 'experimental_compact_training_program_variants_v3'
            or program.get('initial_optimizer_step', 0) != 0
            or any(key in program for key in ('evaluation_schedule', 'terminal_evaluation',
                                              'checkpoint_schedule', 'input_window_variants',
                                              'geometry_variants'))):
        return None
    from .liveness import compile_liveness, simulate as simulate_fixed_point

    verified = compile_liveness(program)
    for field in ('completion_keep_cells', 'variant_schedule'):
        if verified[field] != program[field]:
            raise ValueError('Recorded Source completion keep sets differ from the original fixed point')
    schedule = program['variant_schedule']
    rows = schedule['startup'] + schedule['cycle']
    terminal = (program["direct_physical_boundaries"]["terminal_optimizer_cells"] if direct
                else program["public_optimizer_terminal_owners"]["owners"])
    if direct and any(type(cell) is not int for cell in terminal.values()):
        return None
    if any(terminal.get(row['block']) not in row['completion_keep_cells'] for row in rows):
        raise ValueError('Recorded Source completion would release a terminal optimizer owner')
    first = program['completion_keep_cells']['first']
    preparation = program['experimental_compile_load_lifetimes']
    if (first != preparation['first_completion_keep_cells'] or
            {row['block']: row['completion_keep_cells'] for row in rows}
            != preparation['variant_completion_keep_cells']):
        raise ValueError('Recorded and compiled Source completion diverge')
    following = rows[0]
    entries = following['entry_bindings']
    phi_sources = {entry['source'] for entry in entries if entry['kind'] == 'cell'}
    live_inputs = backward(program['blocks'][following['block']], set())
    direct_inputs = live_inputs - {entry['destination'] for entry in entries}
    required = set(first) & (phi_sources | direct_inputs)
    if not required:
        raise ValueError('No required Source completion owner was proven for the next body')
    victim = min(required)
    try:
        simulate_fixed_point(program, 5, remove_first=victim)
    except AssertionError as error:
        rejection = error.args[0]
        if not (rejection == 'MISSING_PHI_SOURCE' or
                isinstance(rejection, tuple) and rejection[0] == 'MISSING_DECLARED_INPUT'
                and victim in rejection[2]):
            raise
    else:
        raise ValueError('Recorded completion retained a missing future input in its negative control')
    return dict(
        contract='ORIGINAL_SOURCE_COMPLETION_FIXED_POINT_IN_NATIVE_CONTEXTS_V1',
        simulations=[simulate_fixed_point(program, count) for count in (5, 24, 65)],
        rejected_missing_first_completion_owner=victim,
        original_negative_rejection=(list(rejection) if isinstance(rejection, tuple) else rejection),
        recorded_keep_sets_match_compiler_and_preparation=True,
        memory_owners_and_commands_retained_until_physical_drain=True,
        no_readonly_credit_or_numerical_change=True,
        **({"compiled_phased_input_sha256": scope["phased_input_completion_sha256"]} if direct else {}),
    )

def prepare(parent, *, directory):
    """Original12990 preparation with the original8253 observer binding."""
    # Those consumers have their own current lifetime protocol. This original
    # planner's simulator does not represent them: retain the existing owners
    # rather than grant unproved retirement or reject their training request.
    if any(key in parent for key in ('evaluation_schedule', 'terminal_evaluation', 'checkpoint_schedule')):
        return parent
    if parent['variant_schedule']['retention'] != 'COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT':
        return parent
    phase_pin = parent['experimental_owned_forward']['phase_plan']
    contract = compile_stock_lifetimes(parent, phase_plan=phase_pin)
    observers = bind_initialization_observers(parent, contract)
    policy = contract['owner_policy']
    simulation = dict(parent, owner_completion_retirement=policy)
    simulation.setdefault('pre_backward_completion_retirement', dict(points=[]))
    simulations = [simulate(simulation,count) for count in (4,5,24,65)]
    victim = None
    for point in policy['points']:
        required = backward(simulation['blocks'][point['block']][point['before_event']:],set())
        candidates = required & set(point['keep_cells'])
        if candidates:
            victim = (point['block'],point['before_event'],min(candidates))
            break
    assert victim is not None
    try:
        simulate(simulation,5,victim)
    except AssertionError as error:
        negative = dict(removed_required_input=list(victim),rejection=str(error))
    else:
        raise AssertionError('MISSING_FUTURE_INPUT_NOT_REJECTED')
    result = copy.deepcopy(parent)
    result['experimental_compile_load_lifetimes'] = contract
    inverse = result.copy()
    inverse.pop('experimental_compile_load_lifetimes')
    assert inverse == parent
    review = Path(directory)/'PREPARATION_LIFETIMES.json'
    with review.open('x') as stream:
        json.dump(dict(status='ORIGINAL_PREPARATION_LIFETIME_HOST_PROOF;PHYSICAL_QUALIFICATION_PENDING',
            simulations=simulations,negative_missing_future_input=negative,points=len(policy['points']),
            observer_roots_preserved=sorted(observers),source_phase_plan=phase_pin,
            original_lifetime_implementations=[contract['producer'],
                pin(Path(__file__).with_name('original_linear_metadata_lifetimes.py')),
                pin(Path(__file__).with_name('original_streamed_owner_lifetimes.py'))],
            recorded_training_graph_unchanged=True,producer=pin(__file__)),stream,indent=2)
        stream.write('\n')
    recorded = recorded_completion_contract(result)
    if recorded is not None:
        result['original_source_completion_retention'] = recorded
    return result


def restore_recorded_ownership(program, *, directory):
    """Apply the original ordered retirement pass to freshly derived lifetimes."""
    from prepare_native_recorded_owner_policy8735 import prepare as original_prepare

    directory.mkdir()
    parent_program = directory/'PARENT_PROGRAM.json'
    parent_program.write_text(json.dumps(program, indent=2)+'\n')
    binding = directory/'PARENT.json'
    binding.write_text(json.dumps(dict(program=pin(parent_program)), indent=2)+'\n')
    output = directory/'original-8735'
    original_prepare(binding, output)
    result = read(output/'PROGRAM.json')
    serialized_parent = read(parent_program)
    retirement = result.pop('owner_completion_retirement')
    if {**result, 'owner_completion_retirement': serialized_parent['owner_completion_retirement']} != serialized_parent:
        raise ValueError('Original ordered retirement changed the training program')
    return {**program, 'owner_completion_retirement': retirement}


def _original_paged_observer_selection(program):
    from .original_paged_reader_resources import source_module

    observer = source_module("recorded_source_observer_roots13120")
    sources = [pin(observer.__file__), pin(observer.original.__file__)]
    if (not __debug__ or [row['sha256'] for row in sources] != [
            '7151a9a96d57347ae49b481cb10a68518528ee5c810dfd7e8c8d47360adb6ba7',
            'ad3eccb1ad547096c742d355c336e30ee5bfc9cc1325eca9830b0fec31f1d565']):
        raise ValueError('Original paged recorded owner planner identity changed')
    candidate = observer.candidate(program)
    if dict(candidate, owner_completion_retirement=program['owner_completion_retirement']) != program:
        raise ValueError('Original recorded observer pass changed the executable graph')
    return candidate, sources


def _recorded_bootstrap_completion(program):
    """Apply the original first-body fixed point before its physical snapshot."""
    from .liveness import compile_liveness

    schedule = program['variant_schedule']
    if (schedule['startup'] or len(schedule['cycle']) != 1
            or program.get('initial_optimizer_step', 0) != 0
            or any(key in program for key in ('evaluation_schedule', 'terminal_evaluation',
                   'checkpoint_schedule', 'geometry_variants', 'input_window_variants',
                   'source_execution_variants', 'original_source_completion_retention'))):
        return None
    first = program['blocks']['first']
    if program['completion_indices']['first'] != len(first) - 1:
        return None
    loss = first[-1]
    if (loss['kind'] != 'to_host' or loss['blocking'] is not True
            or len(loss['readbacks']) != 1 or loss['readbacks'][0]['shape'] != []):
        return None
    policy = program['owner_completion_retirement']
    if any(point['block'] == 'first' and point['before_event'] == len(first)
           for point in policy['points']):
        return None
    compiled = compile_liveness(program)
    if any(compiled[field] != program[field] for field in ('completion_keep_cells', 'variant_schedule')):
        raise ValueError('Original fixed point changed the recorded completion roots')
    keeps = program['completion_keep_cells']['first']
    if keeps != program['experimental_compile_load_lifetimes']['first_completion_keep_cells']:
        raise ValueError('Original first completion differs from compile/load preparation')
    owners = program['experimental_owned_forward']
    observers = (set(owners['optimizer_state_cells']) | set(owners['final_optimizer_state_cells'])
                 | set(owners['output_labels']))
    if observers != set(policy['additional_runtime_observer_roots']):
        raise ValueError('Original first completion lost a runtime observer')
    recurring = program['blocks'][schedule['cycle'][0]['block']]
    first_outputs = {cell for op in first for cell in op['outputs']}
    recurring_outputs = {cell for op in recurring for cell in op['outputs']}
    # A recurrent module may write an existing SDK-cached destination. The
    # wrapper fixed point alone does not prove that owner can be retired.
    shared_writes = first_outputs & recurring_outputs
    # The first loss already has an independent runtime owner. Keep both its
    # binding and wrapper alongside the phase, optimizer and cache observers.
    point = dict(block='first', before_event=len(first),
                 keep_cells=sorted(set(keeps) | observers | shared_writes
                                   | set(loss['inputs']) | set(loss['outputs'])),
                 reason='ORIGINAL_FIRST_COMPLETION_FIXED_POINT_BEFORE_BODY_SNAPSHOT')
    retained = set(point['keep_cells'])
    entries = schedule['cycle'][0]['entry_bindings']
    if (not {entry['source'] for entry in entries if entry['kind'] == 'cell'} <= retained
            or not set(program['bootstrap_cache_input_cells_retained_through_device_close']) <= retained):
        raise ValueError('Original first snapshot lost a carry or cache owner')
    updated = dict(policy, points=[*policy['points'], point])
    return dict(program, owner_completion_retirement=updated), point


def _frozen_input_observer(program):
    """Bind the original frozen input copy control before preparing lifetimes."""
    if ('experimental_original_input_port_diagnostic' in program
            or 'source_evolving_module_input' in program
            or program.get('experimental_device_frozen_lookup', {}).get('contract')
            != 'RAW_NORMALIZED_TOKEN_IDS_TO_FROZEN_BF16_LOOKUP_V1'):
        return program, None
    sequence = program['blocks']['first']
    creators = [op for op in sequence if op.get('dynamic_role') == 'token_lookup_rows']
    if len(creators) != 1 or len(creators[0]['outputs']) != 1:
        return program, None
    conversions = [(index, op) for index, op in enumerate(sequence)
                   if op['kind'] == 'toLayout' and op['inputs'] == creators[0]['outputs']]
    if len(conversions) != 1:
        return program, None
    index, conversion = conversions[0]
    forward = program['experimental_owned_forward']
    if (index + 1 >= forward['end_event_exclusive']
            or len(conversion['outputs']) != 1
            or any(op['kind'] == 'submit' for op in sequence[:index])):
        return program, None
    from .ownership import bind_original_paged_input_observer

    selected = dict(program, experimental_owned_forward=dict(
        forward, end_event_exclusive=index + 1, output_labels=conversion['outputs']))
    diagnostic = bind_original_paged_input_observer(selected, program['geometry'], optional=True)
    if diagnostic is None:
        return program, None
    memory = diagnostic['original_input_descriptor']['layout']['memory_desc']
    if (memory['tile_shape'] != {'x': 32, 'y': 32}
            or memory['memory_config'] != {'buffer_type': 'DRAM', 'tensor_memory_layout': 'Interleaved'}):
        return program, None
    return selected, dict(original_forward_observer=forward, selected_input_observer=diagnostic)


def restore_original_paged_recorded_ownership(program, *, directory, frozen_source_result=None):
    """Bind the original ordered owner pass while retaining its observer roots."""
    input_observer = None
    if frozen_source_result is not None:
        program, input_observer = _frozen_input_observer(program)
    candidate, sources = _original_paged_observer_selection(program)
    bootstrap = None if frozen_source_result is None else _recorded_bootstrap_completion(candidate)
    if bootstrap is not None:
        candidate, bootstrap_point = bootstrap
    simulation = dict(candidate, pre_backward_completion_retirement=program.get(
        'pre_backward_completion_retirement', dict(points=[])))
    checked = [simulate(simulation, count) for count in (5, 24)]
    policy = candidate['owner_completion_retirement']
    for point in policy['points']:
        block, index = point['block'], point['before_event']
        required = backward(program['blocks'][block][index:], set()) & set(point['keep_cells'])
        if not required:
            continue
        victim = (block, index, min(required))
        try:
            simulate(simulation, 5, victim)
        except AssertionError as error:
            negative = str(error)
            break
        raise ValueError('Original paged recorded owners accepted a missing future operand')
    else:
        raise ValueError('Original paged recorded owners have no future operand witness')
    field = PAGED_RECORDED_OWNERS if frozen_source_result is None else FROZEN_RECORDED_OWNERS
    proof = directory / (field.upper() + '.json')
    with proof.open('x') as stream:
        receipt = dict(sources=sources, source_phase_plan=program['experimental_owned_forward']['phase_plan'],
            points=len(policy['points']), runtime_observer_roots=policy['additional_runtime_observer_roots'],
            simulations=checked, removed_future_operand=victim, negative=negative,
            physical_completion_required=True)
        if frozen_source_result is not None:
            receipt['frozen_source_result'] = frozen_source_result
        if input_observer is not None:
            receipt['original_warm_input_observer'] = input_observer
        if bootstrap is not None:
            receipt['bootstrap_completion'] = bootstrap_point
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    return dict(candidate, **{field: pin(proof)})


def _recorded_frozen_constant_pressure(program, result, scope):
    from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

    geometry = program['geometry']
    architecture = result['architecture']['architecture']
    policy = streamed_compile_policy(physical_sequences=(geometry['S'],),
        batch_size=geometry['B'], vocabulary_size=architecture['vocabulary_size'])
    if policy['options'].get('enable_const_eval_on_cpu') is not False:
        return False
    expected = dict(policy['options'], enable_const_eval=False, enable_trace=False,
        **{'experimental-enable-dram-space-saving-optimization': True})
    context = result['native_source_compile_context']
    frontend = result['execution']['resident']['packing_audit']['dense_compiled_frozen_frontend']
    return (result['streamed_compile_policy'] == policy
            and scope.get('original_wide_frozen_compiler_options') == expected
            and any(all(call['selected'].get(key) == value for key, value in expected.items())
                    for call in context['calls'])
            and frontend['physical_batch_size'] == geometry['B']
            and frontend['physical_sequence_buckets'] == [geometry['S']]
            and frontend['saved_head_loss_contract'] == scope['contract']
            and frontend['estimated_device_bytes'] == scope['selected_reservation_bytes'])


def _frozen_recorded_owner_scope(program, source_result):
    if (program['device_schedule']['mode'] != 'full_step_resident'
            or program['owner_completion_retirement']['points']
            or program.get('pre_backward_completion_retirement', {}).get('points')
            or 'experimental_compile_load_lifetimes' not in program
            or program.get('initial_optimizer_step', 0) != 0
            or any(key in program for key in ('evaluation_schedule', 'terminal_evaluation',
                   'checkpoint_schedule', 'geometry_variants', 'input_window_variants',
                   'source_execution_variants'))):
        return False
    if pin(source_result['path']) != source_result:
        raise ValueError('Original Source frozen-owner result changed')
    result = read(source_result['path'])
    scope = result.get('native_source_original_frozen_loss') or {}
    if scope.get('actual_frozen_owner_selected') is not True:
        return False
    from .original_frozen_loss import owner_sources
    from frozen_existing_lifetime_nll12342 import CONTRACT

    capacity = scope['planning_capacity_bytes']
    ordinary = scope['ordinary_loss_reservation_bytes']
    if (scope['contract'] != CONTRACT or scope['sources'] != owner_sources()
            or not 0 < scope['selected_reservation_bytes'] <= capacity
            or ordinary <= 0):
        raise ValueError('Original Source frozen-owner pressure contract changed')
    if ordinary <= capacity and not _recorded_frozen_constant_pressure(program, result, scope):
        raise ValueError('Original Source frozen-owner compiler pressure evidence changed')
    return True


def prepare_frozen_recorded_ownership(program, *, source_result, directory):
    """Preserve the recorded lifetimes of the qualified Source loss owner."""
    if _frozen_recorded_owner_scope(program, source_result):
        return restore_original_paged_recorded_ownership(
            program, directory=directory, frozen_source_result=source_result)
    return program


def _direct_frozen_recorded_ownership(program):
    from .bf16_loss_layout import PROOF as TILED_LOSS
    from .normalization import POSTLINK_PRIVATE_PREFIX
    from .original_frozen_lookup import PROOF as FROZEN_LOOKUP
    from .original_large_upload_lifetimes import PROOF_KEY as LARGE_UPLOAD

    loss = program.get(TILED_LOSS)
    private = program.get(POSTLINK_PRIVATE_PREFIX, {})
    if loss is None and private.get("original_loss_compaction_ports"):
        loss = private["program"]
    if ('direct_placement_scope' not in program
            or program['device_schedule']['mode'] != 'full_step_resident'
            or loss is None or not {FROZEN_LOOKUP, LARGE_UPLOAD} <= program.keys()
            or program.get('pre_backward_completion_retirement', {}).get('points')):
        return None
    receipts = [loss, program[FROZEN_LOOKUP], program[LARGE_UPLOAD]]
    if any(pin(item['path']) != item for item in receipts):
        raise ValueError('Original recorded frozen owner lost its verified direct dependencies')
    previous = program['owner_completion_retirement']
    # The original selector consumes stock compile/load points. On this
    # direct path the resource-debt selector supplied a coarser record.
    # Preserve that independently proven input for reverse verification.
    base = dict(program, owner_completion_retirement=dict(previous, points=[]))
    candidate, sources = _original_paged_observer_selection(base)
    result = _recorded_bootstrap_completion(candidate)
    if result is None:
        return None
    candidate, bootstrap = result
    policy = candidate['owner_completion_retirement']
    selection = dict(
        sources=sources, source_phase_plan=program['experimental_owned_forward']['phase_plan'],
        direct_contracts=receipts, previous_owners=previous, bootstrap_completion=bootstrap,
        points=len(policy['points']), physical_completion_required=True)
    return candidate, selection


def prepare_direct_frozen_recorded_ownership(program, *, directory):
    """Restore the original recorded reuse after all stock cuts are present."""
    selection = _direct_frozen_recorded_ownership(program)
    if selection is None:
        return program
    candidate, proof = selection
    proof['simulations'] = [simulate(candidate, count) for count in (5, 24, 65)]
    point = proof['bootstrap_completion']
    row, = candidate['variant_schedule']['cycle']
    required = {entry['source'] for entry in row['entry_bindings'] if entry['kind'] == 'cell'}
    victim = (point['block'], point['before_event'], min(required & set(point['keep_cells'])))
    try:
        simulate(candidate, 5, victim)
    except AssertionError as error:
        proof['removed_future_operand'] = victim
        proof['negative'] = str(error)
    else:
        raise ValueError('Original recorded bootstrap accepted a missing recurrent owner')
    path = directory / 'ORIGINAL_DIRECT_FROZEN_RECORDED_OBSERVER_LIFETIMES.json'
    with path.open('x') as stream:
        json.dump(proof, stream, indent=2)
        stream.write('\n')
    return dict(candidate, **{DIRECT_FROZEN_RECORDED_OWNERS: pin(path)})


def verify_direct_frozen_recorded_ownership(program):

    identity = program[DIRECT_FROZEN_RECORDED_OWNERS]
    if pin(identity['path']) != identity:
        raise ValueError('Original direct recorded owner proof changed')
    receipt = read(identity['path'])
    before = {key: value for key, value in program.items() if key != DIRECT_FROZEN_RECORDED_OWNERS}
    before['owner_completion_retirement'] = receipt['previous_owners']
    result = _direct_frozen_recorded_ownership(decode_direct_lifetimes(before))
    if result is None:
        raise ValueError('Original direct recorded owner proof no longer applies')
    expected, replay = result
    if (expected['owner_completion_retirement'] != program['owner_completion_retirement']
            or any(receipt[key] != value for key, value in replay.items())
            or [row['steps'] for row in receipt['simulations']] != [5, 24, 65]
            or not all(row['all_future_inputs_phi_sources_and_cache_pins_available']
                       for row in receipt['simulations']) or not receipt['negative']):
        raise ValueError('Original direct recorded lifetimes did not reproduce')
    return before


def verify_original_recorded_observer_ownership(program, original):
    field = PAGED_RECORDED_OWNERS if PAGED_RECORDED_OWNERS in program else FROZEN_RECORDED_OWNERS
    identity = program[field]
    if pin(identity['path']) != identity:
        raise ValueError('Original recorded owner proof changed')
    proof = read(identity['path'])
    before = dict(program, owner_completion_retirement=original['owner_completion_retirement'])
    input_observer = proof.get('original_warm_input_observer')
    if input_observer is not None:
        before['experimental_owned_forward'] = original['experimental_owned_forward']
        del before['experimental_original_input_port_diagnostic']
    restored = before
    if field == PAGED_RECORDED_OWNERS:
        supported = program.get('source_HOST_creation_lowering', {}).get('original_paged_recorded_Full')
    else:
        source_result = proof['frozen_source_result']
        capture = program['source_compilation_capture']
        supported = (pin(capture['path']) == capture
                     and read(capture['path'])['source_result'] == source_result
                     and _frozen_recorded_owner_scope(before, source_result))
    if input_observer is not None:
        before, selected = _frozen_input_observer(before)
        if field != FROZEN_RECORDED_OWNERS or selected != input_observer:
            raise ValueError('Original frozen input observer did not reproduce')
    expected, sources = _original_paged_observer_selection(before)
    if 'bootstrap_completion' in proof:
        bootstrap = _recorded_bootstrap_completion(expected)
        if field != FROZEN_RECORDED_OWNERS or bootstrap is None or bootstrap[1] != proof['bootstrap_completion']:
            raise ValueError('Original first-body snapshot did not reproduce the frozen owner fixed point')
        expected, _ = bootstrap
    policy = expected['owner_completion_retirement']
    original_phase = original['experimental_owned_forward']['phase_plan']
    same_sources = sources == proof['sources']
    if field == PAGED_RECORDED_OWNERS and not same_sources:
        # The controller’s immutable producer bytes may be at installed paths.
        old_sources = proof['sources']
        same_sources = ([item['sha256'] for item in old_sources] == [item['sha256'] for item in sources]
                        and all(pin(item['path']) == item for item in old_sources))
    if (not supported
            or expected != program or not same_sources
            or proof['source_phase_plan'] != original_phase or pin(original_phase['path']) != original_phase
            or proof['points'] != len(policy['points'])
            or proof['runtime_observer_roots'] != policy['additional_runtime_observer_roots']):
        raise ValueError('Original recorded owner proof did not reproduce the selected lifetimes')
    return {key: value for key, value in restored.items() if key != field}


def _link_original_static_tile(program, *, cell, tools, directory, direct_initialization=False):
    import os
    import subprocess
    import sys
    from .launch import sdk_library_directories
    from .original_optimizer_loader import ACTIVE

    directory.mkdir()
    input_path = directory/'INPUT_PROGRAM.json'
    input_path.write_text(json.dumps(dict(program, exploratory_candidate=True), indent=2)+'\n')
    binding = directory/'INPUT_RUN.json'
    binding.write_text(json.dumps(dict(program=pin(input_path)))+'\n')
    script = tools['producer_script']
    if pin(script['path']) != script or pin(tools['rewriter']['path']) != tools['rewriter']:
        raise ValueError('Original static upload tool identity changed')
    retransformed = directory/'original-tile-link'
    environment = dict(os.environ, PJRT_DEVICE='CPU', TORCH_DEVICE_BACKEND_AUTOLOAD='0',
                       USE_TORCH_XLA='0', LD_LIBRARY_PATH=os.pathsep.join(sdk_library_directories()))
    environment.pop('LD_PRELOAD', None)
    worker = Path(script['path'])
    authority = worker
    packaged = ACTIVE.get()
    if direct_initialization:
        source = worker.read_text()
        bindings = {
            'R=Path(__file__).resolve().parent': f'R=Path({str(worker.parent)!r})',
            "block=='first'and producer": "block=='initialization'and producer",
            "creator['kind']=='create_borrowed_host'":
                "creator['kind'] in ('create_borrowed_host', 'create_owned_host')",
        }
        for pattern, value in bindings.items():
            if source.count(pattern) != 1:
                raise ValueError('Original static tile initializer interface changed')
            source = source.replace(pattern, value)
        if packaged is None:
            environment['PYTHONPATH'] = os.pathsep.join(
                (str(worker.parent), environment.get('PYTHONPATH', '')))
        worker = directory/'bound-original-static-tile.py'
        worker.write_text(source)
    arguments = ['--run', str(binding), '--cell', str(cell), '--output', str(retransformed)]
    if packaged is None:
        command = [sys.executable, '-B', str(worker), *arguments]
    elif direct_initialization:
        command = packaged.bound_command(worker, original=authority, arguments=arguments)
    else:
        command = packaged.child_command(worker, arguments)
    with (directory/'original-tile-link.log').open('x') as log:
        subprocess.run(command,
                       check=True, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    linked = read(retransformed/'PROGRAM.json')
    if 'exploratory_candidate' not in program:
        del linked['exploratory_candidate']
    unlinked = read(input_path)
    if any(linked[key] != unlinked[key] for key in ('blocks', 'initializers', 'variant_schedule')):
        raise ValueError('Static Tile32 linker changed execution instructions')
    schema = Path(script['path']).parent/'modular-compiled-training-20261028-001/ttnn-opaque-programs-001/qualified_schema.bfbs'
    return linked, pin(retransformed/'TRANSPORT_REVIEW.json'), pin(schema)


def restore_original_static_initialization(program, *, authority, directory):
    """Restore the original immutable Tile32 upload ahead of state allocation."""
    from hoist_static_layout_initialization_1485 import move
    from promote_static_layout_prefix_1694 import promote

    if pin(authority['path']) != authority:
        raise ValueError('Original static upload evidence changed')
    historical = read(authority['path'])
    tile_proof = historical['static_TILE_proof']
    if pin(tile_proof['path']) != tile_proof:
        raise ValueError('Original static Tile32 interface evidence changed')
    tile = read(tile_proof['path'])
    original = tile['static_HOST_creator']
    payload = tile['initializer']
    creators = [op for op in program['blocks']['initialization']
                if op['kind'] == original['kind'] and not op['inputs']
                and all(op[key] == original[key] for key in
                        ('bytes', 'data_type_enum', 'itemsize', 'shape', 'stride'))
                and all(program['initializers'][op['initializer']].get(key) == payload[key]
                        for key in ('bytes', 'kind', 'origin', 'sha256'))]
    if len(creators) != 1:
        raise ValueError('Original immutable upload did not match a unique active creator')
    source, = creators[0]['outputs']
    uses = [(block, op) for block, sequence in program['blocks'].items()
            for op in sequence if source in op['inputs']]
    (block, conversion), = uses
    if block != 'first' or conversion['kind'] != 'toLayout':
        raise ValueError('Original immutable upload has different active consumers')
    cell, = conversion['outputs']
    linked, transport, schema = _link_original_static_tile(
        program, cell=cell, tools=tile, directory=directory)
    moved, change = move(linked, cell)
    proof = directory/'ORIGINAL_STATIC_UPLOAD.json'
    proof.write_text(json.dumps(dict(
        historical_hoist=authority, original_tile_link=transport, schema=schema,
        change=change, CPU_source_only_used_by_layout_conversions=True,
        all_numerical_modules_and_arithmetic_order_unchanged=True), indent=2)+'\n')
    moved['static_layout_initialization_hoist'] = pin(proof)
    # The original prefix mover needs the terminal initialization keep set.
    # Its transient policy is replaced by the ordinary final preparation pass.
    pins = set(moved.get('bootstrap_cache_input_cells_retained_through_device_close', ()))
    end = dict(block='initialization', before_event=len(moved['blocks']['initialization']),
               keep_cells=sorted(backward(moved['blocks']['first'], set()) | pins))
    shadow = dict(moved, bootstrap_cache_input_cells_retained_through_device_close=sorted(pins),
                  owner_completion_retirement=dict(points=[end]))
    promoted, prefix = promote(shadow)
    moved['blocks']['initialization'] = promoted['blocks']['initialization']
    from .liveness import simulate as simulate_liveness
    for steps in (5, 24):
        simulate_liveness(moved, steps)
    receipt = directory/'PREFIX_PROOF.json'
    receipt.write_text(json.dumps(dict(original_prefix=prefix, before_all_other_initializers=True,
        static_hoist=moved['static_layout_initialization_hoist']), indent=2)+'\n')
    moved['original_static_upload_prefix_proof'] = pin(receipt)
    return moved


def restore_original_static_tile_transport(program, *, directory, source_root):
    """Select the original first-step Tile32 upload for matching raw module ports."""
    catalog = STATIC_TILE_CONTRACTS
    images = {row['image']['binary_id']: row['image']['sha256'] for row in program['modules']}
    selected = []
    for contract in read(catalog)['contracts']:
        ports = {(row['original_sha256'], row['root_port']): row['tiled_sha256']
                 for row in contract['root_module_ports']}
        if not {sha for sha, _ in ports} <= set(images.values()):
            continue
        creators = [op for op in program['blocks']['initialization']
                    if not op['inputs'] and all(op.get(key) == value for key, value in contract['creator'].items())
                    and all(program['initializers'][op['initializer']].get(key) == value
                            for key, value in contract['initializer'].items())]
        for creator in creators:
            source, = creator['outputs']
            uses = [(block, op) for block, sequence in program['blocks'].items()
                    for op in sequence if source in op['inputs']]
            if len(uses) != 1 or uses[0][0] != 'first' or uses[0][1]['kind'] != 'toLayout':
                continue
            cell, = uses[0][1]['outputs']
            consumers = [op for sequence in program['blocks'].values()
                         for op in sequence if cell in op['inputs']]
            if any(op['kind'] != 'submit' or op['program'] != 0 for op in consumers):
                continue
            observed = {(images[op['binary_id']], index) for op in consumers
                        for index, binding in enumerate(op['inputs']) if binding == cell}
            if observed == set(ports):
                selected.append((contract, cell, ports))
    if not selected:
        return program
    if len(selected) != 1:
        raise ValueError('Ambiguous original first-step Tile32 transport')
    contract, cell, ports = selected[0]
    tools = {name: dict(contract[name], path=str(source_root/contract[name]['path']))
             for name in ('producer_script', 'rewriter')}
    linked, transport, schema = _link_original_static_tile(
        program, cell=cell, tools=tools, directory=directory)
    changed = read(transport['path'])['changed']
    actual = {(row['original']['image']['sha256'], row['port']): row['candidate']['sha256'] for row in changed}
    if actual != ports:
        raise ValueError('Original first-step Tile32 transport did not reproduce its qualified binaries')
    proof = directory/'ORIGINAL_STATIC_TILE_TRANSPORT.json'
    proof.write_text(json.dumps(dict(original_tile_link=transport, schema=schema, contract=pin(catalog),
                                     producer_script=tools['producer_script']), indent=2)+'\n')
    linked['original_static_tile_transport_proof'] = pin(proof)
    return linked


def original_static_tile_pressure_scope(program):
    """Recover the qualified pressure interval for the actual ABI and recurrence."""
    if 'original_static_tile_transport_proof' not in program:
        return None
    tile, _, dependencies = original_static_tile_proof_dependencies(program)
    authority = pin(STATIC_TILE_CONTRACTS)
    if authority not in dependencies:
        raise ValueError('First-step Tile32 pressure contract changed')
    ports = {(row['original']['image']['sha256'], row['port'], row['candidate']['sha256'])
             for row in tile['changed']}
    matches = []
    for contract in read(STATIC_TILE_CONTRACTS)['contracts']:
        scope = contract.get('owner_pressure_scope')
        expected_ports = {(row['original_sha256'], row['root_port'], row['tiled_sha256'])
                          for row in contract['root_module_ports']}
        if (scope and ports == expected_ports and program['geometry'] == scope['geometry']
                and len(program['variant_schedule']['startup']) == scope['startup_variants']
                and len(program['variant_schedule']['cycle']) == scope['recurrent_variants']):
            matches.append(scope['interval_bytes'])
    if not matches:
        return None
    interval, = matches
    return authority, interval


def original_static_tile_proof_dependencies(program):
    """Bind each read-only ABI rewrite to the original location of its upload."""
    if 'original_static_tile_transport_proof' in program:
        item = program['original_static_tile_transport_proof']
        if pin(item['path']) != item:
            raise ValueError('Original first-step Tile32 proof changed')
        proof = read(item['path'])
        transport = proof['original_tile_link']
        if pin(transport['path']) != transport:
            raise ValueError('Original static transport proof changed')
        tile = read(transport['path'])
        if (tile['producer'] not in program['blocks']['first']
                or tile['static_HOST_creator'] not in program['blocks']['initialization']):
            raise ValueError('Original first-step Tile32 upload changed preparation order')
        return tile, proof['schema'], [item, *proof.values()]
    if 'original_static_upload_prefix_proof' not in program:
        return None, None, []
    item = program['original_static_upload_prefix_proof']
    proof = program['static_layout_initialization_hoist']
    if pin(item['path']) != item or pin(proof['path']) != proof:
        raise ValueError('Original static initialization proof changed')
    prefix = read(item['path'])
    hoist = read(proof['path'])
    transport = hoist['original_tile_link']
    if prefix['static_hoist'] != proof or pin(transport['path']) != transport:
        raise ValueError('Original static transport proof changed')
    tile = read(transport['path'])
    change = hoist['change']
    if program['blocks']['initialization'][:2] != [change['source_creator'], change['producer']]:
        raise ValueError('Static Tile32 tensor is not prepared in the original allocation order')
    return tile, hoist['schema'], [item, proof, hoist['historical_hoist'], transport, hoist['schema']]


def original_static_tile_ancestors(program):
    tile, schema, _ = original_static_tile_proof_dependencies(program)
    if tile is None:
        return {}
    checked = {}
    for row in tile['changed']:
        candidate = row['candidate']
        if pin(candidate['path']) != candidate or candidate['sha256'] in checked:
            raise ValueError('Original static Tile32 candidate identity differs')
        checked[candidate['sha256']] = (row, tile['rewriter'], schema)
    return checked


def verify_original_static_tile(module, ancestry):
    """Reproduce the exact existing linker and its signed operation table."""
    import os
    import subprocess
    import tempfile
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    semantics = original_module('prepare_packed_window_candidate_663').semantics
    port_change = original_module('prepare_static_tile_multiprogram_1475').port_change

    change, rewriter, schema = ancestry
    previous = change['original']
    original = previous['image']
    for item in (original, previous['metadata'], module['metadata'], rewriter, schema):
        if pin(item['path'])['sha256'] != item['sha256']:
            raise ValueError('Static Tile32 numerical ancestry changed')
    if change['binary_id'] != original['binary_id'] or original['binary_id'] != module['image']['binary_id']:
        raise ValueError('Static Tile32 changed the original module identity')
    expected, indices = port_change(read(previous['metadata']['path']), change['port'])
    if (indices != change['layout_only_uses'] or signed_json(semantics(expected)) !=
            signed_json(semantics(read(module['metadata']['path'])))):
        raise ValueError('Static Tile32 changed signed numerical tables')
    with tempfile.TemporaryDirectory(prefix='static-tile-verify-', dir=Path(change['candidate']['path']).parent) as work:
        reproduced = Path(work)/'module.ttnn'
        environment = dict(os.environ)
        environment.pop('LD_PRELOAD', None)
        subprocess.run([rewriter['path'], original['path'], str(reproduced), str(change['port']), schema['path']],
                       stdout=subprocess.DEVNULL, check=True, timeout=120, env=environment)
        if pin(reproduced)['sha256'] != module['image']['sha256']:
            raise ValueError('Static Tile32 did not reproduce its exact prepared binary')
    return previous


def measured_source_storage_owns_destinations(source_result, allocation):
    """Keep retained destinations under the Source owner that planned them."""
    from tt_finetune.runtime.physical_memory_policy import PARALLEL_AFFINE_STORAGE

    report = source_result.get("physical_memory_admission_policy") or {}
    if report.get("allocator_planning_domain") != PARALLEL_AFFINE_STORAGE:
        return False
    from tt_finetune.runtime.dense_parallel_training_memory import CONTRACT
    from .probe import read_allocator_observation

    if allocation is None:
        raise ValueError("Measured Source storage has no matching Native allocator observation")
    memory = read_allocator_observation(allocation)
    recorded = report.get("allocator_observation") or {}
    if recorded.get("available_bytes") != memory["available_bytes"]:
        raise ValueError("Measured Source and Native storage budgets differ")
    execution = source_result.get("execution") or {}
    resident = execution.get("resident") or {}
    audit = resident.get("packing_audit") or {}
    storage = audit.get("dense_compiled_parallel_memory") or {}
    if storage.get("engine_memory_contract") != CONTRACT:
        return False
    if (storage.get("observed_source_planning_capacity_bytes") != memory["available_bytes"]
            or storage.get("complete_public_engine_reservation") is not True
            or storage.get("device_budget_unchanged") is not True):
        raise ValueError("Measured Source destination ownership is incomplete")
    # The original completed-layer owner is handled by the same selector.
    # When it keeps the destinations, no independent reset allocator may
    # claim that scratch based only on an empty-card observation.
    retained = storage.get("persistent_layer_destination_bytes")
    return type(retained) is int and retained > 0


def original_dense_epoch_scope(program):
    """Match the original dense reset transport against the actual typed ports."""
    import hashlib
    compile_policy = original_module('plan_full_reset_epoch_targets9418').compile_policy

    scope = read(Path(__file__).parent / 'resources/normalization/original-dense-epoch-targets-v3.json')
    if (program['geometry'] != scope['geometry']
            or not program.get('experimental_owned_forward')
            or not any(recipe['kind'] == 'source_defined_dense_identity_v1'
                       for recipe in program['initializers'].values())):
        return None
    dense_sites = sum(recipe['kind'] == 'source_defined_dense_identity_v1'
                      for recipe in program['initializers'].values())
    if dense_sites != scope['dense_initializers']:
        return None
    try:
        policy = compile_policy(program)
    except AssertionError:
        return None
    ports = sorted((row['descriptor_sha256'], row['bytes']) for row in policy['pairs'])
    identity = hashlib.sha256(json.dumps(ports, separators=(',', ':')).encode()).hexdigest()
    if (len(ports) != scope['targets']
            or policy['predicted_avoided_target_bytes'] != scope['predicted_avoided_target_bytes']
            or identity != scope['descriptor_multiset_sha256']):
        return None
    return scope


def future_live_dense_reset_aliases(program, policy):
    """Check the original reset candidates against typed aliases in the first body."""
    from collections import defaultdict

    targets = {row["first_event"]: row["first_output"] for row in policy["pairs"]}
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    layouts = {row["label"]: row for row in program["layouts"]}
    metadata = {}

    def graph(binary, index):
        if binary not in metadata:
            item = modules[binary]
            if pin(item["path"]) != item:
                raise ValueError("Dense reset ownership metadata changed")
            metadata[binary] = read(item["path"])["programs"]
        return metadata[binary][index]

    descriptors, origins, conflicts = {}, {}, {}

    def protect(cell):
        if cell in origins:
            conflicts.setdefault(cell, set()).update(origins[cell])

    for index, event in enumerate(program["blocks"]["first"]):
        if index == program["completion_indices"]["first"]:
            for cell in event["inputs"]:
                protect(cell)
        inputs = [(descriptors.get(cell), origins.get(cell, ())) for cell in event["inputs"]]
        for cell in event["outputs"]:
            descriptors.pop(cell, None)
            origins.pop(cell, None)
        if event["kind"] == "submit":
            typed = graph(event["binary_id"], event["program"])
            input_origins = defaultdict(list)
            for port, (_, roots) in zip(typed["inputs"], inputs, strict=True):
                if roots:
                    input_origins[port["global_id"]].append((port["desc"], roots))
            for cell, port in zip(event["outputs"], typed["outputs"], strict=True):
                desc = descriptors[cell] = port["desc"]
                aliases = {root for incoming, roots in input_origins[port["global_id"]]
                           if incoming == desc for root in roots}
                if aliases:
                    origins[cell] = aliases
        elif event["kind"] == "toLayout":
            cell, = event["outputs"]
            layout = layouts[event["layout"]]
            desc = descriptors[cell] = graph(layout["binary_id"], layout["program"])["inputs"][layout["port"]]["desc"]
            (incoming, roots), = inputs
            if index in targets:
                if targets[index] != cell:
                    raise ValueError("Dense reset target changed during alias analysis")
                origins[cell] = {cell}
            elif incoming == desc and roots:
                # An identical device descriptor may preserve the input buffer.
                origins[cell] = roots

    schedule = program["variant_schedule"]
    cycle, = schedule["cycle"]
    for cell in program["completion_keep_cells"]["first"]:
        protect(cell)
    for cell in program["bootstrap_cache_input_cells_retained_through_device_close"]:
        protect(cell)
    for bindings in (program.get("first_bindings", ()), program.get("first_step_final_bindings", ()),
                     program.get("final_bindings", ()), program.get("steady_bindings", ()),
                     schedule["startup_final_bindings"], cycle["bindings"],
                     cycle["entry_bindings"], cycle["final_bindings"]):
        for binding in bindings:
            if binding["kind"] == "cell":
                protect(binding["source"])
    return [{"future_cell": cell, "reset_targets": sorted(roots)} for cell, roots in sorted(conflicts.items())]


def exclude_future_live_dense_reset_aliases(program, policy):
    conflicts = future_live_dense_reset_aliases(program, policy)
    if not conflicts:
        return policy, conflicts
    unsafe = {target for row in conflicts for target in row["reset_targets"]}
    pairs = [row for row in policy["pairs"] if row["first_output"] not in unsafe]
    return dict(policy, pairs=pairs, predicted_avoided_target_bytes=sum(row["bytes"] for row in pairs)), conflicts


def prepare_original_dense_epoch_targets(program, *, scope, directory, require_complete_dense_cohort=False,
                                         project_existing_prefixes=False, verify_direct_subset=False):
    """Apply the existing dense reset planner to the current typed graph."""
    if scope is None and "experimental_device_prefix_initializers" in program and not project_existing_prefixes:
        return program
    authority = scope["original_program"] if scope is not None else None
    compact = dict(program, experimental_compact_source_identity_resets=True,
                   experimental_compact_padded_identity_resets=True)
    planned = restore_disjoint_epoch_reset_targets(
        compact, authority=authority, directory=directory, dense_source=True,
        project_existing_prefixes=project_existing_prefixes,
        require_complete_dense_cohort=require_complete_dense_cohort,
        verify_direct_subset=verify_direct_subset)
    return planned if "experimental_epoch_disjoint_reset_targets" in planned else program


def restore_disjoint_epoch_reset_targets(program, *, authority=None, directory, dense_source=False,
                                         row_major=False, project_existing_prefixes=False,
                                         require_complete_dense_cohort=False, verify_direct_subset=False):
    """Use the original future-live proof for physically guarded reset targets."""
    from collections import Counter
    if dense_source:
        original = original_module('plan_full_reset_epoch_targets9418')
    elif row_major:
        from . import plan_disjoint_epoch_reset_targets9383 as original
    else:
        import plan_disjoint_epoch_reset_targets9383 as original

    def compile_policy(value):
        if row_major:
            return original.compile_policy(value, row_major=True)
        return original.compile_policy(value)

    if authority is not None and not program.get('experimental_compact_padded_identity_resets'):
        raise ValueError('Original disjoint reset reuse lacks the verified padded transport')
    try:
        candidate = compile_policy(program)
    except AssertionError:
        if authority is not None:
            raise
        return program
    if require_complete_dense_cohort:
        initializers = program["initializers"]
        for side, block in (("first", "first"), ("cycle", candidate["cycle_block"])):
            owners = Counter(str(op["initializer"]) for op in program["blocks"][block]
                if "initializer" in op and initializers[str(op["initializer"])]["kind"]
                == "source_defined_dense_identity_v1")
            pairs = Counter(str(row[side + "_factory"]) for row in candidate["pairs"])
            # Only the recurring destinations need complete coverage. The
            # original planner selects a subset of first-body owners whose
            # physical storage is free after startup completes.
            if pairs - owners or (side == "cycle" and pairs != owners):
                return program
    dense_aliases = None
    if dense_source and authority is None:
        if verify_direct_subset:
            # The original runtime pairs only the explicitly selected targets.
            # Keep separate storage for any pair whose first target can alias
            # a future-live owner. The physical range proof still runs.
            candidate, dense_aliases = exclude_future_live_dense_reset_aliases(program, candidate)
            if not candidate["pairs"]:
                return program
        else:
            dense_aliases = future_live_dense_reset_aliases(program, candidate)
            if dense_aliases:
                # Preserve complete-cohort admission for the original callers.
                directory.mkdir()
                (directory/'HOST_POLICY_DECLINE.json').write_text(json.dumps(dict(
                    original_policy=candidate['contract'], planner=pin(original.__file__),
                    reason='DENSE_RESET_PLAN_CONFLICTS_WITH_TYPED_FUTURE_LIVE_OWNERS',
                    original_candidate_pairs=len(candidate['pairs']),
                    original_candidate_bytes=candidate['predicted_avoided_target_bytes'],
                    future_live_aliases=dense_aliases), indent=2)+'\n')
                return program
    if authority is not None:
        if pin(authority['path']) != authority:
            raise ValueError('Original epoch-reuse evidence changed')
        expected = read(authority['path'])['experimental_epoch_disjoint_reset_targets']

        def signatures(policy):
            return Counter((row['descriptor_sha256'], row['bytes']) for row in policy['pairs'])

        if (candidate['contract'] != expected['contract'] or signatures(candidate) != signatures(expected)
                or candidate['predicted_avoided_target_bytes'] != expected['predicted_avoided_target_bytes']):
            raise ValueError('Original epoch-reuse reset descriptors or byte extent changed')
    negative = copy.deepcopy(program)
    live = {row['first_output'] for row in candidate['pairs']}
    negative['completion_keep_cells']['first'] = sorted(set(negative['completion_keep_cells']['first']) | live)
    try:
        alternative = compile_policy(negative)
    except AssertionError:
        future_live_rejected = True
    else:
        future_live_rejected = not live.intersection(row['first_output'] for row in alternative['pairs'])
    if not future_live_rejected:
        raise ValueError('Original epoch planner selected a future-live owner')
    if row_major:
        candidate['original_row_major_reset_transport'] = True
    effective, projection = candidate, None
    if project_existing_prefixes:
        try:
            effective, projection = prefix_epoch_reset_targets(program, candidate)
        except IncompatibleEpochResetOwners:
            return program
        if projection is None:
            return program
    directory.mkdir()
    receipt = directory/'HOST_POLICY_REVIEW.json'
    reference = (dict(historical_authority=authority, matches_original_descriptor_multiset=True)
                 if authority is not None else {})
    if dense_aliases is not None:
        reference['typed_future_live_alias_exclusions'] = dense_aliases
    if row_major:
        reference['original_row_major_reset_transport'] = True
    if projection is not None:
        reference['existing_compact_prefix_projection'] = projection
    receipt.write_text(json.dumps(dict(**reference, planner=pin(original.__file__),
        pairs=len(candidate['pairs']), predicted_avoided_target_bytes=candidate['predicted_avoided_target_bytes'],
        all_selected_future_live_sources_rejected=True, actual_runtime_overlap_guard_required=True),
        indent=2)+'\n')
    return {**program, 'experimental_epoch_disjoint_reset_targets': effective,
            'original_epoch_disjoint_reset_policy_proof': pin(receipt)}


def prepare_direct_dense_epoch_targets(program, *, runtime_contract, observation, directory):
    """Reuse the original V3 lifespan proof for Direct dense reset owners."""
    from .memory_policy import pre_model_command_capacity
    from .normalization import has_original_packed_state_reader
    from .source_prefix_initialization import PREFIX_POLICY

    if ("original_physical_dense_epoch_disjoint_reset_target_reuse_v3"
            not in runtime_contract["runtime_capabilities"]
            or program.get("schema") != "experimental_compact_training_program_variants_v3"
            or program.get("trace_replay") is not False
            or program.get("initial_optimizer_step", 0) != 0
            or not 1 <= program["experimental_owned_forward"]["training_steps"] <= 24
            or program.get("experimental_compact_streamed_identity_resets")
            or any(key in program for key in (
                "experimental_epoch_disjoint_reset_targets", "geometry_variants", "input_window_variants",
                "source_execution_variants", "terminal_evaluation", "evaluation_schedule", "checkpoint_schedule"))):
        return program
    schedule = program["variant_schedule"]
    if schedule["startup"] or len(schedule["cycle"]) != 1 or not schedule["cycle"][0]["dynamic_scalar"]:
        return program
    if not any(row["kind"] == "source_defined_dense_identity_v1" for row in program["initializers"].values()):
        return program
    capacity = pre_model_command_capacity(program, observation)
    if capacity is None or not capacity["full_command_possible"]:
        return program
    project_prefixes = PREFIX_POLICY in program
    if project_prefixes:
        authority = program.get("original_direct_dense_prefix")
        if authority is None:
            return program
        if pin(authority["path"]) != authority:
            raise ValueError("Original dense prefix proof changed before reset planning")
        proof = read(authority["path"])
        if (proof.get("original_command_pressure_selects_tier") is not True
                or proof.get("threshold_bytes") != 1 << 20
                or proof.get("original_dense_replay_memory") is not None
                or proof.get("observation") != observation or proof.get("command_capacity") != capacity):
            return program
        # V3 checks every eligible interleaved reset pair. Prefix-owned
        # pairs are projected out and all other owners keep their lifetimes.
    # The original packed-reader preparation reused a proved subset of
    # reset owners. Unpaired factories keep their existing allocation and
    # reset path. The planner still rejects aliases with future owners.
    partial_cohort = project_prefixes or has_original_packed_state_reader(program)
    # Scope a partial pool to the same finite two-body Direct contract used by
    # ordinary reset planning. The runtime owns the unpaired stores separately.
    verified_direct = (program.get("original_finite_streamed_reset_horizon") is True
                       and program.get("all_submit_inputs_MAY_READ_WRITE") is True
                       and program.get("no_physical_alias_or_readonly_credit") is True
                       and "direct_placement_scope" in program)
    return prepare_original_dense_epoch_targets(program, scope=None, directory=directory,
                                                require_complete_dense_cohort=not (partial_cohort or verified_direct),
                                                project_existing_prefixes=project_prefixes,
                                                verify_direct_subset=verified_direct)


def prepare_direct_streamed_epoch_targets(program, *, runtime_contract, observation, directory):
    """Reuse the original reset lifetime plan for proven streamed startup owners."""
    from .memory_policy import pre_model_command_capacity
    from .source_prefix_initialization import (
        DIRECT_STREAMED_PASS, EPOCH_RESET_TARGETS, PREFIX_POLICY, prepare_ordinary_generated_startup,
    )

    capabilities = runtime_contract['runtime_capabilities']
    if ('original_physical_row_major_epoch_reset_targets_v1' not in capabilities
            or 'original_physical_epoch_disjoint_reset_target_reuse_v2' not in capabilities
            or program.get('original_finite_streamed_reset_horizon') is not True
            or not program.get('experimental_compact_streamed_identity_resets')
            or program.get('experimental_compact_padded_identity_resets', False)
            or EPOCH_RESET_TARGETS in program):
        return program
    schedule = program['variant_schedule']
    if (schedule['startup'] or len(schedule['cycle']) != 1
            or not schedule['cycle'][0]['dynamic_scalar']
            or any(key in program for key in ('geometry_variants', 'input_window_variants',
                'source_execution_variants', 'terminal_evaluation', 'evaluation_schedule'))):
        return program
    capacity = pre_model_command_capacity(program, observation)
    if capacity is None or not capacity['full_command_possible']:
        return program
    composition = program.get('original_optimization_composition')
    if composition is None:
        return program
    if pin(composition['path']) != composition:
        raise ValueError('Original streamed optimization composition changed')
    reviews = [row['result'] for row in read(composition['path'])['selections']
               if row['pass_name'] == DIRECT_STREAMED_PASS]
    from .ownership import prepare_finite_reset_retirement

    if not reviews:
        if PREFIX_POLICY in program:
            return program
        generated = prepare_ordinary_generated_startup(program,
            directory=directory.with_name("original-generated-startup"))
        if generated is program:
            return program
        selected = restore_disjoint_epoch_reset_targets(generated, directory=directory, row_major=True)
        return prepare_finite_reset_retirement(selected) if EPOCH_RESET_TARGETS in selected else program
    review, = reviews
    if pin(review['path']) != review:
        raise ValueError('Original streamed startup proof changed')
    if not read(review['path']).get('ordinary_generated_startup_sites'):
        return program
    program = restore_disjoint_epoch_reset_targets(program, directory=directory, row_major=True,
                                                    project_existing_prefixes=True)
    return prepare_finite_reset_retirement(program)


class IncompatibleEpochResetOwners(ValueError):
    """The original runtime cannot bind both reset representations at these sites."""


def prefix_epoch_reset_targets(program, full_policy):
    """Keep ordinary epoch-target pairs whose first and recurrent full uploads still exist."""
    from hashlib import sha256
    from .source_prefix_initialization import (
        _first_use_sites, compact_source_modules, DYNAMIC_PREFIX, MIXED_PREFIX,
    )

    prefix = program.get('experimental_device_prefix_initializers')
    if not prefix or not full_policy:
        return full_policy, None
    tag = 'experimental_device_prefix_initializer'
    dynamic = {module['binary_id'] for module in compact_source_modules(program)}
    cycle = full_policy['cycle_block']
    blocks = program['blocks']
    retained, compact = [], []
    for row in full_policy['pairs']:
        first = blocks['first'][row['first_event']].get(tag, {}).get('binary_id') in dynamic
        recurring = blocks[cycle][row['cycle_event']].get(tag, {}).get('binary_id') in dynamic
        if first != recurring:
            raise IncompatibleEpochResetOwners('An epoch reset pair has only one dynamic prefix owner')
        (compact if first else retained).append(row)
    if not compact:
        return full_policy, None
    if not retained:
        raise IncompatibleEpochResetOwners('The original epoch reset contract requires an ordinary target')
    if (prefix['contract'] not in (DYNAMIC_PREFIX, MIXED_PREFIX)
            or full_policy['predicted_avoided_target_bytes'] != sum(row['bytes'] for row in retained + compact)):
        raise ValueError('Dynamic prefix ownership or the original epoch byte extent changed')

    # The original planner binds a full descriptor and excludes every future-live first
    # output. The original prefix binder must name the actual first-read HOST factory
    # at both ends, with the same emitted descriptor and a dedicated eight-page input.
    actual = {(block, index): factory for block, index, factory in _first_use_sites(program, 0)
              if block in ('first', cycle) and tag in blocks[block][index]}
    modules = {m['binary_id']: m for m in prefix['modules']}
    descriptors = {}
    for row in compact:
        for block, side in (('first', 'first'), (cycle, 'cycle')):
            index = row[side + '_event']
            event = blocks[block][index]
            binding = event[tag]
            factory = actual.get((block, index))
            name = row[side + '_factory']
            if (factory is None or binding['factory'] != factory or binding['initializer'] != name
                    or factory['initializer'] != name or factory['bytes'] != row['bytes']
                    or event['outputs'] != [row[side + '_output']] or event['layout'] != row[side + '_layout']
                    or event['retain_option'] != 1 or 'evaluation' in event or 'evaluation' in factory):
                raise ValueError('Dynamic prefix epoch reset does not own the original conversion')
            module = modules[binding['binary_id']]
            recipe = program['initializers'][name]
            if (factory['shape'] != module['shape'] or factory['data_type_enum'] != module['dtype']
                    or any(recipe[key] != factory[key] for key in ('bytes', 'itemsize', 'data_type_enum'))):
                raise ValueError('Dynamic prefix epoch reset does not reproduce the original factory')
            if module['binary_id'] not in descriptors:
                item = module['metadata']
                if pin(item['path']) != item:
                    raise ValueError('Dynamic prefix reset metadata changed')
                # The original runtime submits program zero. The second program
                # is the compiler's source-toLayout descriptor witness.
                graph = read(item['path'])['programs'][0]
                src, = graph['inputs']
                dst, = graph['outputs']
                # Geometry is the only possible difference between the compact input
                # and full output of this original typed, interleaved device module.
                expected = dict(dst['desc'], shape=[32, 256], local_shape=[32, 256])
                if src['desc'] != expected:
                    raise ValueError('Dynamic prefix reset requires its complete eight-page device input')
                descriptors[module['binary_id']] = sha256(json.dumps(dst['desc'], sort_keys=True).encode()).hexdigest()
            if descriptors[module['binary_id']] != row['descriptor_sha256']:
                raise ValueError('Dynamic prefix reset output differs from the original epoch target')

    compact_bytes = sum(row['bytes'] for row in compact)
    ordinary_bytes = sum(row['bytes'] for row in retained)
    audit = dict(original_pairs=len(full_policy['pairs']), ordinary_pairs=len(retained),
                 compact_owned_pairs=len(compact), original_predicted_full_target_bytes=full_policy['predicted_avoided_target_bytes'],
                 compact_owned_original_target_bytes=compact_bytes, ordinary_predicted_full_target_bytes=ordinary_bytes,
                 compact_pair_roster_sha256=sha256(json.dumps(compact, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
    return dict(full_policy, pairs=retained, predicted_avoided_target_bytes=ordinary_bytes), audit


def verify_disjoint_epoch_reset_targets(program):
    from .source_prefix_initialization import EPOCH_CAPACITY_PREFIX_PROOF, verify_epoch_capacity_prefix

    if EPOCH_CAPACITY_PREFIX_PROOF in program:
        program = verify_epoch_capacity_prefix(program)
    item = program['original_epoch_disjoint_reset_policy_proof']
    if pin(item['path']) != item:
        raise ValueError('Original epoch-reuse proof changed')
    receipt = read(item['path'])
    for evidence in (receipt['planner'], receipt.get('historical_authority')):
        if evidence is None:
            continue
        if pin(evidence['path']) != evidence:
            raise ValueError('Original epoch-reuse source or evidence changed')
    if receipt.get('original_row_major_reset_transport'):
        from .plan_disjoint_epoch_reset_targets9383 import compile_policy

        full = compile_policy(program, row_major=True)
        full['original_row_major_reset_transport'] = True
    elif program.get('experimental_compact_source_identity_resets'):
        compile_policy = original_module('plan_full_reset_epoch_targets9418').compile_policy

        full = compile_policy(program)
    else:
        from plan_disjoint_epoch_reset_targets9383 import compile_policy

        full = compile_policy(program)
    if 'typed_future_live_alias_exclusions' in receipt:
        full, aliases = exclude_future_live_dense_reset_aliases(program, full)
        if aliases != receipt['typed_future_live_alias_exclusions']:
            raise ValueError('Original dense reset alias exclusions changed')
    if (len(full['pairs']) != receipt['pairs']
            or full['predicted_avoided_target_bytes'] != receipt['predicted_avoided_target_bytes']):
        raise ValueError('Original epoch-reuse proof no longer covers the full planner output')
    effective, projection = prefix_epoch_reset_targets(program, full)
    if (effective != program['experimental_epoch_disjoint_reset_targets']
            or ('existing_compact_prefix_projection' in receipt
                and receipt['existing_compact_prefix_projection'] != projection)):
        raise ValueError('Original epoch-reuse policy did not reproduce on the selected graph')
    return receipt
