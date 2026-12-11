"""Original compile/load lifetime preparation from 12990 and 8253."""

from copy import deepcopy

from .liveness import backward
from .original_linear_metadata_lifetimes import compile_module_dependency_policy, compile_policy
from .structural import pin, read


def compile_stock_lifetimes(parent, *, phase_plan, capture=None):
    """Bind the original owner policy using the captured or final linked phases."""
    assert not parent['owner_completion_retirement']['points']
    assert parent['variant_schedule']['retention'] == 'COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT'
    original = deepcopy(parent)
    original.setdefault('pre_backward_completion_retirement', dict(points=[]))
    assert pin(phase_plan['path']) == phase_plan
    phase_partitions = read(phase_plan['path'])['phase_partitions']
    # Current linkers remap Source event positions. The 1678 adapter supplies
    # the actual optimizer boundary from the final signed partition.
    if parent.get('source_HOST_creation_lowering', {}).get('original_paged_recorded_Full') is not None:
        # The original paged graph derived these cuts before adding streamed
        # identity certificates to its literal initializers.
        policy = compile_module_dependency_policy(original)
    elif capture is None:
        policy = compile_policy(original, phase_partitions=phase_partitions)
    else:
        policy = compile_policy(original, capture)
    rows = {'first': original['completion_keep_cells']['first']}
    rows.update({row['block']: row['completion_keep_cells'] for row in original['variant_schedule']['startup'] + original['variant_schedule']['cycle']})
    existing = {(point['block'], point['before_event']) for point in policy['points']}
    pins = set(original['bootstrap_cache_input_cells_retained_through_device_close'])
    added = []
    for block, parts in phase_partitions.items():
        region, = [part for part in parts if part['phase'] == 'gradient_processing_clipping_and_AdamW']
        sequence = original['blocks'][block]
        for index in range(region['start_event'], region['end_event_exclusive']):
            if sequence[index]['kind'] != 'submit' or (block,index) in existing:
                continue
            point = dict(block=block, before_event=index,
                keep_cells=sorted(backward(sequence[index:], set(rows[block])) | pins),
                reason='PREPARATION_ONLY_PACKED_STATE_MODULE_COMPLETION')
            policy['points'].append(point)
            added.append(dict(block=block,before_event=index))
    required_packed = {(block, index) for block, parts in phase_partitions.items()
        for part in parts if part['phase'] == 'gradient_processing_clipping_and_AdamW'
        for index in range(part['start_event'], part['end_event_exclusive'])
        if original['blocks'][block][index]['kind'] == 'submit'}
    assert required_packed and required_packed <= {(point['block'], point['before_event']) for point in policy['points']}, 'PACKED_STATE_COMPLETION_BOUNDARY_MISSING'
    policy['packed_state_boundaries_already_present'] = sorted(required_packed - {(x['block'], x['before_event']) for x in added})
    policy['points'].sort(key=lambda point:(point['block'],point['before_event']))
    policy['preparation_only_packed_state_boundaries'] = added
    policy['source_phase_plan'] = phase_plan
    contract = dict(
        contract='COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1',
        owner_policy=policy,
        first_completion_keep_cells=parent['completion_keep_cells']['first'],
        variant_completion_keep_cells={row['block']: row['completion_keep_cells']
            for row in parent['variant_schedule']['startup'] + parent['variant_schedule']['cycle']},
        genuine_CQ_completion_before_release=True,
        initial_snapshot_and_all_opaque_cache_pins_still_owned=True,
        no_recorded_training_lifetime_or_numerical_change=True,
        producer=pin(__file__))
    return contract


def bind_initialization_observers(program, stock_lifetimes):
    """Keep the original physical observers live across initialization."""
    observers=set(program['experimental_owned_forward']['optimizer_state_cells'])|set(program['experimental_owned_forward']['final_optimizer_state_cells'])
    point,=[x for x in stock_lifetimes['owner_policy']['points']if x['block']=='initialization']
    assert point['before_event']==len(program['blocks']['initialization'])
    point['keep_cells']=sorted(set(point['keep_cells'])|observers)
    stock_lifetimes['initialization_retirement_with_observer_roots']=True
    stock_lifetimes['initialization_observer_roots']=sorted(observers)
    assert observers<=set(point['keep_cells'])
    return observers
