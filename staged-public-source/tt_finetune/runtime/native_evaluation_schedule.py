"""Source-owned evaluation sites in a compiled training schedule.

Sites name reusable instruction positions. Events name actual observations at
optimizer/microbatch boundaries. Neither is a training update or an oracle.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json


CONTRACT = 'SOURCE_ORDERED_READ_ONLY_EVALUATION_EVENTS_V2'


def evaluation_boundaries(policy, *, initial, steps, epoch_ends=None):
    """Map the actual invocation to local evaluation boundaries."""
    strategy = policy['strategy']
    if type(initial) is not int or initial < 0 or type(steps) is not int or steps < 1:
        raise ValueError('Evaluation requires a nonempty optimizer update interval')
    if strategy == 'steps':
        interval = policy['steps']
        if type(interval) is not int or interval < 1:
            raise ValueError('Evaluation interval must be positive')
        first = interval - initial % interval
        periodic = range(first, steps + 1, interval)
    elif strategy == 'epoch':
        if epoch_ends is None or len(epoch_ends) != steps or any(type(flag) is not bool for flag in epoch_ends):
            raise ValueError('Epoch evaluation requires the actual prepared update boundaries')
        periodic = (i for i, end in enumerate(epoch_ends, start=1) if end)
    else:
        raise ValueError('Unknown evaluation cadence')
    result = [(0, 'start')] if policy['on_start'] else []
    result.extend((update, strategy) for update in periodic)
    if policy['on_end'] and (not result or result[-1][0] != steps):
        result.append((steps, 'end'))
    return result


def input_evaluation_boundaries(policy, metadata, *, initial, steps):
    """Resolve evaluation events from the actual prepared training input tape."""
    epoch_ends = None
    if policy["strategy"] == "epoch":
        from .native_epoch_boundaries import require

        epochs = metadata.get("optimizer_update_epochs", ())
        if len(epochs) != steps or any(type(epoch) is not int or epoch < 0 for epoch in epochs):
            raise ValueError("Epoch evaluation needs the actual prepared update epochs")
        epoch_ends = require(metadata.get("epoch_boundaries"), steps=steps)
    return evaluation_boundaries(policy, initial=initial, steps=steps, epoch_ends=epoch_ends)


def source_event_frames(plan, real):
    declaration = plan.get('source_evaluations')
    if declaration is None:
        return ()
    document = declaration['document']
    frames = real.get('evaluation_event_frames', ())
    expected = [(event['event_id'], row['frame'])
                for event in document['events'] for row in event['batches']]
    if [(row['event_id'], row['frame']) for row in frames] != expected:
        raise ValueError('Evaluation event/frame bindings differ from the actual Source schedule')
    calls = set()
    for row in frames:
        event = document['events'][row['event_id']]
        if row['after_local_updates'] != event['after_local_updates']:
            raise ValueError('Evaluation frame belongs to another training boundary')
        begin, end = row['forward'][0], row['readback'][1]
        observed = [op for op in plan['events'] if begin <= op['call_id'] < end]
        reads = [op['call_id'] for op in observed if op['kind'] == 'to_host']
        if reads != [row['scalar_readback_call']] or not observed:
            raise ValueError('Evaluation frame must retain its one actual scalar observation')
        actual = {op['call_id'] for op in observed}
        if calls & actual:
            raise ValueError('Two evaluation frames own the same Source instruction')
        calls.update(actual)
        roles = [port['role'] for port in row['ports']]
        prefix = f"evaluation.frame{row['frame']}."
        if len(roles) != len(set(roles)) or any(not role.startswith(prefix) for role in roles):
            raise ValueError('Evaluation inputs need stable frame-scoped roles')
    return tuple(frames)


def wire_ports(row, port_contract):
    prefix = f"evaluation.frame{row['frame']}."
    result = []
    for port in row['ports']:
        if not port['role'].startswith(prefix):
            raise ValueError('Evaluation wire role lost its explicit frame scope')
        result.append(dict(port_contract(port), role=port['role'][len(prefix):],
                           scoped_role=port['role']))
    return result


def build_schedule(plan, frames, blocks, body_source_update, port_contract):
    """Seal literal sites; the runtime binds actual event inputs separately."""
    declaration = plan['source_evaluations']
    document = declaration['document']
    rows_by_event = {}
    for row in frames:
        rows_by_event.setdefault(row['event_id'], []).append(row)
    sites = []
    seen = set()
    for block, sequence in blocks.items():
        if block == 'body':
            continue  # Loader compatibility alias, never another execution site.
        grouped = {}
        for index, op in enumerate(sequence):
            tag = op.get('evaluation')
            if tag is not None:
                grouped.setdefault(tag['site'], []).append((index, op))
        for name, instructions in grouped.items():
            tag = instructions[0][1]['evaluation']
            row = next(row for row in frames
                       if row['scalar_readback_call'] == instructions[-1][1]['source_call'])
            if name in seen or instructions[-1][1]['kind'] != 'to_host':
                raise ValueError('Evaluation site has no unique final scalar')
            seen.add(name)
            indices = [index for index, _ in instructions]
            if indices != list(range(indices[0], indices[-1] + 1)):
                raise ValueError('Evaluation site is not a contiguous literal instruction span')
            sites.append(dict(site=name, block=block, frame=row['frame'],
                begin_event=indices[0], end_event_exclusive=indices[-1] + 1,
                completion_index=indices[-1], geometry=row['geometry'],
                ports=wire_ports(row, port_contract), source_event_id=row['event_id'],
                last_frame=tag['last_frame']))
    by_block = {}
    for site in sites:
        by_block.setdefault(site['block'], []).append(site)
    training_input_begin_event = {}
    for block, update in body_source_update.items():
        row = plan['steps'][update - 1]
        begin = row.get('training_input_begin_call', row['begin_call'])
        indices = [index for index, op in enumerate(blocks[block]) if op['source_call'] >= begin]
        if not indices or blocks[block][indices[0]].get('evaluation'):
            raise ValueError('Training input boundary cannot execute an evaluation producer')
        training_input_begin_event[block] = indices[0]
    # Events retain actual clocks and typed producer declarations. No loss,
    # gradient, adapter or optimizer observation is an executable input.
    events = []
    for event in document['events']:
        rows = rows_by_event[event['event_id']]
        events.append(dict(event_id=event['event_id'],
            after_local_updates=event['after_local_updates'],
            absolute_optimizer_step=event['absolute_optimizer_step'],
            absolute_micro_step=event['absolute_micro_step'], reason=event['reason'],
            source_dropout_state=deepcopy(event['state']['before']['dropout']),
            frames=[dict(frame=row['frame'], geometry=row['geometry'],
                         ports=wire_ports(row, port_contract)) for row in rows]))
    if not sites:
        raise ValueError('Source evaluation events have no emitted numerical sites')
    return dict(contract=CONTRACT, source=declaration['identity'],
        policy=deepcopy(document['policy']), source_training_steps=len(plan['steps']),
        events=events, sites=sites, training_input_begin_event=training_input_begin_event,
        optimizer_updates=0, training_RNG_advances=0,
        source_instruction_order_preserved=True,
        finite_prestaged_input_scope=True, ongoing_streaming_acceptance=False)


def observation_indices(program,block,instructions):
    """Only declared, contiguous inference sites may defer extra scalar reads."""
    schedule=program.get('evaluation_schedule')
    tagged={index for index,op in enumerate(instructions)if 'evaluation'in op}
    if schedule is None:
        if tagged:raise ValueError('Evaluation instructions lack their Source schedule')
        return frozenset()
    if schedule.get('contract')!=CONTRACT:
        raise ValueError('Unknown Source evaluation schedule')
    covered=set();reads=set()
    for site in schedule['sites']:
        if site['block']!=block:continue
        begin,end,completion=site['begin_event'],site['end_event_exclusive'],site['completion_index']
        if not 0<=begin<=completion==end-1<len(instructions):
            raise ValueError('Evaluation site escaped its literal instruction span')
        for index in range(begin,end):
            op=instructions[index];tag=op.get('evaluation',{})
            if (index in covered or tag.get('site')!=site['site']or tag.get('frame')!=site['frame']
                    or tag.get('first_instruction')is not(index==begin)
                    or tag.get('observation')is not(index==completion)
                    or tag.get('last_frame')!=site['last_frame']):
                raise ValueError('Evaluation instruction ownership changed')
            covered.add(index)
            if op['kind']=='to_host':
                specs=op.get('readbacks',[])
                if (index!=completion or op.get('blocking')is not True or len(specs)!=1
                        or specs[0].get('shape')!=[]
                        or (specs[0].get('data_type_enum'),specs[0].get('itemsize'),specs[0].get('bytes'))
                        not in ((2,2,2),(0,4,4))):
                    raise ValueError('Evaluation needs its exact original scalar observation')
                reads.add(index)
        if completion not in reads:raise ValueError('Evaluation site omitted its declared scalar')
    if covered!=tagged:raise ValueError('An evaluation tag has no literal Source site')
    return frozenset(reads)


def bind_runtime_events(program,metadata):
    """Retain the proved numerical cadence; bind actual finite input clocks.

    This does not invent another operation body or admit a new transition.
    The already witnessed Source cadence selects the same device programs.
    """
    if 'evaluation_schedule'not in program:return program
    output=deepcopy(program);schedule=output['evaluation_schedule'];steps=metadata['steps']
    if schedule['contract']!=CONTRACT or type(steps)is not int or steps<1:
        raise ValueError('Unknown finite evaluation execution schedule')
    first,last=metadata['initial_state'],metadata['speculative_terminal_state']
    initial=first['completed_optimizer_updates'];micro=first['completed_microbatches']
    if initial!=program.get('initial_optimizer_step',0)or last['completed_optimizer_updates']!=initial+steps:
        raise ValueError('Evaluation and training input tapes start from different optimizer generations')
    counts=([len(row['geometries'])for row in metadata['frames']]
            if metadata.get('framing')=='VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1'else[1]*steps)
    if len(counts)!=steps or any(type(n)is not int or n<1 for n in counts):
        raise ValueError('Evaluation needs the actual ordered optimizer input windows')
    clocks=[micro]
    for count in counts:clocks.append(clocks[-1]+count)
    if clocks[-1]!=last['completed_microbatches']:
        raise ValueError('Evaluation clock does not cover every actual training microbatch')
    boundaries=input_evaluation_boundaries(schedule['policy'],metadata,initial=initial,steps=steps)
    original=schedule['events'];frames=original[0]['frames'];state=original[0]['source_dropout_state']
    events=[]
    for event_id,(u,reason)in enumerate(boundaries):
        current=deepcopy(state)
        if current is not None:current['microstep']=clocks[u]
        events.append(dict(event_id=event_id,after_local_updates=u,absolute_optimizer_step=initial+u,
            absolute_micro_step=clocks[u],reason=reason,source_dropout_state=current,frames=deepcopy(frames)))
    # The compiled source cycle fixes which body contains each evaluation.
    # Verify the runtime policy against that exact witnessed schedule before
    # binding any new input bytes; no unproved transition is manufactured.
    variants=program['variant_schedule'];startup=variants['startup'];cycle=variants['cycle']
    terminal_enabled=bool(boundaries and boundaries[-1][0]==steps)
    observed=[]
    if any(site['block']=='initial_evaluation'for site in schedule['sites']):observed.append(0)
    for u in range(1,steps):
        update=u+1
        block=(startup[update-2]['block']if update<=len(startup)+1 else
               cycle[(update-len(startup)-2)%len(cycle)]['block'])
        if any(site['block']==block for site in schedule['sites']):observed.append(u)
    if terminal_enabled and any(site['block'].startswith('terminal_evaluation_')for site in schedule['sites']):observed.append(steps)
    if [u for u,_ in boundaries]!=observed:
        raise ValueError('Runtime evaluation cadence needs another witnessed Source transition')
    schedule.update(events=events,runtime_optimizer_steps=steps,
        training_input_tape_sha256=hashlib.sha256(json.dumps(metadata,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        source_events=deepcopy(original),runtime_event_clocks_from_actual_inputs=True,
        terminal_evaluation_enabled=terminal_enabled)
    return output
