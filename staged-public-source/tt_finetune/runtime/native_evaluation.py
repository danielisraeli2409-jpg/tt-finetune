"""Explicit read-only evaluation boundaries in the captured numerical program.

Evaluation observations never become training inputs, optimizer updates or
training-loss records. This module describes the unchanged inference owner.
"""
from __future__ import annotations


SCHEMA = 'native-terminal-evaluation-capture-v1'
EVENT_SCHEMA = 'native-source-evaluation-events-v2'


def captured_evaluation_events(events,markers,*,captures,reported_events,frame_indices,
                               steps,initial_step,policy,windows):
    """Validate real Source policy callbacks and their complete transition spans.

    This only observes the reference executor. It does not grant Native replay
    acceptance or treat an evaluation as an optimizer/training-clock update.
    """
    if not captures or len(captures)!=len(reported_events)or len(windows)!=steps:
        raise ValueError('Source evaluation callbacks and reported events differ')
    labels={}
    for marker in markers:
        if marker['label']in labels:raise ValueError('Duplicate Source evaluation/update marker')
        labels[marker['label']]=marker['next_call']
    strategy=policy['strategy']
    if strategy not in ('steps','epoch'):raise ValueError('Source evaluation event strategy is not represented')
    epoch_ends=None
    if strategy=='epoch':
        from .native_epoch_boundaries import require,document
        epoch_ends=require(document([window.epoch_end for window in windows]),steps=steps)
    from .native_evaluation_schedule import evaluation_boundaries
    expected=evaluation_boundaries(policy,initial=initial_step,steps=steps,epoch_ends=epoch_ends)
    actual=[(item['after_local_updates'],report['reason'])for item,report in zip(captures,reported_events,strict=True)]
    if actual!=expected:raise ValueError('Source omitted, duplicated or reordered a requested evaluation boundary')
    rows=[];known=set();last_end=-1
    for event_id,(capture,report)in enumerate(zip(captures,reported_events,strict=True)):
        u=capture['after_local_updates'];prefix=f'source_eval_event{event_id}'
        selected=[{**marker,'label':'terminal_eval'+marker['label'][len(prefix):]}
            for marker in markers if marker['label'].startswith(prefix+'_')]
        known.update(marker['label']for marker in markers if marker['label'].startswith(prefix+'_'))
        lower=labels['public_worker_call_begin']if u==0 else labels[f'step{u}_loss_readback_end']
        upper=labels[f'step{u+1}_input_prepare_begin']if u<steps else labels['public_worker_return_after_final_save']
        span=captured_terminal_evaluation(events,selected,frame_indices=frame_indices,training_end=lower)
        if not last_end<=span['begin_call']<=span['end_call']<=upper:
            raise ValueError('Source evaluation crosses an actual training transition')
        before,after=capture['state']['before'],capture['state']['after']
        micros=sum(window.divisor for window in windows[:u])
        if (before!=after or before['optimizer_step']!=initial_step+u
                or before['counts']!=dict(prepare=micros,optimizer=u,loss=micros)
                or report['step']!=initial_step+u or report['loss']!=capture['result']['loss']):
            raise ValueError('Source evaluation changed or misreported its matched training state')
        rows.append(dict(event_id=event_id,after_local_updates=u,
            absolute_optimizer_step=report['step'],absolute_micro_step=before['micro_step'],
            reason=report['reason'],epoch=report['epoch'],state=capture['state'],result=capture['result'],
            **{key:value for key,value in span.items()if key!='schema'}))
        last_end=span['end_call']
    observed={marker['label']for marker in markers if marker['label'].startswith('source_eval_')}
    if observed!=known:raise ValueError('Unexplained Source evaluation event markers')
    return dict(schema=EVENT_SCHEMA,policy=policy,frame_indices=list(frame_indices),events=rows,
                optimizer_updates=0,observations_only=True)


def write_prepared_evaluation_tape(plan,program,semantics,*,directory,max_batches):
    """Bind the caller's actual held-out data; never substitute capture data."""
    from pathlib import Path
    import json
    from .native_source_capture import write_evaluation_batches
    from .native_capture_tape import write_evaluation_capture_tape
    from .native_prepared_data import NativeDataContract
    from .native_input_tape import digest
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    requirements=[]
    frames=(program['evaluation_schedule']['sites']if 'evaluation_schedule'in program
            else program['terminal_evaluation']['frames'])
    roles={port['role']for frame in frames for port in frame['ports']}
    if 'position_ids'in roles:requirements.append('dynamic_position_ids_v1')
    if 'attention_context'in roles:requirements.append('compact_attention_context_v1')
    heldout_semantics = program.get('terminal_evaluation', {}).get('input_semantics')
    frame_contracts = None
    if heldout_semantics is not None:
        semantics = heldout_semantics
        frame_contracts = {row['frame']: NativeDataContract.from_program(row, **semantics) for row in frames}
        if list(frame_contracts) != list(range(len(frames))):
            raise ValueError('Compiled public held-out frames differ from the prepared batch order')
    source,_=write_evaluation_batches(plan,directory,requirements=requirements,max_batches=max_batches,
                                      frame_contracts=frame_contracts)
    result=write_evaluation_capture_tape(source,program,semantics,directory=directory/'typed')
    result.update(discarded_compiler_probe=False,prepared_data_plan=plan.fingerprint,
                  scope='ACTUAL_PUBLIC_HELDOUT_INPUTS;NO_SOURCE_CAPTURE_SUBSTITUTION')
    path=directory/'inputs.json';path.write_text(json.dumps(result,indent=2)+'\n')
    return dict(path=str(path),sha256=digest(path))


def verify_evaluation_tape(identity,program):
    from pathlib import Path
    import json
    from .native_input_tape import digest
    if digest(identity['path'])!=identity['sha256']:
        raise ValueError('Held-out input descriptor changed')
    document=json.loads(Path(identity['path']).read_text())
    if 'evaluation_schedule'in program:
        return _verify_event_tape(document,program)
    if (document.get('schema')!='native-terminal-evaluation-input-tape-v1'
            or document.get('training_cursor_or_optimizer_updates')!=0
            or len(document.get('frames',()))!=len(program['terminal_evaluation']['frames'])):
        raise ValueError('Held-out input tape differs from the compiled read-only schedule')
    for supplied,compiled in zip(document['frames'],program['terminal_evaluation']['frames'],strict=True):
        item=supplied['input_tape']
        if (supplied['frame']!=compiled['frame'] or item['bytes']!=sum(port['bytes']for port in compiled['ports'])
                or type(supplied['supervised_tokens'])is not int or supplied['supervised_tokens']<=0
                or Path(item['path']).stat().st_size!=item['bytes']or digest(item['path'])!=item['sha256']):
            raise ValueError('Held-out bytes, order or target counts changed')
    return document


def _verify_event_tape(document,program):
    from pathlib import Path
    from .native_input_tape import digest
    expected=program['evaluation_schedule']['events']
    if (document.get('schema')!='native-evaluation-event-input-tape-v2'
            or document.get('training_cursor_or_optimizer_updates')!=0
            or document.get('finite_prestaged_inputs')is not True
            or document.get('training_input_tape_sha256')!=program['evaluation_schedule'].get('training_input_tape_sha256')
            or len(document.get('events',()))!=len(expected)):
        raise ValueError('Held-out event tape differs from the compiled read-only schedule')
    for actual,event in zip(document['events'],expected,strict=True):
        if (any(actual[key]!=event[key]for key in ('event_id','after_local_updates','absolute_micro_step'))
                or len(actual['frames'])!=len(event['frames'])):
            raise ValueError('Held-out inputs belong to another evaluation or training clock')
        for supplied,compiled in zip(actual['frames'],event['frames'],strict=True):
            item=supplied['input_tape']
            if (supplied['frame']!=compiled['frame']
                    or item['bytes']!=sum(port['bytes']for port in compiled['ports'])
                    or type(supplied['supervised_tokens'])is not int or supplied['supervised_tokens']<=0
                    or Path(item['path']).stat().st_size!=item['bytes']
                    or digest(item['path'])!=item['sha256']):
                raise ValueError('Held-out event bytes, frame order or target counts changed')
    return document


def completed_evaluation(directory,report):
    """Report genuine post-completion signed scalars, using original weighting."""
    from pathlib import Path
    import math,struct
    receipt=report.get('terminal_evaluation')
    if receipt is None:return None
    if (report.get('device_closed')is not True or receipt.get('contract')!='NATIVE_TERMINAL_FORWARD_ONLY_EVALUATION_V1'
            or receipt.get('after_completed_optimizer_updates')!=report.get('model_training_steps')
            or receipt.get('additional_optimizer_updates')!=0
            or receipt.get('private_counter_and_padding_unchanged')is not True
            or receipt.get('all_observed_after_real_terminal_CQ_completion')is not True):
        raise ValueError('Evaluation needs completed independent scalar and training clocks')
    raw=(Path(directory)/'NATIVE_STEP_WORDS.bin.EVALUATION_WORDS.bin').read_bytes()
    offset=0;weighted=0.;tokens=0;values=[]
    for row in receipt['batches']:
        code,width,size=row['data_type_enum'],row['itemsize'],row['bytes']
        count=row['supervised_tokens']
        if (row['offset']!=offset or (code,width,size)not in ((0,4,4),(2,2,2))
                or type(count)is not int or count<=0 or offset+size>len(raw)):
            raise ValueError('Evaluation signed scalar ABI or target count differs')
        word=raw[offset:offset+size]
        value=struct.unpack('<f',word if width==4 else b'\0\0'+word)[0]
        if not math.isfinite(value):raise ValueError('Nonfinite completed evaluation loss')
        weighted+=value*count;tokens+=count;values.append(value);offset+=size
    if not tokens or offset!=len(raw):raise ValueError('Incomplete evaluation scalar ledger')
    return dict(loss=weighted/tokens,eval_loss=weighted/tokens,supervised_tokens=tokens,
                batches=len(values),batch_losses=values,additional_optimizer_updates=0,
                source='ACTUAL_NATIVE_HELDOUT_FORWARD;AFTER_REAL_CQ_COMPLETION')


def completed_evaluation_events(directory,report,schedule):
    """Read the independent event ledger only after genuine queue completion."""
    from pathlib import Path
    import math,struct
    receipt=report.get('evaluation_events')
    if (report.get('device_closed')is not True or not isinstance(receipt,dict)
            or receipt.get('contract')!='NATIVE_ORDERED_READ_ONLY_EVALUATION_EVENTS_V2'
            or receipt.get('additional_optimizer_updates')!=0
            or receipt.get('additional_training_RNG_updates')!=0
            or receipt.get('private_counter_and_padding_exact')is not True
            or receipt.get('all_observed_after_real_terminal_CQ_completion')is not True
            or receipt.get('same_ready_publication_as_training')is not True
            or len(receipt.get('events',()))!=len(schedule['events'])):
        raise ValueError('Evaluation events lack completed independent device clocks and observations')
    raw=(Path(directory)/'NATIVE_STEP_WORDS.bin.EVALUATION_WORDS.bin').read_bytes()
    offset=0;results=[]
    for actual,expected in zip(receipt['events'],schedule['events'],strict=True):
        if (any(actual[key]!=expected[key]for key in ('event_id','after_local_updates',
                'absolute_optimizer_step','absolute_micro_step','reason'))
                or ('entry_body'in expected and actual.get('entry_body')!=expected['entry_body'])
                or len(actual['batches'])!=len(expected['frames'])):
            raise ValueError('Completed evaluation belongs to another training state or event')
        weighted=0.;tokens=0;values=[]
        for row,frame in zip(actual['batches'],expected['frames'],strict=True):
            code,width,size=row['data_type_enum'],row['itemsize'],row['bytes'];count=row['supervised_tokens']
            if (row['frame']!=frame['frame']or row['offset']!=offset
                    or ('entry_body'in expected and row.get('block')!=frame['block'])
                    or (code,width,size)not in ((0,4,4),(2,2,2))
                    or type(count)is not int or count<=0 or count!=frame.get('supervised_tokens',count)
                    or offset+size>len(raw)):
                raise ValueError('Completed evaluation event has an invalid signed scalar ABI')
            word=raw[offset:offset+size];value=struct.unpack('<f',word if width==4 else b'\0\0'+word)[0]
            if not math.isfinite(value):raise ValueError('Nonfinite completed evaluation event loss')
            weighted+=value*count;tokens+=count;values.append(value);offset+=size
        results.append(dict(loss=weighted/tokens,eval_loss=weighted/tokens,supervised_tokens=tokens,
            batches=len(values),batch_losses=values,step=actual['absolute_optimizer_step'],reason=actual['reason'],
            completed_microbatches=actual['absolute_micro_step'],event_id=actual['event_id'],
            additional_optimizer_updates=0,additional_training_RNG_updates=0,
            source='ACTUAL_NATIVE_HELDOUT_FORWARD;AFTER_REAL_CQ_COMPLETION'))
    if offset!=len(raw):raise ValueError('Evaluation event scalar ledger has unclaimed bytes')
    return results


def captured_terminal_evaluation(events, markers, *, frame_indices, training_end):
    selected = {}
    for marker in markers:
        if marker['label'].startswith('terminal_eval_'):
            if marker['label'] in selected:
                raise ValueError('Duplicate terminal evaluation marker')
            if marker['inflight'] != 0:
                raise ValueError('Terminal evaluation boundary has in-flight operations')
            selected[marker['label']] = marker['next_call']
    expected = {'terminal_eval_begin', 'terminal_eval_end'}
    for index in frame_indices:
        expected.update(f'terminal_eval_batch{index}_{part}_{edge}'
                        for part in ('input_prepare', 'forward', 'loss_readback')
                        for edge in ('begin', 'return'))
    if not frame_indices or set(selected) != expected:
        raise ValueError('Terminal evaluation markers differ from declared held-out frames')
    begin, end = selected['terminal_eval_begin'], selected['terminal_eval_end']
    if not training_end <= begin <= end:
        raise ValueError('Terminal evaluation precedes committed training')
    records, previous = [], begin
    for index in frame_indices:
        prefix = f'terminal_eval_batch{index}_'
        forward = [selected[prefix+'forward_'+edge] for edge in ('begin', 'return')]
        prepared = [selected[prefix+'input_prepare_'+edge] for edge in ('begin', 'return')]
        readback = [selected[prefix+'loss_readback_'+edge] for edge in ('begin', 'return')]
        if not previous <= forward[0] <= prepared[0] <= prepared[1] <= forward[1] <= readback[0] <= readback[1] <= end:
            raise ValueError('Terminal evaluation operation order changed')
        observations = [event for event in events
                        if readback[0] <= event['call_id'] < readback[1]
                        and event['kind'] == 'to_host']
        if (len(observations) != 1 or len(observations[0]['host_payloads']) != 1
                or observations[0]['host_payloads'][0]['shape'] != []):
            raise ValueError('Terminal evaluation must read its scalar exactly once')
        records.append(dict(frame=index, input_prepare=prepared, forward=forward,
                            readback=readback, scalar_readback_call=observations[0]['call_id'],
                            scalar_observation=observations[0]['host_payloads'][0]))
        previous = readback[1]
    scalar_calls = [event['call_id'] for event in events if begin <= event['call_id'] < end
                    and event['kind'] == 'to_host']
    if scalar_calls != [row['scalar_readback_call'] for row in records]:
        raise ValueError('Unexplained readback inside terminal evaluation')
    return dict(schema=SCHEMA, begin_call=begin, end_call=end, batches=records,
                observations_only=True, optimizer_updates=0)
