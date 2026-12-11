"""Ordered optimizer-update windows at the Native input boundary.

These are CPU preparation records, not device completion or a numerical
qualification. An update never borrows a microbatch from the next epoch.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice


SCHEMA = "tt-native-optimizer-update-windows-v1"


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def epoch_windows(batches, accumulation):
    """Consume at most G batches at a time, including a true short final window.

    The caller owns/ closes the epoch iterator. No lookahead into another epoch
    or retention of more than one window is needed.
    """
    _positive(accumulation, "accumulation")
    iterator = iter(batches)
    while window := tuple(islice(iterator, accumulation)):
        yield window


@dataclass(frozen=True)
class UpdateWindow:
    update: int
    epoch: int
    frame_indices: tuple[int, ...]
    epoch_end: bool | None = None

    @property
    def divisor(self):
        return len(self.frame_indices)

    def as_dict(self):
        return dict(update=self.update, epoch=self.epoch,
                    actual_microbatches=self.divisor, divisor=self.divisor,
                    frame_indices=list(self.frame_indices))


def validate_windows(document, *, frame_count, steps=None, accumulation=None):
    """Require an exact, unambiguous partition of every literal Source frame."""
    _positive(frame_count, "frame_count")
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError("Native update windows require their explicit schema")
    limit = _positive(document.get("gradient_accumulation_steps"), "accumulation")
    if accumulation is not None and limit != accumulation:
        raise ValueError("Native update window accumulation differs from training")
    rows = document.get("windows")
    if not isinstance(rows, list) or not rows or (steps is not None and len(rows) != steps):
        raise ValueError("Native update window count differs from requested updates")
    flags=None
    if 'epoch_boundaries'in document:
        from .native_epoch_boundaries import require
        flags=require(document['epoch_boundaries'],steps=len(rows))
    result, offset, previous_epoch, previous_count = [], 0, -1, limit
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) != {
                "update", "epoch", "actual_microbatches", "divisor", "frame_indices"}:
            raise ValueError("Native update window has missing or unknown fields")
        count = _positive(row["actual_microbatches"], "actual_microbatches")
        epoch = row["epoch"]
        if (type(row["update"]) is not int or row["update"] != index
                or type(epoch) is not int or epoch < 0 or epoch < previous_epoch
                or count > limit or type(row["divisor"]) is not int or row["divisor"] != count
                or (epoch == previous_epoch and previous_count != limit)):
            raise ValueError("Native update window changes clocks or its actual divisor")
        indices = row["frame_indices"]
        if (not isinstance(indices, list) or any(type(n) is not int for n in indices)
                or indices != list(range(offset, offset + count))):
            raise ValueError("Native update windows must partition ordered frames exactly once")
        result.append(UpdateWindow(index, epoch, tuple(indices),None if flags is None else flags[index-1]))
        offset += count
        previous_epoch, previous_count = epoch, count
    if offset != frame_count:
        raise ValueError("Native update windows have missing or trailing frames")
    return tuple(result)


def window_document(windows, *, accumulation, frame_count):
    document = dict(schema=SCHEMA, gradient_accumulation_steps=accumulation,
                    windows=[window.as_dict() for window in windows])
    flags=[window.epoch_end for window in windows]
    if any(value is not None for value in flags):
        from .native_epoch_boundaries import document as epoch_document
        document['epoch_boundaries']=epoch_document(flags)
    validate_windows(document, frame_count=frame_count, accumulation=accumulation)
    return document


def repeat_probe_windows(frames, windows, *, steps, accumulation):
    """Repeat discarded preparation updates, retaining epoch/short-window edges.

    Only already selected literal CPU frames are cloned. User data cursors and
    optimizer state are not advanced by this discarded compiler probe.
    """
    _positive(steps, "steps")
    validate_windows(window_document(windows, accumulation=accumulation,
                                    frame_count=len(frames)), frame_count=len(frames))
    if len(windows) > steps:
        raise ValueError("Probe already contains more than its requested updates")
    result_frames, result_windows = list(frames), list(windows)
    epoch_span = windows[-1].epoch - windows[0].epoch + 1
    cycle, index = 1, 0
    while len(result_windows) < steps:
        original = windows[index]
        begin = len(result_frames)
        result_frames.extend({name: value.clone() for name, value in frames[i].items()}
                             for i in original.frame_indices)
        result_windows.append(UpdateWindow(len(result_windows) + 1,
            original.epoch + cycle * epoch_span,
            tuple(range(begin, len(result_frames))),original.epoch_end))
        index += 1
        if index == len(windows):
            index = 0
            cycle += 1
    window_document(result_windows, accumulation=accumulation, frame_count=len(result_frames))
    return result_frames, result_windows


def captured_update_steps(events, markers, *, steps, windows=None, evaluation=None):
    """Find actual post-AdamW scalar reads, completing at the LAST micro loss.

    A loss is never synthesized on device to replace Source's ordered Python
    sum/division. All constituent signed scalar words remain explicit.
    """
    selected = {}
    for marker in markers:
        label = marker['label']
        if label.startswith('step') or label == 'public_worker_return_after_final_save':
            if label in selected:
                raise ValueError('Duplicate Source update marker: '+label)
            selected[label] = marker
    result = []
    evaluation_calls = set();evaluation_preludes={}
    if evaluation is not None:
        from .native_evaluation import captured_terminal_evaluation,captured_evaluation_events,EVENT_SCHEMA
        if evaluation.get('schema')==EVENT_SCHEMA:
            if windows is None:raise ValueError('Evaluation events require actual optimizer windows')
            receipt=captured_evaluation_events(events,markers,captures=evaluation['events'],
                reported_events=[dict(step=row['absolute_optimizer_step'],reason=row['reason'],epoch=row['epoch'],
                    loss=row['result']['loss'])for row in evaluation['events']],
                frame_indices=evaluation['frame_indices'],steps=steps,
                initial_step=evaluation['events'][0]['absolute_optimizer_step']-evaluation['events'][0]['after_local_updates'],
                policy=evaluation['policy'],windows=windows)
            evaluation_calls={batch['scalar_readback_call']for event in receipt['events']for batch in event['batches']}
            for event in receipt['events']:
                u=event['after_local_updates']
                if 0<u<steps:
                    if u+1 in evaluation_preludes:raise ValueError('Two evaluations precede the same training update')
                    evaluation_preludes[u+1]=event
        else:
            receipt = captured_terminal_evaluation(events, markers,
                frame_indices=evaluation['frame_indices'],
                training_end=selected[f'step{steps}_loss_readback_end']['next_call'])
            evaluation_calls = {row['scalar_readback_call'] for row in receipt['batches']}
    elif any(marker['label'].startswith(('terminal_eval_','source_eval_')) for marker in markers):
        raise ValueError('Undeclared terminal evaluation cannot change training loss accounting')
    for step in range(1, steps+1):
        start = selected[f'step{step}_input_prepare_begin']
        end = selected[f'step{step}_optimizer_return_committed']
        if start['inflight'] != 0 or end['inflight'] != 0:
            raise ValueError('Source update boundary has in-flight operations')
        until = selected.get(f'step{step+1}_input_prepare_begin',
            selected['public_worker_return_after_final_save'])['next_call']
        losses = [e for e in events if end['next_call'] <= e['call_id'] < until
                  and e['kind'] == 'to_host' and len(e['host_payloads']) == 1
                  and e['host_payloads'][0]['shape'] == []
                  and e['call_id'] not in evaluation_calls]
        count = windows[step-1].divisor if windows is not None else 1
        if len(losses) != count:
            raise ValueError('Source must read every actual microbatch loss exactly once')
        if count > 1:
            for micro, event in enumerate(losses):
                begin = selected[f'step{step}_micro{micro}_loss_readback_begin']['next_call']
                finish = selected[f'step{step}_micro{micro}_loss_readback_end']['next_call']
                if not begin <= event['call_id'] < finish:
                    raise ValueError('Source microbatch loss read order differs')
        result.append(dict(step=step, begin_call=start['next_call'],
            loss_readback_call=losses[-1]['call_id'],
            loss_readback_calls=[e['call_id'] for e in losses], microbatch_count=count))
        if step in evaluation_preludes:
            result[-1].update(begin_call=evaluation_preludes[step]['begin_call'],
                training_input_begin_call=start['next_call'],
                evaluation_prelude_event=evaluation_preludes[step]['event_id'])
    return result
