"""Read only already-completed Native events; never poll or synchronize a device."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct


SCHEMA='tt-native-committed-progress-v1'


def progress_configuration(*,output,initial,steps,total,logging_steps):
    if (any(type(value)is not int for value in(initial,steps,total,logging_steps))
            or initial<0 or min(steps,total,logging_steps)<1 or initial+steps>total):
        raise ValueError('Native progress needs its actual initial clock and full training horizon')
    return dict(contract=SCHEMA,path=str(Path(output).absolute()/'NATIVE_PROGRESS.jsonl'),
        initial_optimizer_step=initial,invocation_steps=steps,total_optimizer_steps=total,
        logging_steps=logging_steps,publication='EXISTING_COMPLETED_INPUT_WINDOW_OR_TERMINAL_CQ_ONLY',
        adds_device_synchronization=False,adds_numerical_HOST_dispatch=False)


class NativeProgressReader:
    """Bounded incremental line tail, suitable for supervise/service monitors."""
    def __init__(self,path,*,initial,total,steps,logging_steps,maximum_microbatches=1,emit=print):
        self.path=Path(path);self.initial=initial;self.total=total;self.steps=steps
        self.logging_steps=logging_steps;self.emit=emit
        self.maximum_microbatches=maximum_microbatches
        self.maximum_record_bytes=max(65536,4096+256*maximum_microbatches)
        self.offset=0;self.pending=b'';self.last_local=0;self.displayed_count=0;self._inode=None

    @classmethod
    def for_job(cls,job,*,emit=print):
        request_path=Path(job)/'request.json'
        if not request_path.is_file():return None
        request=json.loads(request_path.read_text())
        if (not {'binding','output','args'}<=request.keys()
                or 'discarded_preparation_updates'in request.get('context',{})):
            return None
        binding=json.loads(Path(request['binding']['path']).read_text())
        initial=binding.get('initial_optimizer_step',0);args=request['args'];total=args['max_steps'] or binding.get('planned_optimizer_steps')
        if type(total)is not int or total<=initial:
            raise ValueError('Native progress monitor requires the full serialized training horizon')
        steps=total-initial
        if request.get('stop_after')is not None:steps=min(steps,request['stop_after'])
        return cls(Path(request['output'])/'NATIVE_PROGRESS.jsonl',initial=initial,total=total,
            steps=steps,logging_steps=args['logging_steps'],
            maximum_microbatches=args['gradient_accumulation_steps'],emit=emit)

    def _display(self,row):
        step=row.get('local_step');absolute=row.get('optimizer_step')
        if (row.get('schema')!=SCHEMA or type(step)is not int or not self.last_local<step<=self.steps
                or absolute!=self.initial+step or row.get('total_optimizer_steps')!=self.total
                or (absolute%self.logging_steps and step!=self.steps)
                or row.get('completion_proof')!='EXISTING_CQ_FINISH_AND_EXACT_DEVICE_EPOCH_COUNTER'
                or row.get('observation_boundary')not in('COMPLETED_INPUT_WINDOW','TERMINAL_CQ_COMPLETION')
                or row.get('additional_device_reads_or_synchronizations')!=0
                or row.get('checkpoint_published')is not False
                or row.get('invocation_checkpoint_acceptance')is not False):
            raise ValueError('Native progress record lacks its exact completed update proof')
        first=row.get('completed_window_first_local_step');stop=row.get('completed_window_last_local_step')
        if any(type(x)is not int for x in(first,stop))or not 1<=first<=step<=stop<=self.steps:
            raise ValueError('Native progress extends beyond its actual completed window')
        losses=row.get('loss_observations')
        if not isinstance(losses,list)or not 1<=len(losses)<=self.maximum_microbatches:
            raise ValueError('Native progress has no actual source-bounded loss words')
        values=[]
        for micro,item in enumerate(losses):
            word=item.get('word');width=item.get('itemsize');dtype=item.get('data_type_enum')
            if (item.get('micro')!=micro or type(word)is not int or not 0<=word<2**32
                    or (width,dtype)not in((2,2),(4,0))):
                raise ValueError('Native progress scalar order/precision differs')
            raw=word.to_bytes(4,'little')[:width]
            value=struct.unpack('<f',b'\0\0'+raw if width==2 else raw)[0]
            if not math.isfinite(value):raise ValueError('Native completed progress loss is nonfinite')
            values.append(value)
        milliseconds=row.get('device_step_marker_ms')
        if type(milliseconds)not in(int,float)or not math.isfinite(milliseconds)or milliseconds<=0:
            raise ValueError('Native progress lacks actual completed device step timing')
        averaged=row.get('source_microbatch_mean')
        if type(averaged)is not bool or (not averaged and len(values)!=1):
            raise ValueError('Native progress lost its source loss reduction contract')
        loss=sum(values)/len(values)if averaged else values[0]
        from .._terminal import current
        if self.emit is print and (display := current()) is not None:
            display.update(absolute, self.total, loss, milliseconds / 1000)
        else:
            self.emit(f'tt-finetune step {absolute}/{self.total} | loss {loss:.6f} | '
                      f'{milliseconds:.1f}ms | Native',flush=True)
        self.last_local=step;self.displayed_count+=1

    def drain(self):
        if not self.path.exists():return 0
        stat=self.path.stat();inode=(stat.st_dev,stat.st_ino)
        if (self._inode is not None and inode!=self._inode)or stat.st_size<self.offset:
            raise ValueError('Native committed-progress log was replaced or truncated')
        self._inode=inode;before=self.displayed_count
        with self.path.open('rb')as stream:
            stream.seek(self.offset)
            # Progress output is bounded by logging_steps. Never monopolize a
            # resource/safety monitor while consuming a long completed log.
            raw=stream.read(262144);self.offset+=len(raw)
        lines=(self.pending+raw).split(b'\n');self.pending=lines.pop()
        if len(self.pending)>self.maximum_record_bytes:raise ValueError('Native progress line exceeds its bounded schema')
        for line in lines:
            if len(line)>self.maximum_record_bytes:raise ValueError('Native progress record is unexpectedly large')
            self._display(json.loads(line))
        return self.displayed_count-before

    def finish(self,*,require_terminal=True):
        while self.path.exists()and self.offset<self.path.stat().st_size:self.drain()
        if self.pending:raise ValueError('Native completed-progress log ends in a partial record')
        if require_terminal and self.path.exists()and self.last_local!=self.steps:
            raise ValueError('Native progress has no actual terminal completed update record')
        return self.displayed_count


def finish_progress_monitor(reader,job,*,completed=False):
    """Saved display scope; never turn a progress event into a checkpoint claim."""
    from ..text_data.core import write_json
    count=0 if reader is None else reader.finish(require_terminal=completed)
    value=dict(schema='tt-native-progress-display-v1',displayed_events=count,
        final_displayed_local_step=0 if reader is None else reader.last_local,
        completion_scope='ONLY_EVENTS_FROM_EXISTING_CQ_COMPLETION_BOUNDARIES',
        live_per_step_during_single_autonomous_launch=False,
        model_or_optimizer_checkpoint_acceptance=False)
    write_json(Path(job)/'progress-display.json',value,overwrite=False)
    return value
