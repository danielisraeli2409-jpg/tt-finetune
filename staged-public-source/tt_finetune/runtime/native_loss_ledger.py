"""Typed signed-word loss observations after terminal Native completion."""
from __future__ import annotations

import math
import struct


def observations(row, *, step):
    if type(row.get('step')) is not int or row['step'] != step or row.get('finite') is not True:
        raise ValueError('Native loss generation or finite marker differs')
    if 'microbatch_observations' not in row:
        size=row.get('bytes')
        if type(size) is not int or size not in (2,4):
            raise ValueError('Native loss precision differs')
        return (dict(micro=0,bytes=size,itemsize=size,data_type_enum=2 if size==2 else 0),)
    rows=row['microbatch_observations']
    if not isinstance(rows,list) or not rows:
        raise ValueError('Native update must preserve every microbatch loss observation')
    for index,item in enumerate(rows):
        if (not isinstance(item,dict) or type(item.get('micro')) is not int
                or item['micro'] != index or item.get('finite') is not True
                or any(type(item.get(key))is not int for key in ('bytes','itemsize','data_type_enum'))
                or (item['data_type_enum'],item['itemsize'],item['bytes']) not in ((2,2,2),(0,4,4))):
            raise ValueError('Native microbatch loss order or exact scalar precision differs')
    total=sum(item['bytes']for item in rows)
    if 'bytes'in row and (type(row['bytes'])is not int or row['bytes']!=total):
        raise ValueError('Native update loss byte extent differs from its observations')
    return tuple(rows)


def decode_completed_losses(stream, boundaries, *, count):
    """Leave stream positioned at the following physical ownership samples."""
    if not isinstance(boundaries,list) or len(boundaries)!=count:
        raise ValueError('Native loss ledger has an incomplete update count')
    result=[]
    for step,row in enumerate(boundaries,1):
        values=[]
        for item in observations(row,step=step):
            data=stream.read(item['bytes'])
            if len(data)!=item['bytes']:
                raise ValueError('Native loss ledger is truncated')
            value=struct.unpack('<f',b'\0\0'+data if item['bytes']==2 else data)[0]
            if not math.isfinite(value):
                raise ValueError('Native reported microbatch loss is nonfinite')
            values.append(value)
        # The new window contract uses Source's Python sum/division. Keep the
        # legacy single-scalar representation/rounding behavior untouched.
        result.append(sum(values)/len(values) if 'microbatch_observations'in row else values[0])
    return result


def checkpoint_microstep(data_state, *, optimizer_step):
    if 'completed_optimizer_updates' not in data_state:
        return optimizer_step
    updates=data_state.get('completed_optimizer_updates')
    micro=data_state.get('completed_microbatches')
    if (type(updates)is not int or updates!=optimizer_step or type(micro)is not int or micro<updates):
        raise ValueError('Completed Native update/microbatch clocks disagree with actual execution')
    return micro
