"""Deterministic axis-first qualification cases; not a hardware scheduler.

One coordinator uses existing guarded reference/native controllers. This module
does not launch jobs, elect references, confer support or add FULL workflows.
"""
from dataclasses import dataclass
import hashlib
import json
import re
from .physical_geometry import PhysicalWorkloadGeometry,RankGeometry


@dataclass(frozen=True)
class GeometryCheckpoint:
    checkpoint: str
    revision: str
    execution_signature: str

    def __post_init__(self):
        if (not self.checkpoint or not self.execution_signature
                or not re.fullmatch('[0-9a-f]{40}',self.revision)):
            raise ValueError('axis matrix requires exact checkpoint, pinned revision and execution signature')


def axis_cases(checkpoints,*,axis,values,source_sha256,rank=8,batch_size=1,physical_sequence=128):
    """Vary ONE axis across all representatives before the next value/axis."""
    if axis not in ('rank','sequence','batch') or not re.fullmatch('[0-9a-f]{64}',source_sha256):
        raise ValueError('axis matrix requires a represented axis and exact source identity')
    checkpoints=tuple(checkpoints);values=tuple(values)
    if not checkpoints or not values or any(not isinstance(c,GeometryCheckpoint) for c in checkpoints):
        raise ValueError('axis matrix needs actual checkpoint identities and values')
    if len({(c.checkpoint,c.revision) for c in checkpoints}) != len(checkpoints) or len(set(values)) != len(values):
        raise ValueError('duplicate checkpoint or axis value would repeat a qualification')
    rows=[]
    for value in values:
        for checkpoint in checkpoints:
            actual=dict(rank=rank,batch=batch_size,sequence=physical_sequence);actual[axis]=value
            geometry=PhysicalWorkloadGeometry(RankGeometry(actual['rank']),actual['batch'],actual['sequence'])
            payload=dict(checkpoint=checkpoint.checkpoint,revision=checkpoint.revision,
                execution_signature=checkpoint.execution_signature,source_sha256=source_sha256,
                geometry=geometry.to_dict(),ordinary_LoRA=True,alpha=geometry.rank.logical_rank,
                steps=5,tier='STRICT5',automatic_FULL=False,axis=axis)
            digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            slug=re.sub('[^A-Za-z0-9._-]+','-',checkpoint.checkpoint).strip('-')
            payload.update(row_id=digest,output_directory=f'{slug}/r{actual["rank"]}-s{actual["sequence"]}-b{actual["batch"]}-{digest[:16]}',
                status='PENDING',resource_fit='UNKNOWN_NOT_EXECUTED',numerical_acceptance=False)
            rows.append(payload)
    return rows
