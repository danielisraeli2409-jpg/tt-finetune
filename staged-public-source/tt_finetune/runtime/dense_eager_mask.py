"""Observed eager Boolean-mask consumer, not config/model-name admission.

A two-token causal prefix cannot distinguish global from a long local window.
Trace the actual where condition back to its COMPLETE shared Boolean table,
validate the whole table in bounded host chunks, and retain table identity,
context ceiling, fill value and arithmetic contract. Unsupported Boolean
transforms/offsets/axis swaps fail closed; root identity alone is insufficient.
This is a frozen-semantic host probe, never host evolving attention arithmetic.
"""
from dataclasses import dataclass
import hashlib
import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_attention_semantics import observe_attention_execution_contract


@dataclass(frozen=True)
class DenseEagerMaskContract:
    window: int | None
    table_tokens: int
    table_sha256: str
    mask_fill: float
    score_mask_operation: str = 'where'
    mask_dtype: torch.dtype | None = None
    clamp_min: float | None = None
    producer_sha256: str | None = None
    mask_after_phase: int | None = None

    def shares_frozen_semantics(self,other):
        if self.producer_sha256 is None:
            return self==other
        return (isinstance(other,DenseEagerMaskContract)
            and self.producer_sha256==other.producer_sha256 and len(self.producer_sha256)==64
            and self.score_mask_operation==other.score_mask_operation
            and self.score_mask_operation in ('additive','additive_maximum')
            and (self.window,self.mask_fill,self.mask_dtype,self.clamp_min,self.mask_after_phase)==
                (other.window,other.mask_fill,other.mask_dtype,other.clamp_min,other.mask_after_phase))

    def require_geometry(self,*,tokens,expected_window):
        if (isinstance(tokens,bool) or not isinstance(tokens,int) or not 0 < tokens <= self.table_tokens
                or self.window!=expected_window):
            raise ValueError('actual eager mask/window/context ceiling differs from requested geometry')

    def provenance(self):
        result=dict(kind='causal' if self.window is None else 'causal_local',window=self.window,
            table_tokens=self.table_tokens,table_sha256=self.table_sha256,mask_fill=self.mask_fill)
        if self.score_mask_operation != 'where':
            result.update(score_mask_operation=self.score_mask_operation,
                mask_dtype=str(self.mask_dtype),clamp_min=self.clamp_min)
        if self.producer_sha256 is not None:
            result.update(producer_kind='actual_generated_bucket',producer_sha256=self.producer_sha256,
                validated_physical_tokens=self.table_tokens)
        if self.mask_after_phase is not None:
            result['mask_after_phase']=self.mask_after_phase
        if self.score_mask_operation == 'where' and self.mask_dtype == torch.uint8:
            result['mask_table_storage_dtype'] = str(self.mask_dtype)
        return result


class MissingEagerWhereMask(ValueError):
    """No Boolean where consumer observed; not permission to invent a mask."""


class _MaskLineage(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.origins,self.retained,self.conditions={},[],[]

    def remember(self,value,origin):
        self.origins[id(value)]=origin
        self.retained.append(value)

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        name=str(function)
        masks=[v for v in args if isinstance(v,torch.Tensor) and v.dtype in (torch.bool,torch.uint8)]
        booleans=[v for v in masks if v.dtype==torch.bool]
        for value in masks:
            if id(value) not in self.origins:
                self.remember(value,(value,False))
        if name=='aten.where.self' and len(args)==3 and booleans:
            condition,left,right=args
            score,fill=left,right
            inverted=False
            if isinstance(right,torch.Tensor) and right.ndim>=2 and not (isinstance(left,torch.Tensor) and left.ndim>=2):
                score,fill=right,left
                inverted=True
            if isinstance(score,torch.Tensor) and score.ndim>=2:
                if isinstance(fill,torch.Tensor) and fill.ndim==0 and fill.device.type=='cpu':
                    fill=float(fill)
                if isinstance(fill,(int,float)) and fill in (float('-inf'),torch.finfo(score.dtype).min):
                    origin=self.origins[id(condition)]
                    if origin is not None:
                        source,negated=origin
                        self.conditions.append((source,negated!=inverted,float(fill)))
                    else:
                        self.conditions.append(None)
        result=function(*args,**(kwargs or {}))
        if isinstance(result,torch.Tensor) and result.dtype in (torch.bool,torch.uint8) and masks:
            origin=self.origins[id(masks[0])] if len(masks)==1 else None
            if origin is not None:
                source,negated=origin
                value=masks[0]
                safe=False
                if name in ('aten.clone.default','aten.alias.default','aten._to_copy.default','aten.detach.default'):
                    safe=True
                elif name in ('aten.view.default','aten._unsafe_view.default','aten.expand.default',
                              'aten.unsqueeze.default','aten.squeeze.dim','aten.squeeze.default'):
                    safe=(value.ndim>=2 and result.ndim>=2 and value.shape[-2:]==result.shape[-2:]
                          and math.prod(value.shape[:-2])==math.prod(result.shape[:-2])==1)
                elif name=='aten.slice.Tensor':
                    dimension=args[1]%value.ndim
                    start=args[2] if len(args)>2 else 0
                    step=args[4] if len(args)>4 else 1
                    safe=start in (0,None) and step==1 and (dimension>=value.ndim-2 or value.shape[dimension]==1)
                elif name in ('aten.logical_not.default','aten.bitwise_not.default') and value.dtype==torch.bool:
                    safe=True
                    negated=not negated
                # No inference across transpose/permutation, offset slices,
                # Boolean arithmetic or unknown operations. Track forbidden
                # results explicitly so they cannot become a fresh root.
                origin=(source,negated) if safe else None
            self.remember(result,origin)
        return result


def _table_contract(source,negated,fill):
    if (source.device.type!='cpu' or source.dtype not in (torch.bool,torch.uint8) or source.ndim<2
            or source.shape[-1]!=source.shape[-2] or math.prod(source.shape[:-2])!=1):
        raise ValueError('eager mask needs an actual shared square Boolean/binary-byte table')
    tokens=source.shape[-1]
    matrix=source.reshape(tokens,tokens)
    final=~matrix[-1].bool() if negated else matrix[-1].bool()
    width=int(final.count_nonzero())
    if width<=0:
        raise ValueError('eager causal mask must retain a self token')
    key=torch.arange(tokens).unsqueeze(0)
    checksum=hashlib.sha256()
    for start in range(0,tokens,128):
        stop=min(tokens,start+128)
        query=torch.arange(start,stop).unsqueeze(1)
        expected=(key<=query)&(key>query-width)
        chunk = matrix[start:stop]
        if source.dtype == torch.uint8 and not bool(((chunk==0)|(chunk==1)).all()):
            raise ValueError('eager byte mask must be binary over the complete shared table')
        actual=~chunk.bool() if negated else chunk.bool()
        if not torch.equal(actual,expected):
            raise ValueError('actual eager mask table is not a uniform causal/local band')
        checksum.update(actual.contiguous().view(torch.uint8).numpy().tobytes())
    return DenseEagerMaskContract(None if width==tokens else width,tokens,checksum.hexdigest(),fill,
        mask_dtype=torch.uint8 if source.dtype==torch.uint8 else None)


def observe_eager_attention_mask(attention,**geometry):
    if set(geometry.get('projection_attributes',{})) in ({'q','kv'},{'qk','v'}):
        # Independent tagged Q/K/PV discovery executes TWO actual tiny calls.
        # Do this OUTSIDE where-lineage observation, otherwise its diagnostic
        # masks contaminate the one actual arithmetic-consumer gate below.
        from .dense_partial_qkv_observation import observe_partial_qkv_layout
        if '_partial_projection_observation' in geometry:
            raise ValueError('mask observation must own its actual partial projection proof')
        geometry = dict(geometry, _partial_projection_observation=observe_partial_qkv_layout(attention,
            **{name:geometry[name] for name in ('projection_attributes','query_heads','kv_heads',
                                              'head_dimension','hidden_dimension')}))
    observer=_MaskLineage()
    with observer:
        arithmetic=observe_attention_execution_contract(attention,**geometry)
    arithmetic.requires_bounded_eager()
    if not observer.conditions:
        raise MissingEagerWhereMask('eager attention needs one represented actual Boolean where-mask consumer')
    if len(observer.conditions)!=1 or observer.conditions[0] is None:
        raise ValueError('eager attention needs one represented actual Boolean where-mask consumer')
    return arithmetic,_table_contract(*observer.conditions[0])
