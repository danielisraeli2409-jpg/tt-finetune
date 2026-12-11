"""Explicit logical/physical head transport; NOT new attention admission.

Projection rows keep their true model width. Padding is inserted per head on
device, not by reinterpreting implicit TTNN layout padding as model channels.
An arbitrary-scale native backward owner is still required before D80 training
can consume this component. Qualified Qwen attention is unchanged.
"""
from dataclasses import dataclass

import torch

from tt_finetune.kernels.tt_lang_dense_column_transport import plan_dense_column_transport


@dataclass(frozen=True)
class DenseHeadGeometry:
    heads: int
    logical_dimension: int
    physical_dimension: int

    def __post_init__(self):
        if (any(type(v) is not int or v <= 0 for v in
                (self.heads,self.logical_dimension,self.physical_dimension))
                or self.physical_dimension % 32 or self.physical_dimension < self.logical_dimension
                or self.logical_columns % 32):
            raise ValueError('dense head geometry requires tiled projection width and sufficient physical head width')

    @classmethod
    def tiled(cls, *, heads, logical_dimension):
        if type(logical_dimension) is not int or logical_dimension <= 0:
            raise ValueError('dense head geometry needs a positive integer logical dimension')
        return cls(heads,logical_dimension,(logical_dimension+31)//32*32)

    @property
    def logical_columns(self):
        return self.heads*self.logical_dimension

    @property
    def physical_columns(self):
        return self.heads*self.physical_dimension

    @property
    def attention_scale(self):
        return self.logical_dimension**-0.5

    @property
    def requires_explicit_backward_scale(self):
        return self.logical_dimension != self.physical_dimension

    @property
    def pad_order(self):
        return tuple(head*self.logical_dimension+channel if channel < self.logical_dimension else -1
                     for head in range(self.heads) for channel in range(self.physical_dimension))

    @property
    def unpad_order(self):
        return tuple(head*self.physical_dimension+channel
                     for head in range(self.heads) for channel in range(self.logical_dimension))

    def require_implicit_scale_backward(self):
        if self.requires_explicit_backward_scale:
            raise ValueError('padded heads require an explicit logical-scale native backward owner')


class DenseHeadTransport:
    def __init__(self,geometry,*,tokens,device,destinations):
        if not isinstance(geometry,DenseHeadGeometry):
            raise ValueError('dense head transport needs an explicit head geometry')
        self.geometry,self.tokens = geometry,tokens
        self.device,self.destinations = torch.device(device),destinations
        if self.device.type not in ('cpu','xla') or self.device != destinations.device:
            raise ValueError('dense head transport destinations must share its execution device')
        self.pad_plan = plan_dense_column_transport(rows=tokens,source_columns=geometry.logical_columns,
                                                    order=geometry.pad_order)
        self.unpad_plan = plan_dense_column_transport(rows=tokens,source_columns=geometry.physical_columns,
                                                      order=geometry.unpad_order)

    @torch.no_grad()
    def _transport(self,value,plan,name):
        if (value.shape != (self.tokens,plan.source_columns) or value.device != self.device
                or value.dtype != torch.bfloat16):
            raise ValueError('dense head transport source differs from the owned BF16 projection geometry')
        if self.geometry.logical_dimension == self.geometry.physical_dimension:
            return value
        if self.device.type == 'cpu':
            result = torch.zeros(self.tokens,plan.output_columns,dtype=value.dtype,device=value.device)
            output_indices = [i for i,v in enumerate(plan.order) if v >= 0]
            result[:,output_indices] = value[:,[plan.order[i] for i in output_indices]]
            return result
        from tt_finetune.kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
        operation = build_tt_lang_dense_column_transport(rows=self.tokens,source_columns=plan.source_columns,
                                                         order=plan.order)
        return operation(value,self.destinations.buffer('head_transport.'+name,(self.tokens,plan.output_columns)))

    def pad(self,value,*,name):
        return self._transport(value,self.pad_plan,'pad.'+name)

    def unpad(self,value,*,name):
        return self._transport(value,self.unpad_plan,'unpad.'+name)
