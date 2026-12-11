"""Typed actual-DoRA projection owner inside the shared dense engine.

This capability is isolated until enclosing-layer/source qualification. It does
not select a second backend, replace the reference, or admit vanilla DoRA kernels.
"""
import math

import torch

from .dense_projection_expression import (ProjectionExpressionOwner,observe_dora_projection,
    compiled_tt_linear_weight_adjoint)
from .physical_geometry import RankGeometry


class DenseDoRAProjection:
    typed_projection_checkpoint=True
    def __init__(self,projection,*,tokens,device,destinations,caller_shape=None,
                 reference_base_width=None,reference_rank_width=None,shared_frozen_from=None,input_dtype=torch.bfloat16):
        self.projection=projection;self.device=torch.device(device);self.destinations=destinations
        self.tokens=tokens;self.outputs,self.inputs=projection.weight_out_in.shape
        self.logical_rank=projection.logical_rank;self.physical_rank=RankGeometry(self.logical_rank).physical_rank
        self.caller_shape=(1,tokens,self.inputs)if caller_shape is None else tuple(caller_shape)
        if (projection.dora_magnitude is None or projection.dora_source_module is None
                or self.device.type not in ('cpu','xla')or self.device!=destinations.device
                or len(self.caller_shape)not in (2,3)or self.caller_shape[-1]!=self.inputs
                or math.prod(self.caller_shape[:-1])!=tokens):
            raise ValueError('DoRA needs its actual canonical magnitude, caller and device owners')
        source=projection.dora_source_module
        self.coefficient=self.coefficient_frame=None
        if projection.lora_dropout_source_module is not None:
            from .dense_lora_input_dropout import projection_source_for_geometry,select_compiled_tt_lora_dropout_contract
            source=projection_source_for_geometry(source,self.caller_shape)
            self.expression=observe_dora_projection(source,input_shape=self.caller_shape,input_dtype=input_dtype)
            if self.device.type=='xla':
                self.expression=select_compiled_tt_lora_dropout_contract(self.expression,
                    adapter_dtype=projection.lora_a.dtype,source_storage_layout=projection.source_storage_layout)
        else:self.expression=compiled_tt_linear_weight_adjoint(observe_dora_projection(
            source,input_shape=self.caller_shape,input_dtype=input_dtype))
        if shared_frozen_from is None:
            from .segmented_resident_engine import stream_initialized_input

            self.weight=stream_initialized_input('dense.dora.weight',projection.weight_out_in,self.device)
            self.bias=(None if projection.bias is None else
                       stream_initialized_input('dense.dora.bias',projection.bias,self.device))
        else:
            if (not isinstance(shared_frozen_from,DenseDoRAProjection)
                    or shared_frozen_from.projection is not projection or shared_frozen_from.device!=self.device):
                raise ValueError('Shared DoRA frozen operands need the same actual canonical owner')
            self.weight,self.bias=shared_frozen_from.weight,shared_frozen_from.bias
        self.a=self.b=self.magnitude=None
        boundary=lambda values:values
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            boundary=lambda values:_device_data_leaves(tuple(values),allow_materialized_aliases=True)
        self.replay=ProjectionExpressionOwner(self.expression,device=self.device,boundary=boundary)
        self.reference_base_width=self.outputs if reference_base_width is None else reference_base_width
        self.reference_rank_width=self.logical_rank if reference_rank_width is None else reference_rank_width
        self.reference_forward_input_group=self.reference_input_gradient_columns=None
        self.adjoint_device_leaves=False;self.adjoint_device_leaf_calls=0

    @property
    def generation(self):return self.replay.generation

    @property
    def pending(self):return self.replay.pending

    @pending.setter
    def pending(self,value):
        if value is not None:raise ValueError('DoRA checkpoints must be rebound through their typed owner')
        self.replay.pending=None

    def bind_coefficient(self,value,frame):
        from .dense_promoted_dropout import OrdinalFP32DropoutFrame
        if (self.projection.lora_dropout_source_module is None or self.pending is not None
                or not isinstance(frame,OrdinalFP32DropoutFrame)
                or tuple(value.shape)!=self.caller_shape or value.dtype!=torch.float32
                or value.device!=self.device or value.requires_grad):
            raise ValueError('DoRA dropout needs its actual idle original coefficient frame')
        self.coefficient,self.coefficient_frame=value,frame

    def refresh(self,logical_state):
        p=self.projection
        values=dict(weight=self.weight.T if p.source_storage_layout=='in_out'else self.weight,
            a=logical_state[p.a_parameter_name],b=logical_state[p.b_parameter_name],
            magnitude=logical_state[p.dora_magnitude_parameter_name])
        if self.bias is not None:
            values['bias']=logical_state[p.trainable_bias_parameter_name]if p.trainable_bias_parameter_name else self.bias
        self.replay.refresh(values)
        self.a,self.b,self.magnitude=values['a'],values['b'],values['magnitude']
        if self.bias is not None:self.bias=values['bias']

    def _initial(self):
        if self.generation or self.pending is not None:raise RuntimeError('DoRA grouping requires an initial idle owner')

    def bind_forward_input_group(self,base_columns,rank_columns):
        self._initial()
        if (self.reference_forward_input_group is not None or type(base_columns)is not int
                or type(rank_columns)is not int or base_columns<self.outputs or rank_columns<self.logical_rank):
            raise ValueError('DoRA grouping needs its actual source widths')
        self.reference_forward_input_group=(base_columns,rank_columns)

    def bind_input_gradient_group(self,reference_columns):
        self._initial()
        if self.reference_input_gradient_columns is not None or type(reference_columns)is not int or reference_columns<self.inputs:
            raise ValueError('DoRA grouping needs its actual source adjoint width')
        self.reference_input_gradient_columns=reference_columns

    def bind_adjoint_device_leaves(self):
        self._initial()
        if self.device.type!='xla'or self.adjoint_device_leaves:raise RuntimeError('DoRA completed edges require an initial XLA owner')
        self.adjoint_device_leaves=True

    def forward(self,source,*,save_backward=True):
        if tuple(source.shape)!=(self.tokens,self.inputs):raise ValueError('DoRA source differs from its flattened engine port')
        options={}
        if self.projection.lora_dropout_source_module is not None:
            if self.coefficient is None:raise RuntimeError('DoRA dropout requires its actually staged original coefficient')
            options['runtime_inputs']=dict(dropout_coefficient=self.coefficient)
        return self.replay.forward(source.reshape(self.caller_shape),save_backward=save_backward,**options).reshape(self.tokens,self.outputs)

    def backward(self,gradient,*,accumulated=None,adapter_gradient_first=None):
        if tuple(gradient.shape)!=(self.tokens,self.outputs):raise ValueError('DoRA adjoint differs from its engine port')
        if adapter_gradient_first is not None and type(adapter_gradient_first)is not bool:
            raise ValueError('DoRA input branch arrival must be explicit when overridden')
        if accumulated is not None and tuple(accumulated.shape)!=(self.tokens,self.inputs):
            raise ValueError('DoRA accumulated arrival differs from its engine port')
        # The actual tape's terminal join is adapter then base. Do not alter
        # the inner g + g*(ratio-1) join before the frozen-weight GEMM.
        derivatives=self.replay.backward(gradient.reshape((*self.caller_shape[:-1],self.outputs)),
            accumulated=None if accumulated is None else accumulated.reshape(self.caller_shape),
            reverse_input_arrivals=accumulated is not None and adapter_gradient_first is False)
        p=self.projection
        named={p.a_parameter_name:derivatives['a'],p.b_parameter_name:derivatives['b'],
               p.dora_magnitude_parameter_name:derivatives['magnitude']}
        if p.trainable_bias_parameter_name is not None:named[p.trainable_bias_parameter_name]=derivatives['bias']
        if self.adjoint_device_leaves:self.adjoint_device_leaf_calls+=1
        return derivatives['input'].reshape(self.tokens,self.inputs),named

    def boundary_tensors(self):
        values=[v for v in (self.weight,self.bias,self.a,self.b,self.magnitude,self.coefficient)if v is not None]
        if self.replay.current is not None:values.extend(self.replay.current.values())
        if self.pending is not None:values.extend(self.pending.tensors)
        return tuple(values)

    def rebind_leaves(self,mapping):
        leaf=lambda value:None if value is None else mapping[id(value)]
        for name in ('weight','bias','a','b','magnitude','coefficient'):setattr(self,name,leaf(getattr(self,name)))
        if self.replay.current is not None:
            self.replay.current={name:leaf(value)for name,value in self.replay.current.items()}
        if self.pending is not None:
            self.replay.pending=self.pending.rebind(lambda values:tuple(map(leaf,values)))
