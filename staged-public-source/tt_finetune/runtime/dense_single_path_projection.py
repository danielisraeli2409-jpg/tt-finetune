"""Typed IA3/frozen linear ownership inside the existing dense layer engine.

These projections have one input-adjoint path. Shared-input accumulation is an
enclosing join, not a fabricated LoRA adapter/base split inside the projection.
"""
import math

import torch

from .dense_projection_expression import (
    ProjectionExpressionOwner,observe_ia3_projection,observe_frozen_projection)


class DenseSinglePathProjection:
    typed_projection_checkpoint=True

    def __init__(self,projection,*,tokens,device,destinations,caller_shape=None,
                 shared_frozen_from=None,reference_base_width=None,reference_rank_width=None,
                 frozen_storage_format=None):
        self.projection=projection;self.device=torch.device(device);self.destinations=destinations
        self.tokens=tokens;self.outputs,self.inputs=projection.weight_out_in.shape
        self.logical_rank=self.physical_rank=None
        self.caller_shape=(1,tokens,self.inputs)if caller_shape is None else tuple(caller_shape)
        if (projection.lora_a is not None or projection.lora_b is not None
                or projection.dora_magnitude is not None or reference_rank_width is not None
                or self.device!=destinations.device or self.device.type not in('cpu','xla')
                or len(self.caller_shape)not in(2,3)or self.caller_shape[-1]!=self.inputs
                or math.prod(self.caller_shape[:-1])!=tokens):
            raise ValueError('Single-path projection requires its actual non-LoRA typed caller')
        self.frozen_storage_format=frozen_storage_format
        self.frozen_storage_contract=None
        self._original_frozen_storage_source=None
        if frozen_storage_format is not None:
            from .native_frozen_blockfloat import source_linear_storage_contract
            self.frozen_storage_contract=source_linear_storage_contract(projection,frozen_storage_format)
            if self.device.type!='xla':
                raise ValueError('CPU clone is not original compiled block-float training execution')
        if projection.ia3_scale is not None:
            module=projection.ia3_source_module
            self.expression=observe_ia3_projection(module,input_shape=self.caller_shape)
        else:
            module=projection.frozen_source_module
            self.expression=observe_frozen_projection(module,input_shape=self.caller_shape,
                input_dtype=projection.weight_out_in.dtype)
        if shared_frozen_from is None:
            self.weight, self.bias = projection.weight_out_in, projection.bias
            if frozen_storage_format is None:
                from .segmented_resident_engine import stream_initialized_input

                role = f"projection.{projection.path}"
                self.weight = stream_initialized_input(f"{role}.weight", self.weight, self.device)
                if self.bias is not None:
                    self.bias = stream_initialized_input(f"{role}.bias", self.bias, self.device)
        else:
            if (not isinstance(shared_frozen_from,DenseSinglePathProjection)
                    or shared_frozen_from.projection is not projection or shared_frozen_from.device!=self.device
                    or shared_frozen_from.frozen_storage_format!=frozen_storage_format):
                raise ValueError('Shared frozen operands require the same canonical projection owner')
            self.weight,self.bias=shared_frozen_from.weight,shared_frozen_from.bias
            self._original_frozen_storage_source=shared_frozen_from._original_frozen_storage_source
        boundary=lambda values:values
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            boundary=lambda values:_device_data_leaves(tuple(values),allow_materialized_aliases=True)
        if frozen_storage_format is None:
            self.replay=ProjectionExpressionOwner(self.expression,device=self.device,boundary=boundary)
        else:
            from .native_frozen_frontend_owner import OriginalTTFrozenLinearReplay
            self.replay=OriginalTTFrozenLinearReplay(projection,storage_format=frozen_storage_format,
                expression=self.expression,device=self.device,boundary=boundary,shared=shared_frozen_from)
            self.weight,self.bias=self.replay.raw_weight,self.replay.raw_bias
            self._original_frozen_storage_source=self.weight
            self.frozen_storage_contract=self.replay.storage_contract
        self.reference_base_width=self.outputs if reference_base_width is None else reference_base_width
        self.reference_rank_width=None
        self.reference_forward_input_group=self.reference_input_gradient_columns=None
        self.adjoint_device_leaves=False;self.adjoint_device_leaf_calls=0

    @property
    def generation(self):return self.replay.generation

    @property
    def pending(self):return self.replay.pending

    @pending.setter
    def pending(self,value):
        if value is not None:raise ValueError('Single-path checkpoints must use their typed owner')
        self.replay.pending=None

    def refresh(self,logical_state):
        p=self.projection
        values=dict(weight=self.weight.T if p.source_storage_layout=='in_out'else self.weight)
        if self.bias is not None:values['bias']=self.bias
        if p.ia3_parameter_name is not None:values['ia3']=logical_state[p.ia3_parameter_name]
        self.replay.refresh(values)

    def _initial(self):
        if self.generation or self.pending is not None:raise RuntimeError('Projection grouping requires an initial idle owner')

    def bind_forward_input_group(self,base_columns,rank_columns):
        self._initial()
        if self.reference_forward_input_group is not None or type(base_columns)is not int or base_columns<self.outputs or rank_columns is not None:
            raise ValueError('Single-path grouping must not invent a LoRA rank width')
        self.reference_forward_input_group=(base_columns,None)

    def bind_input_gradient_group(self,reference_columns):
        self._initial()
        if self.reference_input_gradient_columns is not None or type(reference_columns)is not int or reference_columns<self.inputs:
            raise ValueError('Single-path grouping requires its actual input-adjoint width')
        self.reference_input_gradient_columns=reference_columns

    def bind_adjoint_device_leaves(self):
        self._initial()
        if self.device.type!='xla'or self.adjoint_device_leaves:raise RuntimeError('Completed adjoints require an initial XLA owner')
        self.adjoint_device_leaves=True

    def forward(self,source,*,save_backward=True):
        if tuple(source.shape)!=(self.tokens,self.inputs):raise ValueError('Projection input differs from its actual engine port')
        return self.replay.forward(source.reshape(self.caller_shape),save_backward=save_backward).reshape(self.tokens,self.outputs)

    def backward(self,gradient,*,accumulated=None,adapter_gradient_first=None):
        if tuple(gradient.shape)!=(self.tokens,self.outputs):raise ValueError('Projection adjoint differs from its actual engine port')
        if adapter_gradient_first is not None and type(adapter_gradient_first)is not bool:
            raise ValueError('Branch-arrival override must be explicitly typed')
        derivatives=self.replay.backward(gradient.reshape((*self.caller_shape[:-1],self.outputs)))
        dx=derivatives['input'].reshape(self.tokens,self.inputs)
        if accumulated is not None:
            if accumulated.shape!=dx.shape or accumulated.dtype!=dx.dtype or accumulated.device!=dx.device:
                raise ValueError('Shared input join differs from its original adjoint ABI')
            # The containing backward schedule owns the already-arrived branch.
            # IA3/frozen linear has no inner two-branch adapter/base join.
            dx=accumulated+dx
        if self.adjoint_device_leaves:self.adjoint_device_leaf_calls+=1
        p=self.projection
        return dx,({p.ia3_parameter_name:derivatives['ia3']}if p.ia3_parameter_name is not None else{})

    def boundary_tensors(self):
        values=[v for v in(self.weight,self.bias,self._original_frozen_storage_source)if v is not None]
        if self.replay.current is not None:values.extend(self.replay.current.values())
        if self.pending is not None:values.extend(self.pending.tensors)
        return tuple(values)

    def rebind_leaves(self,mapping):
        if self.frozen_storage_format is not None:
            self.replay.retain_completed_views(mapping)
            return
        leaf=lambda value:None if value is None else mapping[id(value)]
        self.weight,self.bias=leaf(self.weight),leaf(self.bias)
        self._original_frozen_storage_source=leaf(self._original_frozen_storage_source)
        if self.replay.current is not None:self.replay.current={name:leaf(value)for name,value in self.replay.current.items()}
        if self.pending is not None:self.replay.pending=self.pending.rebind(lambda values:tuple(map(leaf,values)))
