"""Full/module-to-save projection on existing layer and expression lifetimes.

No invented LoRA factors/rank and no frozen substitute for evolving weights.
The literal callable/VJP remains unqualified on TT until its actual source
compiler weight-adjoint orientation and precision are independently compared.
"""
from dataclasses import replace
import math

import torch

from .dense_trainable_modules import observe_trainable_module,TrainableModuleOwner


def observe_full_module_projection(projection,*,caller_shape,input_dtype=None,output_dtype=None):
    """Same actual full-source observation for owner and resource planner.

    Caller/output precision is observed by the model probe, never inferred from
    frozen backing storage for promoted execution. Defaults preserve legacy
    homogeneous full-module call sites. This function executes metadata only.
    """
    outputs,inputs=projection.weight_out_in.shape
    input_dtype=projection.weight_out_in.dtype if input_dtype is None else input_dtype
    output_dtype=projection.weight_out_in.dtype if output_dtype is None else output_dtype
    if (input_dtype not in(torch.bfloat16,torch.float32)or output_dtype not in(torch.bfloat16,torch.float32)
            or projection.trainable_source_module is None or len(caller_shape)not in(2,3)
            or caller_shape[-1]!=inputs):
        raise ValueError('Complete source observation needs its actual typed input/output caller')
    source_module=projection.trainable_source_module
    runtime_buffers=()
    if projection.lora_dropout_source_module is not None:
        from .dense_lora_input_dropout import projection_source_for_geometry
        from .packed_state import _active_adapter
        if projection.lora_dropout_source_module is not source_module:
            raise ValueError('Complete module stochastic input must preserve its original source authority')
        source_module=projection_source_for_geometry(source_module,caller_shape)
        dropout=source_module.lora_dropout[_active_adapter(source_module)]
        paths=[path for path,value in source_module.named_buffers()if value is dropout.mask]
        if len(paths)!=1:raise ValueError('Complete module needs its unique actual coefficient buffer')
        runtime_buffers=(('dropout_coefficient',paths[0],dropout.mask),)
    observation=observe_trainable_module(source_module,input_shape=caller_shape,
        input_dtype=input_dtype,output_shape=(*caller_shape[:-1],outputs),
        output_dtype=output_dtype,allow_frozen=projection.frozen_storage_policy is not None,
        runtime_buffers=runtime_buffers)
    mapping=dict(projection.source_module_parameter_names)
    if set(mapping)!=set(observation.source_parameter_order):
        raise ValueError('Full projection port roster omits an actual source parameter')
    source_dora_parameter_name=None
    source=projection.trainable_source_module
    if hasattr(source,'lora_A'):
        from .packed_state import _active_adapter
        adapter=_active_adapter(source)
        if getattr(source,'use_dora',{}).get(adapter,False):
            magnitude=source.lora_magnitude_vector[adapter].weight
            local=[name for name,value in source.named_parameters()if value is magnitude]
            if (not magnitude.requires_grad or len(local)!=1 or local[0]not in mapping
                    or sum(name==mapping[local[0]]for name in mapping.values())!=1):
                raise ValueError('Complete original DoRA module must own its real magnitude exactly once')
            source_dora_parameter_name=mapping[local[0]]
    observation=replace(observation,parameter_ports=tuple((role,mapping[name])
        for role,name in observation.parameter_ports),
        source_parameter_order=tuple(mapping[name]for name in observation.source_parameter_order))
    return source_module,observation,source_dora_parameter_name


class DenseFullModuleProjection:
    typed_projection_checkpoint=True

    def __init__(self,projection,*,tokens,device,destinations,caller_shape=None,
                 shared_frozen_from=None,reference_base_width=None,reference_rank_width=None,
                 input_dtype=None,output_dtype=None):
        self.projection,self.tokens,self.device=projection,tokens,torch.device(device)
        self.destinations=destinations
        self.outputs,self.inputs=projection.weight_out_in.shape
        self.caller_shape=(1,tokens,self.inputs)if caller_shape is None else tuple(caller_shape)
        storage_policy=projection.frozen_storage_policy
        if (projection.trainable_source_module is None or (not projection.source_module_parameter_names and storage_policy is None)
                or projection.lora_a is not None or projection.lora_b is not None
                or projection.ia3_scale is not None or projection.dora_magnitude is not None
                or reference_rank_width is not None or self.device!=destinations.device
                or len(self.caller_shape)not in(2,3)or self.caller_shape[-1]!=self.inputs
                or math.prod(self.caller_shape[:-1])!=tokens):
            raise ValueError('Full projection needs its complete actual source callable and physical caller')
        source_module,self.observation,self.source_dora_parameter_name=observe_full_module_projection(
            projection,caller_shape=self.caller_shape,input_dtype=input_dtype,output_dtype=output_dtype)
        observation=self.observation
        self.input_dtype=observation.expression.root_dtypes[0]
        self.output_dtype=observation.expression.root_dtypes[-1]
        boundary=lambda values:values
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            boundary=lambda values:_device_data_leaves(tuple(values),allow_materialized_aliases=True)
        if storage_policy is None:
            self.owner=TrainableModuleOwner(observation,device=self.device,boundary=boundary)
        else:
            from .native_frozen_storage_plan import source_storage_module_owner
            self.owner=source_storage_module_owner(observation,source_module,
                storage_policy,device=self.device,boundary=boundary)
        if shared_frozen_from is not None and (
                not isinstance(shared_frozen_from,DenseFullModuleProjection)
                or shared_frozen_from.projection is not projection or shared_frozen_from.device!=self.device):
            raise ValueError('Full projection sharing requires the same source callable authority')
        # Expose current-root aliases for old boundary/provenance consumers.
        # NEVER upload another initial full weight just for those attributes.
        source=projection.trainable_source_module
        source_names={id(value):name for name,value in source.named_parameters()}
        self.weight_role='parameter::'+source_names[id(source.weight)]
        raw_bias=getattr(source,'bias',None)
        self.bias_role=None if raw_bias is None else'parameter::'+source_names[id(raw_bias)]
        self.weight=self.bias=None
        self.logical_rank=projection.source_module_logical_rank
        if self.logical_rank is None:self.physical_rank=None
        else:
            from .physical_geometry import RankGeometry
            self.physical_rank=RankGeometry(self.logical_rank).physical_rank
        self.reference_base_width=self.outputs if reference_base_width is None else reference_base_width
        self.reference_rank_width=None
        self.reference_forward_input_group=self.reference_input_gradient_columns=None
        self.adjoint_device_leaves=False;self.adjoint_device_leaf_calls=0
        self.coefficient=self.coefficient_frame=None

    @property
    def generation(self):return self.owner.generation

    def bind_coefficient(self,value,frame):
        from .dense_promoted_dropout import OrdinalFP32DropoutFrame
        if (not self.observation.runtime_ports or self.pending is not None
                or not isinstance(frame,OrdinalFP32DropoutFrame)
                or not isinstance(value,torch.Tensor)or tuple(value.shape)!=self.caller_shape
                or value.dtype!=torch.float32 or value.device!=self.device or value.requires_grad):
            raise ValueError('Complete source module needs its actual idle FP32 ordinal coefficient frame')
        self.coefficient,self.coefficient_frame=value,frame

    @property
    def pending(self):return self.owner.pending

    @pending.setter
    def pending(self,value):
        if value is not None:raise ValueError('Full module checkpoints use their actual expression authority')
        self.owner.replay.pending=None

    def _initial(self):
        if self.generation or self.pending is not None:
            raise RuntimeError('Full projection grouping requires an initial idle owner')

    def bind_forward_input_group(self,base_columns,rank_columns):
        self._initial()
        if type(base_columns)is not int or base_columns<self.outputs or rank_columns is not None:
            raise ValueError('Full projection cannot invent LoRA grouping/rank')
        self.reference_forward_input_group=(base_columns,None)

    def bind_input_gradient_group(self,reference_columns):
        self._initial()
        if type(reference_columns)is not int or reference_columns<self.inputs:
            raise ValueError('Full projection requires its actual input-adjoint geometry')
        self.reference_input_gradient_columns=reference_columns

    def bind_adjoint_device_leaves(self):
        self._initial()
        if self.device.type!='xla'or self.adjoint_device_leaves:
            raise RuntimeError('Full projection completion requires an initial XLA owner')
        self.adjoint_device_leaves=True

    def refresh(self,current):
        from .dense_trainable_bridge import _source_parameter_layout
        self.owner.refresh(_source_parameter_layout(self.observation,current))
        roots=self.owner.replay.current
        weight=roots[self.weight_role]
        self.weight=weight.T if self.projection.source_storage_layout=='in_out'else weight
        self.bias=None if self.bias_role is None else roots[self.bias_role]

    def forward(self,source,*,save_backward=True):
        if tuple(source.shape)!=(self.tokens,self.inputs):
            raise ValueError('Full projection input differs from the actual layer port')
        options={}
        if self.observation.runtime_ports:
            if self.coefficient is None:raise ValueError('Complete source module lacks its live ordinal coefficient')
            options['runtime_inputs']=dict(dropout_coefficient=self.coefficient)
        return self.owner.forward(source.reshape(self.caller_shape),save_backward=save_backward,**options).reshape(self.tokens,self.outputs)

    def backward(self,gradient,*,accumulated=None,adapter_gradient_first=None):
        if tuple(gradient.shape)!=(self.tokens,self.outputs):
            raise ValueError('Full projection output adjoint differs from its actual port')
        if adapter_gradient_first is not None and type(adapter_gradient_first)is not bool:
            raise ValueError('Full projection branch-arrival option must be explicit')
        dx,named=self.owner.backward(gradient.reshape((*self.caller_shape[:-1],self.outputs)))
        dx=dx.reshape(self.tokens,self.inputs)
        if accumulated is not None:
            if accumulated.shape!=dx.shape or accumulated.dtype!=dx.dtype or accumulated.device!=dx.device:
                raise ValueError('Full projection shared input join changes the source tensor contract')
            # Like the existing single-path projection, the containing layer
            # owns this branch arrival; there is no fictitious adapter join.
            dx=accumulated+dx
        if self.adjoint_device_leaves:self.adjoint_device_leaf_calls+=1
        return dx,named

    def boundary_tensors(self):
        return tuple(value for value in(self.weight,self.bias,self.coefficient)if value is not None)+self.owner.boundary_tensors()

    def rebind_leaves(self,mapping):
        if self.weight is not None:self.weight=mapping[id(self.weight)]
        if self.bias is not None:self.bias=mapping[id(self.bias)]
        if self.coefficient is not None:self.coefficient=mapping[id(self.coefficient)]
        self.owner.rebind_leaves(mapping)
