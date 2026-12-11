"""Original shared ordinal coefficients at actual trainable module boundaries.

Reuses the original coefficient controller and the existing typed expression
replay. This file neither generates random values nor creates CPU masks/model
activations. Unmodified ExplicitMaskDropout supplies the recorded source VJP.
"""
from dataclasses import replace
import hashlib,json

import torch

from .dense_promoted_dropout import OrdinalFP32DropoutController,OrdinalFP32DropoutFrame
from .dense_trainable_modules import observe_trainable_module,_ModuleReplay
from .training_dropout import ExplicitMaskDropout


def source_input_sites(plan,controller,source_sites):
    if type(controller)is not OrdinalFP32DropoutController:
        raise ValueError('Module stochastic input needs the existing original ordinal controller')
    actual=controller.sites_by_sequence.get(plan.sequence_length,())
    ordered=tuple(source_sites)
    if len(ordered)!=len(plan.dropout_sites):
        raise ValueError('Module prefix needs every actually observed source input consumer')
    result=[];seen=set()
    for index,(site,row)in enumerate(zip(plan.dropout_sites,ordered,strict=True)):
        path=row.get('path');found=[(ordinal,item)for ordinal,item in enumerate(actual)if item['path']==path]
        if len(found)!=1 or path in seen:
            raise ValueError('Module input site is not unique in the original full ordinal roster')
        ordinal,item=found[0];seen.add(path)
        shape=(plan.batch_size,plan.sequence_length,plan.hidden_size)
        if (tuple(item['shape'])!=shape or tuple(row['shape'])!=shape
                or item['probability']!=site.probability or row['probability']!=site.probability
                or row.get('role')!='input'
                or ('original_ordinal'in row and row['original_ordinal']!=ordinal)
                or (len(ordered)>1 and row.get('prefix_site_index')!=index)):
            raise ValueError('Module stochastic input changed original shape, probability, ordinal or prefix placement')
        result.append(dict(row,original_ordinal=ordinal,prefix_site_index=index))
    return tuple(result)


def observed_source_ordinal_product(*,probability,shape,input_dtype):
    """Literal existing source callable, including its actual promotion/VJP."""
    module=ExplicitMaskDropout(probability,shape)
    module.train()
    observation=observe_trainable_module(module,input_shape=tuple(shape),input_dtype=input_dtype,
        output_shape=tuple(shape),output_dtype=torch.float32,allow_frozen=True)
    coefficients=[name for name in observation.expression.root_names if name.startswith('buffer::')]
    if len(coefficients)!=1 or observation.parameter_ports:
        raise ValueError('Original ordinal product changed its one coefficient/no-parameter contract')
    role,=coefficients
    expression=replace(observation.expression,runtime_input_names=(role,))
    digest=hashlib.sha256(json.dumps(dict(expression=expression.provenance(),
        original_coefficient_role=role,source_callable='ExplicitMaskDropout.forward'),sort_keys=True,default=str).encode()).hexdigest()
    return replace(observation,expression=replace(expression,sha256=digest),frozen_ports=()),role


class SourceOrdinalModuleProduct:
    """One source consumer; shares full-roster frame, owns only its saved VJP."""
    def __init__(self,*,site,controller,input_dtype,device,boundary):
        if type(controller)is not OrdinalFP32DropoutController or input_dtype not in(torch.bfloat16,torch.float32):
            raise ValueError('Source ordinal product requires its original controller and actual caller precision')
        shape=tuple(site.get('shape',()))
        if len(shape)!=3 or site.get('role')not in('input','attention_output','mlp_output'):
            raise ValueError('Source module product is a sequence-linear input/residual consumer, not a probability workspace')
        if (site.get('original_consumer_dtype',str(input_dtype))!=str(input_dtype)
                or site.get('coefficient_dtype','torch.float32')!='torch.float32'):
            raise ValueError('Source module product changed its actually observed caller/coefficient precision')
        rows=controller.sites_by_sequence.get(shape[1],())
        matches=[(ordinal,row)for ordinal,row in enumerate(rows)if row['path']==site.get('path')]
        if len(matches)!=1:raise ValueError('Source module consumer is absent from the original full ordinal roster')
        ordinal,row=matches[0]
        if (tuple(row['shape'])!=shape or row['probability']!=site.get('probability')
                or site.get('original_ordinal',ordinal)!=ordinal):
            raise ValueError('Source module consumer changed its original geometry/probability/ordinal')
        self.site,self.controller,self.device=dict(site,original_ordinal=ordinal),controller,torch.device(device)
        self.observation,self.role=observed_source_ordinal_product(probability=site['probability'],
            shape=tuple(site['shape']),input_dtype=input_dtype)
        self.replay=_ModuleReplay(self.observation.expression,device=self.device,boundary=boundary)
        self.frame=self.coefficient=self._identity_pending=None
        self._bound_generation=0

    @property
    def pending(self):return self._identity_pending if self._identity_pending is not None else self.replay.pending

    def bind(self,coefficient,frame):
        if (self.pending is not None or type(frame)is not OrdinalFP32DropoutFrame
                or frame!=self.controller.frame(training=frame.training)
                or not isinstance(coefficient,torch.Tensor) or coefficient.device!=self.device or coefficient.dtype!=torch.float32
                or tuple(coefficient.shape)!=tuple(self.site['shape']) or coefficient.requires_grad
                or not coefficient.is_contiguous()):
            raise ValueError('Source ordinal product needs its idle actual shared frame/coefficient DEVICE port')
        self.coefficient,self.frame=coefficient,frame
        self.replay.refresh({});self._bound_generation=self.replay.generation

    def _frame(self):
        if (self.frame is None or self.frame!=self.controller.frame(training=self.frame.training)
                or self.replay.generation!=self._bound_generation):
            raise RuntimeError('Source ordinal product lost its original unadvanced frame/generation')

    def forward(self,value,*,save_backward=True):
        self._frame()
        if self.pending is not None:raise RuntimeError('Source ordinal product has a pending derivative')
        if tuple(value.stride())!=dict(self.observation.source_root_strides)['input']:
            raise ValueError('Source ordinal input changed its actual recorded layout')
        if not self.frame.training:
            self.replay._check('input',value)
            if save_backward:self._identity_pending=(tuple(value.shape),value.dtype,self.replay.generation)
            return value
        return self.replay.forward(value,save_backward=save_backward,
            runtime_inputs={self.role:self.coefficient})

    def backward(self,gradient):
        self._frame()
        if self._identity_pending is not None:
            shape,dtype,generation=self._identity_pending
            if (tuple(gradient.shape)!=shape or gradient.dtype!=dtype or gradient.device!=self.device
                    or generation!=self.replay.generation):
                raise ValueError('Eval identity derivative changed its actual source type/generation')
            self._identity_pending=None;return gradient
        result=self.replay.backward(gradient)
        if set(result)!={'input'}:raise ValueError('Original coefficient input invented a trainable gradient')
        return result['input']

    def boundary_tensors(self):
        values=[]if self.coefficient is None else[self.coefficient]
        if self.replay.current is not None:values.extend(self.replay.current.values())
        if self.replay.pending is not None:values.extend(self.replay.pending.tensors)
        return tuple({id(value):value for value in values}.values())

    def rebind_leaves(self,mapping):
        if self.coefficient is not None:self.coefficient=mapping[id(self.coefficient)]
        if self.replay.current is not None:
            self.replay.current={name:mapping[id(value)]for name,value in self.replay.current.items()}
        if self.replay.pending is not None:
            self.replay.pending=self.replay.pending.rebind(lambda values:tuple(mapping[id(value)]for value in values))

    def provenance(self):
        return dict(contract='ACTUAL_SOURCE_ORDINAL_COEFFICIENT_MODULE_INPUT_V1',
            source_path=self.site['path'],original_ordinal=self.site['original_ordinal'],
            controller_consumer_signature=self.controller.consumer_signature,
            # The executable expression retains actual torch.dtype leaves.
            # Its established module-provenance view serializes only typed
            # metadata; never stringify a tensor or mutate the executable tape.
            expression=self.observation.provenance()['expression'],
            coefficient_dtype='torch.float32',new_RNG_or_counter_advance=False,
            CPU_masks_or_activation_fallback=False,numerical_accepted=False,physical_accepted=False)


# Input prefixes and residual regions share exactly this qualified-candidate
# scalar product/lifetime, rather than duplicating RNG or numerical logic.
SourceOrdinalInputProduct=SourceOrdinalModuleProduct
