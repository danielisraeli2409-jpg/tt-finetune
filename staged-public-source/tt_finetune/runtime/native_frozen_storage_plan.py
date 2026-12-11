"""Explicit frozen storage routing through existing source module owners.

No quantizer, numerical oracle, alternative engine or public admission lives
here. The qualified SDK must implement and prove the requested BFP layouts.
"""
from dataclasses import dataclass,replace
from fnmatch import fnmatch
import json
from pathlib import Path
import warnings

import torch

from .frozen_weight_storage import frozen_storage_contract


@dataclass(frozen=True)
class SourceFrozenStoragePlan:
    model:object
    eligible:dict
    overrides:dict
    document:dict

    def validate(self):
        actual=dict(self.model.named_parameters())
        if any(actual.get(name)is not value or value.requires_grad for name,value in self.eligible.items()):
            raise ValueError('Frozen storage source parameter identity/trainability changed')
        if frozen_storage_contract(self.model,self.eligible,self.overrides)!=self.document:
            raise ValueError('Frozen storage source geometry/precision changed')

    @property
    def reduced(self):return self.document['has_reduced_frozen_storage']

    def module_formats(self,module,observation):
        """Map exact actual module Parameters, not suffix/byte/shape guesses."""
        self.validate()
        by_id={id(value):(name,self.overrides[name])for name,value in self.eligible.items()
               if self.overrides.get(name)in('bfp_bf8','bfp_bf4')}
        frozen=dict(observation.frozen_ports);result={}
        for local,value in module.named_parameters():
            if id(value)not in by_id:continue
            role='parameter::'+local;observed=frozen.get(role)
            if observed is None:
                if role not in observation.expression.root_names:
                    # Existing observer pruned a genuinely unread inactive
                    # modules_to_save/adapter root. Do not upload or annotate it.
                    continue
                raise ValueError('Selected frozen storage parameter lacks its actual module frozen root')
            if (value.requires_grad or observed.dtype!=value.dtype or observed.shape!=value.shape or
                    observed.device!=value.device or observed.data_ptr()!=value.data_ptr()or
                    observed.stride()!=value.stride()):
                raise ValueError('Frozen storage module root differs from its original source Parameter')
            result[role]=by_id[id(value)][1]
        return result


def source_frozen_storage_plan(model,*,memory_mode='auto',weight_dtype_overrides=None):
    """Same explicit frozen RHS eligibility/overrides as the original loader.

    Public auto preserves source precision. Matrices that are actually trained
    (including full embeddings/head) are never compressed by this policy.
    """
    if memory_mode not in('auto','bf16','bf8_frozen','bf4_frozen'):
        raise ValueError('Unrepresented explicit frozen memory mode')
    modules=dict(model.named_modules());eligible={}
    for name,value in model.named_parameters():
        if value.requires_grad or not name.endswith('.weight'):continue
        owner=modules.get(name.rsplit('.',1)[0])
        if isinstance(owner,torch.nn.Linear)or type(owner).__name__=='Conv1D':eligible[name]=value
    requested={'auto':'bf16','bf16':'bf16','bf8_frozen':'bfp_bf8','bf4_frozen':'bfp_bf4'}[memory_mode]
    overrides={name:requested for name in eligible}if requested!='bf16'else{}
    user={}if weight_dtype_overrides is None else weight_dtype_overrides
    if isinstance(user,str)and user in('bf16','bfp_bf8','bfp_bf4'):user={'default':user}
    elif not isinstance(user,dict):user=json.loads(Path(user).read_text())
    if not isinstance(user,dict):raise ValueError('Frozen storage override file must contain an object')
    user=dict(user);default=user.pop('default',None)
    if default is not None:overrides.update({name:default for name in eligible})
    for pattern,dtype in user.items():
        matches=[name for name in eligible if fnmatch(name,pattern)]
        if not matches:warnings.warn('Frozen storage pattern matched no eligible frozen RHS: '+pattern)
        overrides.update({name:dtype for name in matches})
    document=frozen_storage_contract(model,eligible,overrides)
    return SourceFrozenStoragePlan(model,eligible,overrides,document)


def bind_canonical_frozen_storage(canonical,model,policy):
    """Reuse literal complete source projection callables, including transpose.

    The original module's frozen root orientation is retained. No manual
    quantize(W).T/quantize(W.T) substitution is made. Existing source module
    observers derive forward, dX and actual adapter gradients independently.
    """
    from .dense_trainable_bridge import DenseModuleCanonicalState
    from .dense_trainable_modules import trainable_parameter_inventory
    from .packed_state import _active_adapter
    if not isinstance(policy,SourceFrozenStoragePlan)or policy.model is not model:
        raise ValueError('Frozen storage needs the exact original source model policy')
    policy.validate()
    if not policy.reduced:return canonical
    if not isinstance(canonical,DenseModuleCanonicalState):
        raise ValueError('Compressed source projection/head routing requires existing module edges')
    names={id(value):name for name,value in model.named_parameters()}
    formats={id(policy.eligible[name]):fmt for name,fmt in policy.overrides.items()if fmt in('bfp_bf8','bfp_bf4')}
    def projection(p):
        source=model.get_submodule(p.path)
        base=source.get_base_layer()if hasattr(source,'get_base_layer')else getattr(source,'base_layer',source)
        fmt=formats.get(id(base.weight))
        if fmt is None:return p
        if base.weight.dtype!=torch.bfloat16:
            raise ValueError('Compressed original SDK source profile currently requires BF16 frozen backing')
        if p.lora_dropout_source_module is not None:
            from .training_dropout import ExplicitMaskDropout
            recorded=p.lora_dropout_source_module
            if not hasattr(source,'lora_dropout')or not hasattr(recorded,'lora_dropout'):
                raise ValueError('Compressed stochastic projection lost its actual original source owner')
            adapter=_active_adapter(source);dropout=source.lora_dropout[adapter]
            old=recorded.lora_dropout[_active_adapter(recorded)]
            if (type(dropout)is not ExplicitMaskDropout or type(old)is not ExplicitMaskDropout
                    or dropout.p!=old.p or dropout.shape!=old.shape
                    or dropout.training!=old.training or dropout.mask.dtype!=torch.float32
                    or old.mask.dtype!=dropout.mask.dtype or old.mask.shape!=dropout.mask.shape
                    or old.mask.stride()!=dropout.mask.stride()
                    or p.lora_dropout_source_path!=p.path+'.lora_dropout.'+adapter
                    or any(recorded.get_parameter(name)is not source.get_parameter(name)
                           for name in('lora_A.'+adapter+'.weight','lora_B.'+adapter+'.weight'))):
                raise ValueError('Compressed stochastic projection requires its source-exact live FP32 coefficient buffer')
        local=trainable_parameter_inventory(source)
        ports=tuple((item.name,names[id(item.value)])for item in local)
        rank=p.logical_rank
        dora=False
        if hasattr(source,'lora_A'):
            adapter=_active_adapter(source)
            rank=source.lora_A[adapter].weight.shape[0]
            dora=bool(getattr(source,'use_dora',{}).get(adapter,False))
        if dora or p.dora_magnitude is not None:
            if not dora:
                raise ValueError('Separate DoRA magnitude has no matching original complete source callable')
            magnitude=source.lora_magnitude_vector[adapter].weight
            if (not magnitude.requires_grad or id(magnitude)not in{ id(item.value)for item in local}
                    or id(magnitude)not in names):
                raise ValueError('Complete source DoRA roster omitted its actual trainable magnitude')
            if p.dora_magnitude is not None and (
                    p.dora_magnitude.shape!=magnitude.shape or p.dora_magnitude.dtype!=magnitude.dtype
                    or p.dora_magnitude.data_ptr()!=magnitude.data_ptr()
                    or p.dora_magnitude.stride()!=magnitude.stride()
                    or p.dora_magnitude_parameter_name!=names[id(magnitude)]):
                raise ValueError('Source DoRA magnitude differs from original canonical parameter authority')
        return replace(p,lora_a=None,lora_b=None,lora_scale=None,a_parameter_name=None,b_parameter_name=None,
            ia3_scale=None,ia3_parameter_name=None,ia3_source_module=None,
            dora_magnitude=None,dora_magnitude_parameter_name=None,dora_source_module=None,
            frozen_source_module=None,trainable_source_module=source,source_module_parameter_names=ports,
            source_module_logical_rank=rank,frozen_storage_policy=policy,
            lora_dropout_source_module=source if p.lora_dropout_source_module is not None else None)
    layers=tuple(replace(layer,projections=tuple(projection(p)for p in layer.projections))for layer in canonical.layers)
    return replace(canonical,layers=layers,global_projections=tuple(projection(p)for p in canonical.global_projections),
                   frozen_storage_policy=policy)



def source_storage_module_owner(observation,module,policy,*,device,boundary):
    """Select actual source-TT owner only for explicitly reduced frozen roots.

    This changes cold program construction within the same engine, never
    device-owned execution into a per-operation HOST fallback.
    """
    from .dense_trainable_modules import TrainableModuleOwner
    if policy is None or not policy.module_formats(module,observation):
        return TrainableModuleOwner(observation,device=device,boundary=boundary)
    from .native_source_storage_owner import OriginalTTSourceStorageModuleOwner
    return OriginalTTSourceStorageModuleOwner(module,observation,policy,device=device,boundary=boundary)


def experimental_source_storage_candidate(model,config):
    """Cold worker seam only; normal public memory admission remains closed.

    The explicit unqualified candidate does not inherit BF16 program flags.
    Public support requires independent acceptance of this whole profile.
    """
    if getattr(config,'_tt_source_frozen_storage_candidate',False)is not True:return None
    policy=source_frozen_storage_plan(model,memory_mode=getattr(config,'memory_mode','auto'),
        weight_dtype_overrides=getattr(config,'weight_dtype_overrides',None))
    existing=getattr(model,'_tt_source_frozen_storage_plan',None)
    if existing is not None:
        if not isinstance(existing,SourceFrozenStoragePlan)or existing.model is not model:
            raise ValueError('BFP source worker lost its original model storage policy')
        existing.validate()
        if existing.document!=policy.document:raise ValueError('BFP source worker policy changed after admission')
        policy=existing
    return policy if policy.reduced else None


def original_reduced_source_compile_options():
    # Exact original-loader profile: don't borrow unrelated FP32 component
    # overrides. Those are not qualified for original BFP layout propagation.
    return {'enable_const_eval':False,'experimental-enable-dram-space-saving-optimization':True}
