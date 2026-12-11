"""Actual source norm roster on promoted geometry, never a frozen substitute."""
import math
import torch
from .dense_source_modules import active_source_module,source_layer_norm


def _metadata(value):
    return (tuple(value.shape),value.dtype,tuple(value.stride()),value.storage_offset(),value.untyped_storage()._cdata)


def promoted_norm_source_profile(model,canonical):
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    actual=dict(getattr(canonical,'source_norm_modules',()))
    roster=getattr(canonical,'trainable_roster',None)
    names={}if roster is None else{id(item.value):item.name for item in roster.parameters}
    discovery=getattr(canonical,'geometry_discovery_model',None)
    geometry=(discovery if discovery is not None else model)
    rows=[]
    norms=[canonical.final_norm]+[norm for layer in canonical.layers for norm in(layer.input_norm,layer.post_norm)]
    for norm in norms:
        if norm is None or norm.weight is None or not math.isfinite(norm.epsilon)or norm.epsilon<=0:
            raise ValueError('Promoted norm requires its actual affine source geometry')
        selected=active_source_module(model.get_submodule(norm.path))
        source=actual.get(norm.path,selected.module)
        if norm.path in actual:
            if (roster is None or source_layer_norm(source)is None
                    or source.normalized_shape!=(norm.weight.numel(),)
                    or source.eps!=norm.epsilon
                    or model is not discovery and selected.module is not source):
                raise ValueError('Promoted trainable norm lost its actual original source callable/roster')
            parameters=dict(source.named_parameters(recurse=False))
            owned={local:names.get(id(value))for local,value in parameters.items()if value.requires_grad}
            if not owned or any(name is None for name in owned.values()):
                raise ValueError('Promoted trainable norm is absent from the actual canonical optimizer roster')
            if any(_metadata(getattr(norm,local))!=_metadata(value)for local,value in parameters.items()):
                raise ValueError('Promoted norm metadata no longer aliases actual source parameter precision/layout')
            rows.append(dict(path=norm.path,parameter_names=owned,
                affine_dtypes={name:str(value.dtype)for name,value in parameters.items()},
                width=norm.weight.numel(),source_callable='UNCHANGED_ACTIVE_NN_LAYERNORM',
                owner='actual_source_joint_norm_identity_autograd_v1',
                numerical_or_physical_acceptance=False))
        elif (type(source)not in(torch.nn.LayerNorm,StableLayerNorm)
                or getattr(source.forward,'__func__',None)not in(torch.nn.LayerNorm.forward,StableLayerNorm.forward)
                or any(value.requires_grad for value in source.parameters(recurse=False))
                or norm.bias is None):
            raise ValueError('Promoted frozen affine requires its unchanged standard/stable source; trainables need actual roster ownership')
    return geometry,tuple(rows)


def add_source_norm_resource_reserve(memory,rows,sequences,*,batch_size):
    if not rows:return memory
    # Conservative additional overlap, no credit for dropping old checkpoints.
    # Actual source/compiled allocator audit remains the capacity authority.
    by_sequence={}
    for sequence in sequences:
        tokens=batch_size*sequence
        by_sequence[sequence]=sum(4*4*tokens*row['width']+8*((tokens+31)//32*32)*4
            +8*((row['width']+31)//32*32)*4 for row in rows)
    extra=max(by_sequence.values())
    return dict(memory,source_trainable_norm_roster=rows,
        source_trainable_norm_workspace=dict(contract='SOURCE_HIGHLEVEL_NORM_CONSERVATIVE_EXTRA_OVERLAP_V1',
            per_bucket=by_sequence,additional_bytes=extra,actual_allocator_peak_proven=False,
            old_frozen_checkpoint_credit_taken=False),estimated_device_bytes=memory['estimated_device_bytes']+extra)
