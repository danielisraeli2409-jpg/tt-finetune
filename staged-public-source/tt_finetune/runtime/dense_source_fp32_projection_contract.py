"""Witness actual F32 PEFT roots before reusing the same whole-source VJP.

No new numerical algorithm, dtype conversion, admission or training engine.
The baseline ordinary-LoRA collector retains its exact old call.
"""
import torch

def source_projection_contract(model,canonical):
    actual=dict(model.named_parameters())
    logical=canonical.logical_state()
    if set(logical)!={name for name,value in actual.items()if value.requires_grad}:
        raise ValueError("F32 source composition must represent every actual trainable Parameter")
    magnitudes=[]
    for projection in canonical.projections:
        source=model.get_submodule(projection.path)
        active=getattr(source,"active_adapter",None)
        if isinstance(active,(tuple,list)):
            if len(active)!=1:raise ValueError("F32 source needs one actual active adapter")
            active=active[0]
        active="default" if active is None else active
        dora=bool(getattr(source,"use_dora",{}).get(active,False))
        value=None
        if dora:
            if (not hasattr(source,"lora_magnitude_vector")
                    or active not in source.lora_magnitude_vector):
                raise ValueError("Source DoRA is missing its actual magnitude module")
            value=source.lora_magnitude_vector[active].weight
            name=projection.dora_magnitude_parameter_name
            stored=projection.dora_magnitude
            if (projection.dora_source_module is not source or actual.get(name)is not value
                    or not value.requires_grad or value.dtype!=torch.float32
                    or stored is None or value.shape!=stored.shape or value.stride()!=stored.stride()
                    or value.device!=stored.device
                    or value.untyped_storage()._cdata!=stored.untyped_storage()._cdata
                    or value.storage_offset()!=stored.storage_offset()):
                raise ValueError("F32 source DoRA magnitude lost its actual source Parameter/packed root")
            magnitudes.append(dict(path=projection.path,parameter=name,shape=list(value.shape),
                dtype=str(value.dtype),source_module_type=type(source).__module__+"."+type(source).__qualname__))
        elif any(item is not None for item in(projection.dora_source_module,
                projection.dora_magnitude,projection.dora_magnitude_parameter_name)):
            raise ValueError("F32 canonical DoRA port has no actual active source module")
    if len({row["parameter"]for row in magnitudes})!=len(magnitudes):
        raise ValueError("Shared DoRA magnitude needs its original cross-module gradient arrival contract")
    return dict(contract="ACTUAL_SOURCE_FLOAT32_PROJECTION_PARAMETER_ROSTER_V1",
        source_parameter_order=list(canonical.parameter_order),dora_magnitudes=magnitudes,
        all_trainable_source_roots_represented=True,
        projection_math="UNCHANGED_ACTUAL_SOURCE_MODULE_AND_AUTOGRAD_VJP",
        source_dtype="torch.float32",numerical_or_physical_acceptance=False)

def collect_source_projection_state(model,precision):
    from .dense_state import collect_dense_state,_active_adapter
    has_dora=any(bool(getattr(module,"use_dora",{}).get(_active_adapter(module),False))
        for module in model.modules()if hasattr(module,"use_dora"))
    options=dict(allow_projection_expressions=True)if has_dora else{}
    canonical=collect_dense_state(model,experimental_source_precision=precision,**options)
    return canonical,source_projection_contract(model,canonical)
