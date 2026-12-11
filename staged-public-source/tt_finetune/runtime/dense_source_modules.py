"""Resolve actual source module selection without copying or casting state.

PEFT ModulesToSaveWrapper is a real active-callable selector. Only that known
selection protocol can be unwrapped. Custom wrappers/forwards/hooks never lose
their executable behavior to a structural guess. This is not Native admission.
"""
from dataclasses import dataclass

from torch import nn


@dataclass(frozen=True)
class ActiveSourceModule:
    module: object
    active_adapter: str | None = None
    wrapper: object | None = None

    def parameter_names(self, roster):
        names={id(item.value):item.name for item in roster.parameters}
        result={}
        for local,value in self.module.named_parameters():
            if value.requires_grad:
                if id(value)not in names:
                    raise ValueError('Active source module parameter is absent from the actual global roster')
                result[local]=names[id(value)]
        return result


def active_source_module(module):
    """Return only the actual enabled single ModulesToSave selection.

    The selected object/Parameters are the originals. The inactive original
    module and other adapter copies are never used as trainable substitutes.
    """
    from peft.utils.other import ModulesToSaveWrapper
    if not isinstance(module,ModulesToSaveWrapper):return ActiveSourceModule(module)
    if (type(module)is not ModulesToSaveWrapper or 'forward'in module.__dict__
            or module._forward_hooks or module._forward_pre_hooks):
        raise ValueError('Custom module-wrapper execution must preserve its own actual callable')
    active=tuple(module.active_adapters)
    if (module.disable_adapters or len(active)!=1 or active[0]not in module.modules_to_save
            or active[0]not in module._adapters):
        raise ValueError('Source module wrapper requires its actual enabled single active adapter')
    selected=module.modules_to_save[active[0]]
    identities={id(value)for value in selected.parameters()}
    if any(value.requires_grad and id(value)not in identities for value in module.parameters()):
        raise ValueError('Inactive module-copy trainables cannot be silently discarded')
    return ActiveSourceModule(selected,active[0],module)


def source_layer_norm(module):
    """Known high-level norm with the same callable as the qualified owner."""
    result=active_source_module(module)
    source=result.module
    if type(source)is not nn.LayerNorm:return None
    if ('forward'in source.__dict__ or source._forward_hooks or source._forward_pre_hooks
            or getattr(source.forward,'__func__',None)is not nn.LayerNorm.forward):
        raise ValueError('Modified LayerNorm must preserve its actual source callable')
    return result


def canonical_norm_paths(canonical):
    paths=[]
    for layer in canonical.layers:
        for norm in (layer.input_norm,layer.post_norm,layer.query_norm,layer.key_norm,
                     *(value for _,value in layer.block_norms)):
            if norm is not None and norm.path not in paths:paths.append(norm.path)
    if canonical.final_norm is not None and canonical.final_norm.path not in paths:
        paths.append(canonical.final_norm.path)
    return tuple(paths)


def mapping_norm_paths(mapping):
    paths=[]
    for layer in mapping.layers:
        for path in (layer.input_norm_path,layer.post_attention_norm_path,
                     layer.query_norm_path,layer.key_norm_path,
                     *(path for _,path in layer.block_norm_paths)):
            if path is not None and path not in paths:paths.append(path)
    if mapping.final_norm_path is not None and mapping.final_norm_path not in paths:
        paths.append(mapping.final_norm_path)
    return tuple(paths)


def source_module_norm_owners(layer):
    """Visit shared owners once, including per-head position/norm composition."""
    values=list(getattr(layer,'native_norms',{}).values())
    attention=getattr(layer,'logical_head_attention',None)
    for role in('query_position','key_position'):
        position=getattr(attention,role,None)
        value=getattr(position,'norm',None)
        if value is not None:values.append(value)
    return tuple({id(value):value for value in values
        if getattr(value,'owns_source_module_parameters',False)}.values())
