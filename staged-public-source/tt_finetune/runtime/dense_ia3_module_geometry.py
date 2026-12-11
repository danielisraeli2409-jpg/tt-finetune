"""Actual IA3 scales and optional module roots in the same typed engine.

Only roster, resource and transport metadata lives here. Existing source
projection/module/optimizer owners remain the numerical authorities.
"""
from collections import Counter
from dataclasses import replace

import torch


def known_ia3_scale_ids(module):
    """Exactly the selected source FP32 matrix scale, never other trainables."""
    if not hasattr(module, 'ia3_l'):
        return set()
    from .packed_state import _active_adapter
    adapter = _active_adapter(module)
    if adapter not in module.ia3_l:
        return set()
    base = module.get_base_layer() if hasattr(module, 'get_base_layer') else module.base_layer
    scale = module.ia3_l[adapter]
    expected = (1, module.in_features) if module.is_feedforward else (module.out_features, 1)
    if (not isinstance(scale, torch.nn.Parameter) or not scale.requires_grad or
            scale.dtype != torch.float32 or tuple(scale.shape) != expected or
            scale.device != base.weight.device):
        return set()
    return {id(scale)}


def ia3_scale_names(canonical):
    values = canonical.logical_state()
    roster = getattr(canonical, 'trainable_roster', None)
    by_identity = {} if roster is None else {id(item.value): item.name for item in roster.parameters}
    names = set()
    for projection in canonical.projections:
        if projection.lora_a is not None or projection.lora_b is not None:
            raise ValueError('IA3 geometry cannot invent or merge LoRA factors')
        source = projection.ia3_source_module or projection.trainable_source_module
        if source is None or not hasattr(source, 'ia3_l'):
            continue
        if hasattr(source, 'lora_A'):
            raise ValueError('IA3 geometry cannot include another adapter family')
        identities = known_ia3_scale_ids(source)
        if not identities:
            raise ValueError('IA3 geometry requires the actual selected FP32 matrix scale')
        local = dict(source.named_parameters())
        ports = dict(projection.source_module_parameter_names)
        for local_name, parameter in local.items():
            if id(parameter) not in identities:
                continue
            name = projection.ia3_parameter_name or by_identity.get(id(parameter)) or ports.get(local_name)
            if name not in values or values[name].shape != parameter.shape or values[name].dtype != torch.float32:
                raise ValueError('IA3 geometry lost its real source scale name, shape or precision')
            names.add(name)
    if not names:
        raise ValueError('Typed IA3 geometry needs its actual scale/frozen projection topology')
    return frozenset(names)


def dense_ia3_typed_geometry(canonical):
    from .execution_planner import TypedTrainableGeometry, ProjectionGeometry
    names = ia3_scale_names(canonical)
    values = canonical.logical_state()
    if tuple(values) != tuple(canonical.parameter_order):
        raise ValueError('Typed IA3 resource planning requires original source parameter order')
    typed = tuple(TypedTrainableGeometry(name, tuple(values[name].shape), str(values[name].dtype),
                  'ia3_scale' if name in names else 'module_parameter') for name in canonical.parameter_order)
    counts = Counter((p.role, p.weight_out_in.shape[1], p.weight_out_in.shape[0]) for p in canonical.projections)
    targets = tuple(ProjectionGeometry(*key, count) for key, count in sorted(counts.items()))
    return typed, targets


def bind_ia3_module_packed_roles(packed, canonical):
    """Keep real source roles in existing physical state, without tensor copies."""
    if not any(p.ia3_source_module is not None or
               (p.trainable_source_module is not None and hasattr(p.trainable_source_module, 'ia3_l'))
               for p in canonical.projections):
        return packed
    from .dense_packed_state import DenseVectorStateRegion
    names = ia3_scale_names(canonical)
    values = canonical.logical_state()

    def lane_roles(lane):
        regions = []
        for region in lane.regions:
            name = region.parameter_name
            if name not in names:
                regions.append(region);continue
            metadata = vars(region).copy()
            metadata.pop('parameter_shape', None);metadata.pop('semantic_role', None)
            regions.append(DenseVectorStateRegion(**metadata, parameter_shape=tuple(values[name].shape),
                semantic_role='ia3_scale' if name in names else 'module_parameter'))
        return replace(lane, regions=tuple(regions))
    if getattr(packed, 'abi_version', None) == 'plural_typed_matrix_parameters_v1':
        return replace(packed, typed_lanes=replace(packed.typed_lanes,
            lanes=tuple(lane_roles(lane) for lane in packed.typed_lanes.lanes)))
    return lane_roles(packed)
