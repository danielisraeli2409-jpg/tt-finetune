"""Source-observed state-lane metadata; no optimizer work or device reads."""
from copy import deepcopy

import torch


def optimizer_metadata(executor):
    return dict(format='tt_finetune_resident_adamw_v1',
        semantic_fingerprint=executor.plan.architecture.semantic_fingerprint,
        rank=executor.plan.rank,batch_size=executor.plan.batch_size,
        sequence_length=executor.plan.sequence_length,
        physical_plan_fingerprint=executor.physical_plan_fingerprint)


def source_state_layout(executor):
    packed=executor.packed;state=executor.engine.optimizer_state
    metadata=optimizer_metadata(executor)
    if packed.abi_version=='plural_typed_matrix_parameters_v1':
        packed.validate_lanes(state,planes=3)
        return dict(source_typed_optimizer_lanes=packed.terminal_layout().document(),
            optimizer_metadata=metadata,
            source_state_precision_contract='ORIGINAL_DISTINCT_PARAMETER_PRECISION_LANES_V1')

    return packed_state_layout(packed, shape=state.shape, dtype=state.dtype,
                               itemsize=state.element_size(), metadata=metadata)


def packed_state_layout(packed, *, shape, dtype, itemsize, metadata):
    """The existing singular checkpoint layout, obtained from packed owners."""
    return dict(physical_optimizer_shape=list(shape), state_dtype=str(dtype),
        state_itemsize=itemsize, state_data_type_enum={torch.bfloat16:2,torch.float32:0}[dtype],
        state_tile_page_bytes=1024*itemsize, regions=[vars(region) for region in packed.regions],
        optimizer_metadata=metadata)


def typed_resume_identity(layout,resume_identity):
    """Pin restored Source initializers to real plural checkpoint metadata.

    Existing checkpoint identity and initial_optimizer_step remain authority;
    C++ never injects replacement model state or converts precision lanes.
    """
    result=deepcopy(resume_identity)
    if 'source_typed_optimizer_lanes'not in layout:return result
    from .dense_mixed_lane_update import MixedLaneTerminalLayout
    manifest=MixedLaneTerminalLayout.from_document(layout['source_typed_optimizer_lanes']).document()
    expected=dict(schema=manifest['schema'],source_identity=manifest['source_identity'],
        terminal_layout_sha256=manifest['sha256'])
    if (not isinstance(result,dict)or not isinstance(result.get('checkpoint'),dict)
            or result.get('typed_optimizer_layout',expected)!=expected):
        raise ValueError('Typed resume requires its exact original checkpoint and source lane layout identity')
    result['typed_optimizer_layout']=expected
    return result
