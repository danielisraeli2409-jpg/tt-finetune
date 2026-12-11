"""Explicit centered-caller compiler ancestry, not model-name admission.

This identifies a normalization execution choice, not complete training
equivalence. AUTO/CPU and the established typed/canonical owner stay unchanged.
"""
import torch

TYPED_CONTRACT = 'actual_centered_fp32_graph_manual_input_adjoint_v1'
LITERAL_CONTRACT = 'original_tt_centered_literal_source_gamma_ancestry_v1'


def centered_norm_checkpoint_identity(canonical, *, contract, sequence_buckets):
    from .dense_centered_parallel_layer import is_centered_parallel_state
    from .dense_native_layer_norm import validate_native_norm_state
    if (contract != LITERAL_CONTRACT or not is_centered_parallel_state(canonical)
            or canonical.global_projections or not isinstance(sequence_buckets, tuple)
            or not sequence_buckets or tuple(sorted(set(sequence_buckets))) != sequence_buckets
            or any(type(rows) is not int or rows <= 0 or rows % 32 for rows in sequence_buckets)
            or canonical.architecture.hidden_size % 32):
        raise ValueError('literal centered contract needs actual complete tiled parallel caller geometry')
    callers = []
    for norm in (canonical.final_norm, *(layer.input_norm for layer in canonical.layers)):
        caller = validate_native_norm_state(norm, hidden_width=canonical.architecture.hidden_size)
        weight = norm.weight
        if (weight.device.type != 'cpu' or weight.dtype != torch.bfloat16 or weight.requires_grad):
            raise ValueError('literal centered contract needs unchanged raw frozen CPU BF16 gamma')
        callers.append(dict(path=norm.path, caller_sha256=caller.sha256))
    return dict(contract=contract, physical_sequence_buckets=list(sequence_buckets),
        norm_callers=callers, physical_hidden_width=canonical.architecture.hidden_size,
        source_cast='literal_recorded_device_operation',
        frozen_gamma='raw_BF16_device_leaf_then_recorded_device_cast',
        forward_boundary='existing_layer_or_final_norm_checkpoint',
        backward_boundary='existing_consumer_matrix',
        scope='configured_normalization_choice_NOT_whole_training_acceptance')


def select_centered_norm_contract(canonical, *, requested_family, sequence_buckets, device,
                                  batch_size, other_numerical_contract=None, dropout_controller=None):
    from .dense_centered_parallel_layer import is_centered_parallel_state
    if (requested_family != 'original_tt' or torch.device(device).type != 'xla'
            or not is_centered_parallel_state(canonical)):
        return None
    from .dense_batch_geometry import compiled_centered_batch_candidate
    from .dense_two_axis_centered_attention import configured_memory_policy,CANDIDATE_POLICY
    if (not compiled_centered_batch_candidate(canonical,batch_size)
            or batch_size!=1 and configured_memory_policy()!=CANDIDATE_POLICY
            or other_numerical_contract is not None or dropout_controller is not None):
        raise ValueError('literal centered contract cannot replace another batch/numerical/dropout owner')
    centered_norm_checkpoint_identity(canonical, contract=LITERAL_CONTRACT, sequence_buckets=sequence_buckets)
    return LITERAL_CONTRACT
