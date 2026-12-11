"""Initial projection/checkpoint partition of the explicit safe TT reference.

The initial reference forward retires the shared normalized input, then
compiles Q/K/V separately from gate/up. Recreate that initial partition's saved
primals with the same narrower programs; later decoders use the shared group.
Select existing native
programs for those represented reduction contexts; never change their math.
"""
from dataclasses import dataclass

CONTRACT = 'original_tt_safe_initial_projection_checkpoint_partition_v3'


def first_reported_partition(selection, layer, context, *, sequence):
    if (selection.reference_attention_family != 'safe_streamed' or context is None
            or not selection.canonical.layers or layer is not selection.canonical.layers[0]):
        return None
    if not context.get('actual_common_normalized_input'):
        raise ValueError('reported partition requires the actual shared normalized input')
    from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
    roles = ('q', 'k', 'v', 'gate', 'up')
    # The first SDK partition retains its reported Q/K/V roots. Backward
    # rematerializes all five A projections together with gate/up BASE only.
    # This common input is established by the selected shared-norm owner.
    checkpoint_columns = sum(layer.projection(role).logical_rank for role in roles)
    checkpoint_columns += sum(layer.projection(role).weight_out_in.shape[0] for role in roles[3:])
    if checkpoint_columns > 262144:
        raise ValueError('initial saved-rank group exceeds the represented compiler fusion width')
    checkpoint_roles = []
    for role in context['bound_phase_changed_roles']:
        projection = layer.projection(role)
        phase = lambda columns: interleaved_matmul_k_phase(rows=selection.batch_size * sequence,
            reduction=projection.weight_out_in.shape[1], columns=columns)
        if phase(context['previous_reference_widths'][role]['rank']) != phase(checkpoint_columns):
            checkpoint_roles.append(role)
    return dict(contract=CONTRACT, layer=layer.index, physical_sequence_length=sequence,
        reported_reference_widths=context['previous_reference_widths'],
        joint_reference_widths=context['previous_reference_widths'],
        parent_shared_reference_widths={member['role']: dict(base=member['reference_base_columns'],
            rank=member['reference_rank_columns']) for member in context['members']},
        phase_changed_roles=list(context['bound_phase_changed_roles']),
        joint_saved_rank_reference_widths={role: checkpoint_columns for role in checkpoint_roles},
        joint_saved_rank_roles=checkpoint_roles,
        joint_common_LHS_logical_columns=checkpoint_columns,
        joint_forward_output_keeps_reported_rank=True,
        saved_rank_reuses_consumed_forward_destination=True,
        local_joint_programs_unchanged=False, noninitial_joint_programs_unchanged=True,
        effective_context_overrides_parent_shared_group=True, tensor_geometry_unchanged=True)


@dataclass(frozen=True)
class _ForwardPrograms:
    profile: object
    reported: object
    joint: object

    def selected(self):
        phase = self.profile.phase
        if phase not in ('reported', 'joint'):
            raise RuntimeError('reported projection lost its owned execution phase')
        return self.reported if phase == 'reported' else self.joint

    def __call__(self, *args, **kwargs):
        return self.selected()(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.selected(), name)


def bind_first_reported_partition(profile, layer, context, original_programs):
    from .dense_projection import DenseProjectionOwner
    selection = profile.selection
    identity = first_reported_partition(selection, layer.layer, context,
        sequence=profile.engine.packed.shape.sequence_length)
    if identity is None:
        return None
    if (profile.phase != 'reported' or layer is not profile.engine.chain.layers[0]
            or not layer.contract.parallel or layer.contract.attention_norm != layer.contract.mlp_norm):
        raise RuntimeError('initial reported partition requires its actual idle first owner')
    owners = dict(layer.projections, **layer.gated_mlp.projections)
    validated = []
    for role in identity['phase_changed_roles']:
        owner = owners[role]
        reported, previous_base, previous_rank = original_programs[role]
        previous = identity['reported_reference_widths'][role]
        parent = identity['parent_shared_reference_widths'][role]
        if (not isinstance(owner, DenseProjectionOwner) or owner.projection is not layer.layer.projection(role)
                or (previous_base, previous_rank) != (previous['base'], previous['rank'])
                or owner.reference_forward_input_group != (parent['base'], parent['rank'])):
            raise ValueError('reported partition lost its actual projection/reference context')
        if owner.pending is not None or owner.generation != 0 or owner.a is not None or owner.b is not None:
            raise RuntimeError('reported partition must bind before parameter refresh')
        joint_program = owner.forward_program
        if (not callable(reported) or not callable(joint_program)
                or isinstance(joint_program, _ForwardPrograms)
                or any(getattr(program, '_tt_lang_operation_entry', None) is None
                       for program in (reported, joint_program))):
            raise ValueError('reported partition requires the existing native operation programs')
        validated.append((role, owner, reported))
    # Validate all owners before installing any dispatch. State and checkpoints
    # retain one stable owner. The initial rematerialized primals use the same
    # partition as their reported forward, rather than a later decoder's group.
    from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
    from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
    planned = []
    for role, owner, reported in validated:
        joint = reported
        if role in identity['joint_saved_rank_roles']:
            width = identity['reported_reference_widths'][role]
            phase = lambda columns: interleaved_matmul_k_phase(rows=owner.tokens,
                reduction=owner.inputs, columns=columns)
            joint = build_tt_lang_native_lora_o_path(tokens=owner.tokens,
                hidden_features=owner.inputs, output_features=owner.outputs,
                logical_rank=owner.logical_rank, scale=owner.projection.lora_scale,
                memory_mode='all_dram', has_bias=owner.projection.bias is not None,
                base_k_tiles_per_phase=phase(width['base']),
                rank_k_tiles_per_phase=phase(width['rank']),
                checkpoint_rank_k_tiles_per_phase=phase(identity['joint_saved_rank_reference_widths'][role]))
        planned.append((owner, _ForwardPrograms(profile, reported, joint)))
    for owner, programs in planned:
        owner.forward_program = programs
    return identity
