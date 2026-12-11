"""Explicit architecture-safe parallel-affine compiled-TT execution policy.

Reported Flash forward and FP32 P@V rematerialization are distinct. Preserve
the actual combined O/down input/rank adjoint geometry and source-first A
gradient. This opt-in owner is NOT public selection, historical reference
election, all-geometry acceptance or a replacement for accepted Qwen owners.
"""
from dataclasses import dataclass

import torch

from .dense_compiled_replay import DenseCompiledReplay


CONTRACT = 'architecture_safe_compiled_tt_parallel_affine_replay'


@dataclass
class ParallelProjectionAdjoint:
    projection: object
    saved: object
    upstream: torch.Tensor
    base: torch.Tensor
    rank: torch.Tensor
    consumed: bool = False

    @torch.no_grad()
    def backward(self, gradient, *, accumulated=None):
        owner, saved = self.projection, self.saved
        if (self.consumed or owner.pending is not saved or saved.generation != owner.generation
                or gradient is not self.upstream or accumulated is not None):
            raise RuntimeError('parallel projection adjoint lost its actual shared upstream/generation')
        # Keep the existing native dB owner and all its saved-rank boundaries.
        # Its isolated dX/dA are not the represented whole-graph fused handoff.
        _, named = owner.backward(gradient)
        named[owner.projection.a_parameter_name] = (saved.source.T @ self.rank).T.contiguous()
        dx = self.rank @ saved.lora_a + self.base
        self.consumed = True
        return dx, named


@torch.no_grad()
def parallel_projection_adjoints(projections, gradient):
    """ONE shared device matmul, with actual derived widths and arrival order.

Host use is a construction/operation-order diagnostic, never TT-byte evidence.
Only the two parallel projections sharing the IDENTICAL upstream are grouped.
Current represented scale is unity; do not infer a non-unity LoRA contract.
"""
    from .dense_projection import DenseProjectionOwner
    from .segmented_resident_engine import _device_data_leaves
    if set(projections) != {'o', 'mlp_down'}:
        raise ValueError('parallel handoff needs exactly the actual O/down projections')
    o, down = projections['o'], projections['mlp_down']
    for owner in (o, down):
        if (not isinstance(owner, DenseProjectionOwner) or owner.pending is None
                or owner.pending.generation != owner.generation or owner.projection.lora_scale != 1.
                or gradient.shape != (owner.tokens, owner.outputs)
                or gradient.dtype != torch.bfloat16 or gradient.device != owner.device):
            raise ValueError('parallel handoff requires current unity-scale BF16 projection operands')
    if o.device != down.device or o.outputs != down.outputs:
        raise ValueError('parallel projections must share their actual output/upstream geometry')
    saved_o, saved_down = o.pending, down.pending
    widths = (o.inputs, down.inputs, down.logical_rank, o.logical_rank)
    weights = torch.cat((o.weight, down.weight, saved_down.lora_b, saved_o.lora_b), dim=1)
    fused = gradient @ weights
    if gradient.device.type == 'xla':
        # Retire the ONE fused result before its actual rank/base consumers.
        fused, = _device_data_leaves((fused,), allow_materialized_aliases=True)
    base_o, base_down, rank_down, rank_o = fused.split(widths, 1)
    return dict(o=ParallelProjectionAdjoint(o, saved_o, gradient, base_o, rank_o),
        mlp_down=ParallelProjectionAdjoint(down, saved_down, gradient, base_down, rank_down))


def bind_parallel_scaled_input_context(layer):
    """Bind actual common-dY source context before any parameter generation.

    Reuse the existing two-owner source grouping and native reference-column
    mechanisms. No concatenated numeric operands, extra device operation, or
    changed all-unity Source232 schedule is introduced.
    """
    from .dense_projection import DenseProjectionOwner
    if not any(p.projection.lora_scale != 1. for p in layer.projections.values()):
        return None
    selected={role:layer.projections[role]for role in('o','mlp_down')}
    if not all(type(value)is DenseProjectionOwner for value in selected.values()):
        # Typed source expressions own their distinct upstream/VJP grammar.
        return None
    from .dense_shared_affine_profile import _scaled_shared_output_gradient_group
    group=_scaled_shared_output_gradient_group(tuple(p.projection for p in selected.values()),
        ('o','mlp_down'),layer.tokens,getattr(layer,'batch_size',1))
    changed=[]
    for member in group['members']:
        owner=selected[member['role']]
        if (owner.projection is not layer.layer.projection(member['role'])
                or owner.pending is not None or owner.generation != 0
                or owner.a is not None or owner.b is not None
                or owner.reference_input_gradient_columns is not None):
            raise RuntimeError('parallel source dY group requires exact initial idle projection owners')
        if (member['isolated_k_phase']!=member['selected_k_phase']
                or member['isolated_rank_gradient_k_phase']!=member['selected_rank_gradient_k_phase']):
            changed.append(member['role'])
    for member in group['members']:
        if member['role']in changed:
            selected[member['role']].bind_input_gradient_group(member['base_gradient_reference_columns'])
    return dict(group=group,bound_phase_changed_roles=changed,
        source_roles=['o','mlp_down'],same_actual_parallel_residual_upstream=True,
        per_role_parameter_names={role:[owner.projection.a_parameter_name,owner.projection.b_parameter_name]
            for role,owner in selected.items()},
        projection_context_only_NOT_a_device_completion_or_alias_proof=True)


class DenseCompiledParallelReplay(DenseCompiledReplay):
    norm_execution_contract = 'recorded_architecture_safe_affine'
    # Capability of this validated semantic owner, independent of checkpoint name.
    completed_forward_norm_sources = True

    def __init__(self, engine):
        from .dense_ordinary_layer import DenseOrdinaryLayer
        from .dense_compiled_affine_norm import DenseCompiledAffineNorm
        from .dense_compiled_attention import DenseCompiledAttention, compiled_split_root_sequence_matches
        from .dense_compiled_padded_attention import compiled_parallel_attention_owner_matches
        from .dense_batch_geometry import compiled_parallel_affine_scale_candidate
        layers = engine.chain.layers
        if (engine.device.type != 'xla' or engine.global_edges is not None
                or engine.dropout_controller is not None or not layers
                or engine.compiled_replay_owner is not None
                or engine._pending_shape is not None or engine._pending_gradients is not None
                or engine.chain._failed or engine.chain._pending):
            raise ValueError('compiled parallel replay requires a healthy idle no-dropout/no-global engine')
        for layer in layers:
            if (type(layer) is not DenseOrdinaryLayer or not layer.contract.parallel or layer.post_norm
                    or layer.contract.attention_norm == layer.contract.mlp_norm
                    or layer.gated_mlp is not None or layer.descriptor.mlp_activation != 'gelu'
                    or layer.mlp_activation_contract is not None
                    or not compiled_split_root_sequence_matches(getattr(layer,'sequence_length',layer.tokens))
                    or layer.tokens != layers[0].tokens
                    or layer.pending is not None or layer.numerical_contract not in (None, CONTRACT)
                    or getattr(layer, 'compiled_replay_owner', None) is not None
                    or layer.residual_dropout or layer.output_dropout or layer.module_causal_bucket is not None
                    or layer.fp32_split_position_contract is not None or layer.eager_attention is not None
                    or set(layer.projections) != {'qkv', 'o', 'mlp_up', 'mlp_down'}
                    or any(type(p.logical_rank) is not int or p.logical_rank <= 0
                        or (p.projection.lora_scale != 1. and
                            (layer.numerical_contract != CONTRACT or not compiled_parallel_affine_scale_candidate(
                                p.projection.lora_scale, getattr(layer, 'batch_size', 1))))
                        or p.pending is not None for p in layer.projections.values())
                    or not compiled_parallel_attention_owner_matches(layer.logical_head_attention)
                    or layer.logical_head_attention.query_geometry.heads != layer.logical_head_attention.kv_geometry.heads
                    or layer.logical_head_attention.loss_forward_contract != 'compiled_tt_split_root_scale'
                    or set(layer.native_norms) != {'input', 'post'}
                    or any(not isinstance(n, DenseCompiledAffineNorm) or n.adjoint_boundary != 'caller'
                        for n in layer.native_norms.values())):
                raise ValueError('compiled parallel replay requires its actual represented affine/ordinary/MHA owners')
        self.scaled_projection_input_contexts={}
        for layer in layers:
            context=bind_parallel_scaled_input_context(layer)
            if context is not None:
                self.scaled_projection_input_contexts[layer.layer.index]=context
        self.engine = engine
        self.input_hidden = self.parameters = self.replay_hidden = self.float_top = None
        self.ready, self.replay_calls = False, 0
        self.adjacent_norm_handoffs, self.branch_arrivals = [], []
        for layer in layers:
            layer.compiled_replay_owner = self

    @torch.no_grad()
    def recompute_hidden(self, hidden):
        if (self.engine._pending_shape is None or self.ready or hidden is not self.input_hidden
                or self.engine.optimizer_state is not self.parameters
                or self.engine.chain._pending or self.engine.chain._failed):
            raise RuntimeError('compiled parallel replay lost its input/optimizer generation')
        try:
            for layer in self.engine.chain.layers:
                layer.logical_head_attention._compiled_parallel_replay_phase = True
            rows = self.engine.packed.trainable_pages.shape[0]
            result = self.engine.chain.forward_hidden(hidden.reshape(-1, hidden.shape[-1]),
                self.engine.optimizer_state[:rows], save_backward=True)
            self.ready, self.replay_calls = True, self.replay_calls + 1
            self.replay_hidden = result.reshape(self.engine._pending_shape)
            return self.replay_hidden
        except BaseException:
            self.engine.chain._failed = True
            self.engine._pending_shape, self.ready = None, False
            raise
        finally:
            for layer in self.engine.chain.layers:
                layer.logical_head_attention._compiled_parallel_replay_phase = False

    @torch.no_grad()
    def backward_layer(self, layer, gradient):
        if (layer.compiled_replay_owner is not self or not self.ready
                or self.engine.optimizer_state is not self.parameters
                or layer.pending is None or layer.pending['generation'] != layer.generation):
            raise RuntimeError('compiled parallel adjoint lost its actual replay/optimizer generation')
        if any(getattr(p,'typed_projection_checkpoint',False)for p in layer.projections.values()):
            # Magnitude ratios give each actual DoRA base/adapter a distinct
            # upstream. The vanilla identical-upstream concatenation is not
            # its mathematics. Reuse the literal typed adjoints in this same
            # layer/replay owner; retain all norm/attention/residual contracts.
            layer.compiled_replay_owner=None
            try:result=layer.backward(gradient)
            finally:layer.compiled_replay_owner=self
            self.branch_arrivals.append(dict(layer=layer.layer.index,
                projection_adjoint='actual_typed_projection_expression',
                original_unity_combined_handoff=False,
                source_typed_ratio_and_base_seed_joins_preserved=True))
            return result
        if any(p.projection.lora_scale != 1. for p in layer.projections.values()):
            from .dense_batch_geometry import compiled_parallel_affine_scale_candidate
            if (layer.numerical_contract != CONTRACT or any(not compiled_parallel_affine_scale_candidate(
                    p.projection.lora_scale, getattr(layer, 'batch_size', 1))
                    for p in layer.projections.values())):
                raise RuntimeError('scaled parallel adjoint lost its explicit source-typed parallel contract')
            # The unity joint matmul cannot represent different unscaled base
            # and BF16-scaled adapter upstreams. Each existing native projection
            # already owns that scale boundary, saved rank, dA/dB and base+rank
            # dX. Reuse it without changing activation/norm/attention/residuals.
            layer.compiled_replay_owner = None
            try:
                result = layer.backward(gradient)
            finally:
                layer.compiled_replay_owner = self
            self.branch_arrivals.append(dict(layer=layer.layer.index,
                projection_adjoint='existing_native_scaled_projection_per_role',
                scales={role: p.projection.lora_scale for role, p in layer.projections.items()},
                original_unity_combined_handoff=False,
                A_gradient_order='(saved.source.T @ scaled_rank).T.contiguous()',
                projection_input_arrival='unscaled_base_dX + scaled_rank_dX',
                actual_shared_upstream=True))
            return result
        handoffs = parallel_projection_adjoints(
            {role: layer.projections[role] for role in ('o', 'mlp_down')}, gradient)
        # Reuse the unchanged ordinary parallel activation/attention/norm and
        # residual adjoints. No decoder autograd or global monkeypatching.
        layer.compiled_replay_owner = None
        try:
            result = layer.backward(gradient, parallel_projection_adjoints=handoffs)
            if not all(h.consumed for h in handoffs.values()):
                raise RuntimeError('compiled parallel adjoint did not consume both shared handoffs')
        finally:
            layer.compiled_replay_owner = self
        self.branch_arrivals.append(dict(layer=layer.layer.index,
            widths=[layer.projections['o'].inputs, layer.projections['mlp_down'].inputs,
                layer.projections['mlp_down'].logical_rank, layer.projections['o'].logical_rank],
            column_order=('o.weight', 'mlp_down.weight', 'mlp_down.lora_b', 'o.lora_b'),
            A_gradient_order='(saved.source.T @ joint_rank).T.contiguous()',
            projection_input_arrival='rank_dX + base_dX', actual_shared_upstream=True))
        return result

    def provenance(self):
        layers = self.engine.chain.layers
        ranks = sorted({p.logical_rank for layer in layers for p in layer.projections.values()})
        scales = sorted({p.projection.lora_scale for layer in layers for p in layer.projections.values()})
        typed=any(getattr(p,'typed_projection_checkpoint',False)for layer in layers for p in layer.projections.values())
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            norm_execution_contract=self.norm_execution_contract, replay_calls=self.replay_calls,
            forward_norm_sources='forward_local_identical_input_completed_words',
            both_norm_expressions_checkpoints_and_completion_seams_retained=True,
            mutable_norm_destinations_never_aliased=True,
            branch_backward_calls=self.branch_arrivals, one_optimizer_authority=True,
            actual_block_semantic='parallel_pre_norm_affine_ordinary_fused_QKV_MHA',
            reported_Flash_logits_own_loss=True, rematerialized_attention='FP32 P @ FP32 V -> BF16',
            original_O_down_combined_projection_adjoint=scales == [1.]and not typed, source_first_A_gradient=True,
            actual_typed_projection_expression=typed,
            **(dict(nonunity_projection_adjoint='existing_native_scaled_projection_per_role')
                if scales != [1.] else {}),
            remaining_unconsumed_float_handoff=self.float_top is not None,
            parallel_final_norm_carries_FP32_handoff=False,
            default_public_selected=getattr(self.engine, 'numerical_contract', None) == CONTRACT,
            canonical_reference_elected=False,
            numerical_accepted=False, full_lifecycle_accepted=False, whole_family_accepted=False,
            represented_geometry=dict(batch=getattr(layers[0],'batch_size',1),
                sequence=getattr(layers[0],'sequence_length',layers[0].tokens),
                rank=ranks[0] if len(ranks) == 1 else ranks,
                scale=scales[0] if len(scales) == 1 else scales,
                head_dimension=self.engine.chain.layers[0].logical_head_attention.query_geometry.logical_dimension,
                head_dimensions=[layer.logical_head_attention.query_geometry.logical_dimension
                                 for layer in self.engine.chain.layers]))
