"""Distinct branch-output-normalized gated decoder owner (experimental).

Actual block and flat Q/K consumer observations are required. No norm moves
across a residual or a head reshape. Reuses projection/attention/SwiGLU owners;
existing qualified Qwen and LayerNorm block paths are unchanged.
"""
from dataclasses import replace

import torch

from .dense_attention_semantics import observe_attention_execution_contract
from .dense_branch_norm_observation import observe_dense_branch_norm_block_contract
from .dense_flat_qk_norm import observe_mapped_flat_qk_norm
from .dense_gated_mlp import DenseGatedMLP
from .dense_head_attention import DenseLogicalHeadAttention, observed_streamed_statistics_precision
from .dense_native_layer_norm import build_native_norm, validate_native_norm_state
from .dense_ordinary_layer import _AttentionContext
from .dense_projection import DenseDestinations, DenseProjectionOwner, release_attention_boundary_scratch


class DenseBranchNormLayer:
    @classmethod
    def from_model(cls, model, canonical, *, layer, tokens, device, cosine, sine,
            namespace=0, shared_frozen_from=None, dropout_controller=None, numerical_contract=None, batch_size=1, **kwargs):
        descriptor, mapping = canonical.architecture.for_layer(layer), canonical.mapping.layers[layer]
        if (descriptor.block_norm_placement != 'branch_post_norm' or descriptor.norm_kind != 'rms_norm'
                or descriptor.attention_qk_norm != 'rms_norm' or descriptor.mlp_kind != 'swiglu'
                or descriptor.mlp_activation != 'silu' or descriptor.gate_up_layout != 'separate'
                or {p.role for p in canonical.layers[layer].projections} != {'q','k','v','o','gate','up','down'}
                or descriptor.moe is not None
                or descriptor.local_attention_layers or descriptor.attention_window is not None
                or dropout_controller is not None or any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules())):
            raise NotImplementedError('branch-output norm requires its represented separate gated/flat-QK/no-dropout semantics')
        block = observe_dense_branch_norm_block_contract(model, mapping, hidden_features=descriptor.hidden_size)
        from .dense_separate_swiglu_observation import observe_separate_swiglu
        swiglu = observe_separate_swiglu(model, mapping)
        qk = observe_mapped_flat_qk_norm(model, mapping, descriptor)
        attention = model.get_submodule(mapping.attention_path)
        contract = observe_attention_execution_contract(attention,
            projection_attributes={role: mapping.projection(role).path.removeprefix(mapping.attention_path + '.')
                for role in ('q', 'k', 'v')}, query_heads=descriptor.attention_heads, kv_heads=descriptor.kv_heads,
            head_dimension=descriptor.head_dimension, hidden_dimension=descriptor.hidden_size,
            rotary_dimension=descriptor.rope.rotary_dimension, flat_qk_norm_observation=qk)
        contract.requires_streamed_sdpa()
        fp32 = None
        if cosine is not None and cosine.dtype == torch.float32:
            from .dense_fp32_split_position import observe_fp32_split_position
            fp32 = observe_fp32_split_position(attention, head_dimension=descriptor.head_dimension,
                rotary_dimension=descriptor.rope.rotary_dimension)
        return cls(canonical, layer=layer, tokens=tokens, device=device, namespace=namespace,
            block=block, qk=qk, attention_contract=contract, cosine=cosine, sine=sine,
            fp32_position=fp32, shared_frozen_from=shared_frozen_from, swiglu=swiglu,
            numerical_contract=numerical_contract,batch_size=batch_size)

    def __init__(self, canonical, *, layer, tokens, device, namespace, block, qk, attention_contract,
            cosine, sine, fp32_position, shared_frozen_from, swiglu, numerical_contract=None,batch_size=1):
        from .dense_batch_geometry import compiled_branch_batch_candidate
        from .dense_two_axis_resident_replay_attention import configured_resident_replay_memory_policy,CANDIDATE_POLICY
        if (not compiled_branch_batch_candidate(canonical,batch_size) or (batch_size != 1 and (
                numerical_contract not in ('original_compiled_tt_branch_replay',
                    'original_tt_safe_streamed_branch_reported_checkpoints_v1')
                or configured_resident_replay_memory_policy()!=CANDIDATE_POLICY))):
            raise ValueError('branch batch requires its represented typed bounded original replay owner')
        if numerical_contract not in (None, 'original_compiled_tt_branch_replay',
                'original_tt_safe_streamed_branch_reported_checkpoints_v1'):
            raise ValueError('unknown branch layer numerical contract')
        if numerical_contract is not None and torch.device(device).type != 'xla':
            raise ValueError('compiled branch numerical contract requires actual native device')
        self.descriptor, self.layer = canonical.architecture.for_layer(layer), canonical.layers[layer]
        self.batch_size,self.sequence_length=batch_size,tokens
        self.projection_outer_result_reshape = numerical_contract is not None and batch_size > 1
        tokens=batch_size*tokens
        self.device, self.tokens = torch.device(device), tokens
        self.contract, self.flat_qk_norm_observation = block, qk
        self.swiglu_observation = swiglu
        self.attention_execution_contract = attention_contract
        self.fp32_split_position_contract = fp32_position
        if (type(tokens) is not int or tokens <= 0 or tokens % 32
                or shared_frozen_from is not None and (
                    not isinstance(shared_frozen_from, DenseBranchNormLayer) or shared_frozen_from.layer is not self.layer
                    or shared_frozen_from.device != self.device or shared_frozen_from.contract != block
                    or shared_frozen_from.flat_qk_norm_observation != qk)):
            raise ValueError('branch-output norm requires explicit physical bucket/shared canonical authority')
        self.destinations = DenseDestinations(self.device, namespace=namespace)
        qkv = tuple(self.layer.projection(role) for role in ('q', 'k', 'v'))
        if (len({p.logical_rank for p in qkv}) != 1 or len({p.lora_scale for p in qkv}) != 1
                or len({p.bias is not None for p in qkv}) != 1):
            raise ValueError('branch flat-QKV mixed rank/scale/bias needs an explicit projection contract')
        from tt_finetune.kernels.interleaved_matmul_contract import shared_lhs_projection_widths
        widths = shared_lhs_projection_widths(output_features=tuple(p.weight_out_in.shape[0] for p in qkv),
            logical_rank=qkv[0].logical_rank, scale=qkv[0].lora_scale, base_has_bias=qkv[0].bias is not None,
            outer_result_reshape=self.projection_outer_result_reshape)
        groups = {p.role: dict(reference_base_width=w[0], reference_rank_width=w[1])
            for p, w in zip(qkv, widths, strict=True)}
        self.projections = {p.role: DenseProjectionOwner(p, tokens=tokens, device=device, destinations=self.destinations,
            shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.projections[p.role],
            **groups.get(p.role, {})) for p in self.layer.projections if p.role in ('q', 'k', 'v', 'o')}
        self.gated_mlp = DenseGatedMLP(canonical, layer=layer, tokens=tokens, device=device,
            namespace=namespace, destinations=self.destinations,
            shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.gated_mlp,
            outer_result_reshape=self.projection_outer_result_reshape)
        self.native_norms = {}
        for slot, norm, width in (
                ('input', self.layer.input_norm, self.descriptor.hidden_size),
                ('post', self.layer.post_norm, self.descriptor.hidden_size),
                ('q', self.layer.query_norm, self.descriptor.attention_heads * self.descriptor.head_dimension),
                ('k', self.layer.key_norm, self.descriptor.kv_heads * self.descriptor.head_dimension)):
            if norm is None:
                raise ValueError('branch-output/flat-QK norm is missing its actual state')
            validate_native_norm_state(norm, hidden_width=width)
            norm_selection = (dict(execution_contract='recorded_caller_checkpoints', adjoint_boundary='caller')
                if numerical_contract is not None else {})
            if batch_size != 1 and numerical_contract is not None:
                norm_selection['caller_batch_size'] = batch_size
            self.native_norms[slot] = build_native_norm(norm, rows=tokens, device=device,
                destinations=self.destinations, prefix='branch_norm.' + slot, **norm_selection)
        if (self.layer.query_norm.native_caller != qk.query_caller or self.layer.key_norm.native_caller != qk.key_caller):
            raise ValueError('flat-QK consumer and canonical norm callers differ')
        attention_owner = DenseLogicalHeadAttention
        if numerical_contract is not None:
            from functools import partial
            from .dense_two_axis_resident_replay_attention import build_compiled_replay_attention
            attention_owner = partial(build_compiled_replay_attention,numerical_contract=numerical_contract)
        self.logical_head_attention = attention_owner(query_heads=self.descriptor.attention_heads,
            kv_heads=self.descriptor.kv_heads, logical_dimension=self.descriptor.head_dimension,
            tokens=self.sequence_length, scale=attention_contract.score_scale, cosine=cosine, sine=sine,
            **(dict(batch_size=batch_size) if batch_size != 1 else {}),
            device=device, destinations=self.destinations, execution_contract=attention_contract,
            statistics_precision=(observed_streamed_statistics_precision(attention_contract)
                if self.device.type == 'xla' else 'sdk'), fp32_split_contract=fp32_position)
        self.generation, self.pending = 0, None

    def refresh(self, current_logical_parameters):
        if self.pending is not None:
            raise RuntimeError('consume branch-output norm backward before refreshing trainables')
        for projection in self.projections.values():
            projection.refresh(current_logical_parameters)
        self.gated_mlp.refresh(current_logical_parameters)
        self.generation += 1

    def _add(self, left, right, name):
        if self.device.type == 'cpu':
            return left + right
        from tt_finetune.kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
        return build_tt_lang_exact_residual_add(rows=self.tokens, columns=self.descriptor.hidden_size)(
            left, right, self.destinations.buffer('branch_residual.' + name, left.shape))

    def _pair(self, tree, values, name):
        # Typed block contract validated the exact two-child add and its order.
        return self._add(values[tree[1]], values[tree[2]], name)

    @torch.no_grad()
    def forward(self, hidden, *, save_backward=True):
        if self.pending is not None or self.generation == 0:
            raise RuntimeError('branch-output norm layer needs an idle lifetime and current parameters')
        if (hidden.shape != (self.tokens, self.descriptor.hidden_size)
                or hidden.dtype != torch.bfloat16 or hidden.device != self.device):
            raise ValueError('branch-output norm hidden differs from its actual physical geometry')
        saved = {}
        def norm(slot, value):
            result, saved[slot] = self.native_norms[slot].forward(value)
            return result
        q = norm('q', self.projections['q'].forward(hidden))
        k = norm('k', self.projections['k'].forward(hidden))
        v = self.projections['v'].forward(hidden)
        d = self.descriptor
        context = _AttentionContext()
        context.training = save_backward
        head = self.logical_head_attention.forward(context,
            q.reshape(self.batch_size, self.sequence_length, d.attention_heads, d.head_dimension),
            k.reshape(self.batch_size, self.sequence_length, d.kv_heads, d.head_dimension),
            v.reshape(self.batch_size, self.sequence_length, d.kv_heads, d.head_dimension).transpose(1, 2), self.attention_execution_contract.score_scale)
        attention = norm(self.contract.attention_output_norm,
            self.projections['o'].forward(head.transpose(1, 2).reshape(self.tokens, -1)))
        first = self._pair(self.contract.attention_residual_tree,
            {('input',): hidden, ('norm', self.contract.attention_output_norm, ('attention',)): attention}, 'attention')
        mlp = norm(self.contract.mlp_output_norm, self.gated_mlp.forward(first, save_backward=save_backward))
        output = self._pair(self.contract.output_tree,
            {self.contract.attention_residual_tree: first, ('norm', self.contract.mlp_output_norm, ('mlp',)): mlp}, 'mlp')
        if save_backward:
            self.pending = dict(norms=saved, attention=context, generation=self.generation)
        else:
            for owner in self.projections.values():
                owner.pending = None
        return output

    @torch.no_grad()
    def backward(self, gradient):
        replay = getattr(self, 'compiled_replay_owner', None)
        if replay is not None:
            return replay.backward_layer(self, gradient)
        saved = self.pending
        if saved is None or saved['generation'] != self.generation:
            raise RuntimeError('branch-output norm backward needs its unchanged saved forward')
        if (gradient.shape != (self.tokens, self.descriptor.hidden_size)
                or gradient.dtype != torch.bfloat16 or gradient.device != self.device):
            raise ValueError('branch-output norm gradient differs from its physical geometry')
        def norm(slot, value):
            return self.native_norms[slot].backward(saved['norms'][slot], value)
        mlp_dx, named = self.gated_mlp.backward(norm(self.contract.mlp_output_norm, gradient))
        # The raw sequential hidden has residual + MLP consumers. Join exactly
        # once BEFORE differentiating the attention-output norm/projections.
        joined = self._add(gradient, mlp_dx, 'backward_mlp_join')
        head_gradient, values = self.projections['o'].backward(norm(self.contract.attention_output_norm, joined))
        named.update(values)
        d = self.descriptor
        dq, dk, dv = self.logical_head_attention.backward(saved['attention'],
            head_gradient.reshape(self.batch_size, self.sequence_length, d.attention_heads, d.head_dimension).transpose(1, 2))
        dq, dk = norm('q', dq.reshape(self.tokens, -1)), norm('k', dk.reshape(self.tokens, -1))
        attention_dx = None
        for role, value in (('v', dv.transpose(1, 2).reshape(self.tokens, -1)), ('k', dk), ('q', dq)):
            attention_dx, values = self.projections[role].backward(value, accumulated=attention_dx)
            named.update(values)
        dx = self._add(joined, attention_dx, 'backward_input')
        self.pending = None
        return dx, named

    def rebind(self, boundary, extra=()):
        tensors = [*self.destinations.values.values(), *self.logical_head_attention.tensors,
            *self.gated_mlp.boundary_tensors(), *extra]
        for norm in self.native_norms.values():
            tensors.extend(norm.boundary_tensors())
        for projection in self.projections.values():
            if getattr(projection,'typed_projection_checkpoint',False):
                tensors.extend(projection.boundary_tensors())
                continue
            tensors.extend(v for v in (projection.weight, projection.bias, projection.a, projection.b) if v is not None)
            if projection.pending is not None:
                p = projection.pending
                tensors.extend((p.source, p.rank_hidden, p.lora_a, p.lora_b))
        if self.pending is not None:
            tensors.extend(self.pending['attention'].saved_tensors)
            for saved in self.pending['norms'].values():
                tensors.extend(saved.tensors)
        unique = tuple({id(value): value for value in tensors}.values())
        leaves = tuple(boundary(unique))
        if len(unique) != len(leaves) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(unique, leaves)):
            raise ValueError('branch-output norm boundary changed its tensor contract')
        mapping = dict(zip(map(id, unique), leaves, strict=True))
        rebind = lambda value: None if value is None else mapping[id(value)]
        self.logical_head_attention.rebind(mapping)
        self.gated_mlp.rebind_leaves(mapping)  # Includes shared destination dictionary.
        if self.gated_mlp.destinations is not self.destinations:
            # Local MLP replay owns a distinct DPS bank. Its rebind must not
            # leave the enclosing attention/norm cache pointing at pre-boundary
            # tensors, or scratch retirement would rightly reject those roots.
            self.destinations.values.update({name: rebind(value)
                for name, value in self.destinations.values.items()})
        for norm in self.native_norms.values():
            norm.rebind_leaves(mapping)
        for projection in self.projections.values():
            if getattr(projection,'typed_projection_checkpoint',False):
                projection.rebind_leaves(mapping)
                continue
            projection.weight, projection.bias, projection.a, projection.b = map(rebind,
                (projection.weight, projection.bias, projection.a, projection.b))
            if projection.pending is not None:
                p = projection.pending
                projection.pending = replace(p, source=rebind(p.source), rank_hidden=rebind(p.rank_hidden),
                    lora_a=rebind(p.lora_a), lora_b=rebind(p.lora_b))
        if self.pending is not None:
            context = self.pending['attention']
            context.saved_tensors = tuple(map(rebind, context.saved_tensors))
            self.pending['norms'] = {slot: saved.rebind(lambda values: tuple(map(rebind, values)))
                for slot, saved in self.pending['norms'].items()}
        release_attention_boundary_scratch((self.logical_head_attention,), retired_tensors=leaves)
        return tuple(map(rebind, extra))
