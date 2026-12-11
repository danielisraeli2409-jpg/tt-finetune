"""Four distinct input/branch-output RMS boundaries (experimental component).

This owner does NOT by itself close a model. Legacy plain SDPA and the distinct
actual-mask/softcap/raw2D position composition keep separate authorities.
Unowned semantics fail before allocation; public admission remains separate.
The four norms must never move across a residual addition.
"""
from dataclasses import replace

import torch

from .dense_attention_semantics import observe_attention_execution_contract
from .dense_gated_mlp import DenseGatedMLP
from .dense_head_attention import DenseLogicalHeadAttention, observed_streamed_statistics_precision
from .dense_native_layer_norm import build_native_norm, validate_native_norm_state
from .dense_ordinary_layer import _AttentionContext
from .dense_pre_post_norm_observation import observe_dense_pre_post_norm_block_contract
from .dense_projection import DenseDestinations, DenseProjectionOwner, release_attention_boundary_scratch
from .dense_separate_gated_observation import observe_separate_gated_activation


class DensePrePostNormLayer:
    @classmethod
    def from_model(cls, model, canonical, *, layer, tokens, device, cosine, sine,
            namespace=0, shared_frozen_from=None, dropout_controller=None,
            external_mask_observations=None, four_norm_profile=None, batch_size=1, **kwargs):
        observed = cls.observe_model(model, canonical, layer=layer, tokens=tokens,
            cosine=cosine, dropout_controller=dropout_controller,
            external_mask_observations=external_mask_observations)
        return cls(canonical, layer=layer, tokens=tokens, device=device, namespace=namespace,
            cosine=cosine, sine=sine, shared_frozen_from=shared_frozen_from,
            four_norm_profile=four_norm_profile, **observed,
            **(dict(batch_size=batch_size) if batch_size != 1 else {}))

    @staticmethod
    def observe_model(model, canonical, *, layer, tokens, cosine,
            dropout_controller=None, external_mask_observations=None):
        """Observe actual consumers without constructing an unselected CPU owner.

        Used by both preflight and the actual layer constructor. Physical mask,
        position, four-norm and activation checks remain the same; this grants
        neither native admission nor CPU training at an unqualified geometry.
        """
        if type(tokens) is not int or tokens <= 0 or tokens % 32:
            raise ValueError('four-boundary metadata requires an actual physical tile bucket')
        descriptor, mapping = canonical.architecture.for_layer(layer), canonical.mapping.layers[layer]
        if (descriptor.block_norm_placement != 'pre_post_norm' or descriptor.norm_kind != 'rms_norm'
                or descriptor.attention_qk_norm is not None or descriptor.mlp_kind not in ('gated', 'swiglu')
                or descriptor.gate_up_layout != 'separate' or descriptor.moe is not None
                or {p.role for p in canonical.layers[layer].projections} != {'q','k','v','o','gate','up','down'}
                or dropout_controller is not None or any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules())):
            raise NotImplementedError('four-boundary layer requires represented separate gated/no-QK-norm/no-dropout semantics')
        attention = model.get_submodule(mapping.attention_path)
        selected_eager = getattr(getattr(attention, 'config', None), '_attn_implementation', None) == 'eager'
        # A selected interface may ignore its softcap kwargs. Such a run is not
        # architectural softcap coverage and must not be admitted via this seam.
        if not selected_eager and (getattr(attention, 'attn_logit_softcapping', None) is not None
                or getattr(attention, 'softcap', None) is not None):
            raise NotImplementedError('four-boundary attention softcap requires its distinct actual score consumer owner')
        if not selected_eager and (descriptor.attention_window is not None or descriptor.local_attention_layers
                or getattr(attention, 'sliding_window', None) is not None):
            raise NotImplementedError('four-boundary local attention requires its actual physical mask owner')
        if any(isinstance(getattr(attention, name, None), (int, float)) and getattr(attention, name) > 0
               for name in ('attention_dropout', 'dropout')):
            raise NotImplementedError('four-boundary layer does not own functional attention dropout')
        block = observe_dense_pre_post_norm_block_contract(model, mapping, hidden_features=descriptor.hidden_size)
        activation = observe_separate_gated_activation(model, mapping)
        geometry = dict(
            projection_attributes={role: mapping.projection(role).path.removeprefix(mapping.attention_path + '.')
                for role in ('q', 'k', 'v')}, query_heads=descriptor.attention_heads, kv_heads=descriptor.kv_heads,
            head_dimension=descriptor.head_dimension, hidden_dimension=descriptor.hidden_size,
            rotary_dimension=descriptor.rope.rotary_dimension)
        mask_contract = bf16_position = None
        if selected_eager:
            from .dense_external_mask import observe_dense_external_masks
            from .dense_softcap_attention import DenseSoftcapAttentionContract, observe_softcap_attention_execution_contract
            from .dense_bf16_split_position_observation import observe_bf16_split_position
            cache = {} if external_mask_observations is None else external_mask_observations
            if not cache:
                cache.update(observe_dense_external_masks(model, canonical, tokens=tokens))
            if layer not in cache:
                raise ValueError('four-boundary softcap needs complete actual per-layer physical masks')
            contract, mask_contract = cache[layer]
            if (not isinstance(contract, DenseSoftcapAttentionContract)
                    or mask_contract.table_tokens != tokens or mask_contract.producer_sha256 is None):
                raise ValueError('four-boundary eager score requires its distinct typed full physical mask/softcap owner')
            expected_window = descriptor.attention_window if layer in descriptor.local_attention_layers else None
            mask_contract.require_geometry(tokens=tokens, expected_window=expected_window)
            contract.requires_softcap_eager()
            query, key = torch.arange(2).unsqueeze(1), torch.arange(2).unsqueeze(0)
            allowed = key <= query
            if expected_window is not None:
                allowed = allowed & (key > query - expected_window)
            prefix = torch.zeros(1, 1, 2, 2, dtype=torch.bfloat16).masked_fill(
                ~allowed, torch.finfo(torch.bfloat16).min)
            actual = observe_softcap_attention_execution_contract(attention, probe_attention_mask=prefix, **geometry)
            if replace(actual, eager_mask_provenance=(), position_provenance=()) != replace(
                    contract, eager_mask_provenance=(), position_provenance=()):
                raise ValueError('four-boundary actual softcap consumer changed since physical mask observation')
            bf16_position = observe_bf16_split_position(attention,
                head_dimension=descriptor.head_dimension, rotary_dimension=descriptor.rope.rotary_dimension)
            contract = replace(contract, eager_mask_provenance=tuple(mask_contract.provenance().items()),
                position_provenance=tuple(bf16_position.provenance().items()))
        else:
            contract = observe_attention_execution_contract(attention, **geometry)
            contract.requires_streamed_sdpa()
        fp32 = None
        if cosine is not None and cosine.dtype == torch.float32:
            from .dense_fp32_split_position import observe_fp32_split_position
            fp32 = observe_fp32_split_position(attention, head_dimension=descriptor.head_dimension,
                rotary_dimension=descriptor.rope.rotary_dimension)
        return dict(block=block,
            activation=activation, attention_contract=contract,
            fp32_position=fp32, mask_contract=mask_contract, bf16_position=bf16_position)

    def __init__(self, canonical, *, layer, tokens, device, namespace, block, activation,
            attention_contract, cosine, sine, fp32_position, shared_frozen_from,
            mask_contract=None, bf16_position=None,four_norm_profile=None,batch_size=1):
        self.descriptor, self.layer = canonical.architecture.for_layer(layer), canonical.layers[layer]
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError('four-boundary layer requires actual positive batch geometry')
        self.batch_size, self.sequence_length = batch_size, tokens
        self.device, self.tokens = torch.device(device), batch_size*tokens
        if batch_size != 1:
            from .dense_four_norm_profile import DenseFourNormCompiledProfile
            if (self.device.type != 'xla' or mask_contract is None
                    or not isinstance(four_norm_profile,DenseFourNormCompiledProfile)):
                raise ValueError('batched four-boundary layer requires its actual XLA literal softcap profile')
            four_norm_profile.validate(canonical,tokens,batch_size=batch_size)
        self.four_norm_profile=four_norm_profile
        self.checkpoint_bound_destination_lifetime = False
        if four_norm_profile is not None:
            four_norm_profile.validate(canonical,tokens)
            from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
            memory = four_norm_profile.physical_memory
            self.checkpoint_bound_destination_lifetime = (memory is not None
                and memory.get('replay_checkpoint_schedule') == FORWARD_INPUT_CHECKPOINT_SCHEDULE)
        self.contract, self.gated_activation_observation = block, activation
        self.attention_execution_contract, self.fp32_split_position_contract = attention_contract, fp32_position
        self.attention_mask_contract, self.bf16_split_position_contract = mask_contract, bf16_position
        if (type(tokens) is not int or tokens <= 0 or tokens % 32
                or block.norm_paths != canonical.mapping.layers[layer].block_norm_paths
                or tuple((role, value.path) for role, value in self.layer.block_norms) != block.norm_paths
                or shared_frozen_from is not None and (
                    not isinstance(shared_frozen_from, DensePrePostNormLayer) or shared_frozen_from.layer is not self.layer
                    or shared_frozen_from.device != self.device or shared_frozen_from.contract != block
                    or shared_frozen_from.batch_size != batch_size
                    or shared_frozen_from.gated_activation_observation != activation
                    or replace(shared_frozen_from.attention_execution_contract, eager_mask_provenance=()) !=
                       replace(attention_contract, eager_mask_provenance=())
                    or shared_frozen_from.bf16_split_position_contract != bf16_position
                    or (shared_frozen_from.attention_mask_contract is None) != (mask_contract is None)
                    or mask_contract is not None and not mask_contract.shares_frozen_semantics(
                        shared_frozen_from.attention_mask_contract))):
            raise ValueError('four-boundary layer needs its actual norm/bucket/shared canonical authority')
        tokens = self.tokens  # Projection/norm rows; attention retains physical S separately.
        self.destinations = DenseDestinations(self.device, namespace=namespace)
        qkv = tuple(self.layer.projection(role) for role in ('q', 'k', 'v'))
        if (len({p.logical_rank for p in qkv}) != 1 or len({p.lora_scale for p in qkv}) != 1
                or len({p.bias is not None for p in qkv}) != 1):
            raise ValueError('four-boundary mixed QKV rank/scale/bias needs a separate projection contract')
        from tt_finetune.kernels.interleaved_matmul_contract import shared_lhs_projection_widths
        widths = shared_lhs_projection_widths(output_features=tuple(p.weight_out_in.shape[0] for p in qkv),
            logical_rank=qkv[0].logical_rank, scale=qkv[0].lora_scale, base_has_bias=qkv[0].bias is not None)
        groups = {p.role: dict(reference_base_width=w[0], reference_rank_width=w[1])
            for p, w in zip(qkv, widths, strict=True)}
        self.projections = {p.role: DenseProjectionOwner(p, tokens=tokens, device=device, destinations=self.destinations,
            shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.projections[p.role],
            **groups.get(p.role, {})) for p in self.layer.projections if p.role in ('q', 'k', 'v', 'o')}
        self.gated_mlp = DenseGatedMLP(canonical, layer=layer, tokens=tokens, device=device,
            namespace=namespace, destinations=self.destinations, activation_contract=activation,
            shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.gated_mlp)
        self.native_norms = {}
        for slot, norm in self.layer.block_norms:
            validate_native_norm_state(norm, hidden_width=self.descriptor.hidden_size)
            if norm.native_caller != dict(block.norm_callers)[slot]:
                raise ValueError('four-boundary canonical norm and actual caller differ')
            build = build_native_norm if four_norm_profile is None else four_norm_profile.build_norm
            self.native_norms[slot] = build(norm, rows=tokens, device=device,
                destinations=self.destinations, prefix='pre_post_norm.' + slot)
        if mask_contract is not None:
            from .dense_softcap_head_attention import DenseSoftcapHeadAttention
            self.logical_head_attention = DenseSoftcapHeadAttention(tokens=self.sequence_length,
                query_heads=self.descriptor.attention_heads, kv_heads=self.descriptor.kv_heads,
                dimension=self.descriptor.head_dimension, cosine=cosine, sine=sine,
                device=device, destinations=self.destinations, execution_contract=attention_contract,
                mask_contract=mask_contract, position_contract=bf16_position,
                numerical_profile=four_norm_profile,
                **(dict(batch_size=batch_size) if batch_size != 1 else {}))
        else:
            self.logical_head_attention = DenseLogicalHeadAttention(query_heads=self.descriptor.attention_heads,
                kv_heads=self.descriptor.kv_heads, logical_dimension=self.descriptor.head_dimension,
                tokens=tokens, scale=attention_contract.score_scale, cosine=cosine, sine=sine,
                device=device, destinations=self.destinations, execution_contract=attention_contract,
                statistics_precision=(observed_streamed_statistics_precision(attention_contract)
                    if self.device.type == 'xla' else 'sdk'), fp32_split_contract=fp32_position)
        self.generation, self.pending = 0, None
        if four_norm_profile is not None:
            four_norm_profile.bind_layer(self)

    def refresh(self, current_logical_parameters):
        if self.pending is not None:
            raise RuntimeError('consume four-boundary backward before refreshing trainables')
        for projection in self.projections.values():
            projection.refresh(current_logical_parameters)
        self.gated_mlp.refresh(current_logical_parameters)
        self.generation += 1

    def _check(self, value):
        if (value.shape != (self.tokens, self.descriptor.hidden_size)
                or value.dtype != torch.bfloat16 or value.device != self.device):
            raise ValueError('four-boundary operand differs from its actual physical BF16 matrix')

    def _add(self, left, right, name):
        if self.device.type == 'cpu':
            return left + right
        from tt_finetune.kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
        return build_tt_lang_exact_residual_add(rows=self.tokens, columns=self.descriptor.hidden_size)(
            left, right, self.destinations.buffer('pre_post_residual.' + name, left.shape))

    def _pair(self, tree, values, name):
        return self._add(values[tree[1]], values[tree[2]], name)

    @torch.no_grad()
    def forward(self, hidden, *, save_backward=True):
        if self.pending is not None or self.generation == 0:
            raise RuntimeError('four-boundary layer needs current parameters and an idle lifetime')
        self._check(hidden)
        saved = {}
        def norm(slot, value):
            result, saved[slot] = self.native_norms[slot].forward(value)
            return result
        source = norm('attention_input', hidden)
        q, k, v = (self.projections[role].forward(source, save_backward=save_backward) for role in ('q', 'k', 'v'))
        d, context = self.descriptor, _AttentionContext()
        context.training = save_backward
        if self.attention_mask_contract is not None:
            head = self.logical_head_attention.forward(context, q, k, v)
        else:
            head = self.logical_head_attention.forward(context,
                q.reshape(1, self.tokens, d.attention_heads, d.head_dimension),
                k.reshape(1, self.tokens, d.kv_heads, d.head_dimension),
                v.reshape(1, self.tokens, d.kv_heads, d.head_dimension).transpose(1, 2), self.attention_execution_contract.score_scale)
            head = head.transpose(1, 2).reshape(self.tokens, -1)
        attention = norm('attention_output', self.projections['o'].forward(head, save_backward=save_backward))
        paths = dict(self.contract.norm_paths)
        first = self._pair(self.contract.attention_residual_tree,
            {('input',): hidden, ('norm', paths['attention_output'], ('attention',)): attention}, 'attention')
        mlp = norm('mlp_output', self.gated_mlp.forward(norm('mlp_input', first), save_backward=save_backward))
        output = self._pair(self.contract.output_tree,
            {self.contract.attention_residual_tree: first, ('norm', paths['mlp_output'], ('mlp',)): mlp}, 'mlp')
        if save_backward:
            self.pending = dict(norms=saved, attention=context, generation=self.generation)
        return output

    @torch.no_grad()
    def backward(self, gradient):
        saved = self.pending
        if saved is None or saved['generation'] != self.generation:
            raise RuntimeError('four-boundary backward needs its unchanged saved forward')
        self._check(gradient)
        def norm(slot, value):
            if self.four_norm_profile is not None:
                return self.four_norm_profile.norm_backward(self,slot,self.native_norms[slot],saved['norms'][slot],value)
            return self.native_norms[slot].backward(saved['norms'][slot], value)
        mlp_dx, named = self.gated_mlp.backward(norm('mlp_output', gradient))
        mlp_dx = norm('mlp_input', mlp_dx)
        joined = self._add(gradient, mlp_dx, 'backward_mlp_join')
        head_gradient, values = self.projections['o'].backward(norm('attention_output', joined))
        named.update(values)
        d = self.descriptor
        if self.attention_mask_contract is not None:
            dq, dk, dv = self.logical_head_attention.backward(saved['attention'], head_gradient)
            derivatives = (('v', dv), ('k', dk), ('q', dq))
        else:
            dq, dk, dv = self.logical_head_attention.backward(saved['attention'],
                head_gradient.reshape(1, self.tokens, d.attention_heads, d.head_dimension).transpose(1, 2))
            derivatives = (('v', dv.transpose(1, 2).reshape(self.tokens, -1)),
                ('k', dk.reshape(self.tokens, -1)), ('q', dq.reshape(self.tokens, -1)))
        attention_dx = None
        for role, value in derivatives:
            attention_dx, values = self.projections[role].backward(value, accumulated=attention_dx)
            named.update(values)
        dx = self._add(joined, norm('attention_input', attention_dx), 'backward_input')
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
            raise ValueError('four-boundary retirement changed its tensor contract')
        mapping = dict(zip(map(id, unique), leaves, strict=True))
        rebind = lambda value: None if value is None else mapping[id(value)]
        self.logical_head_attention.rebind(mapping)
        self.gated_mlp.rebind_leaves(mapping)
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
        if self.checkpoint_bound_destination_lifetime:
            self.destinations.release_all_after_boundary(retired_tensors=leaves)
        return tuple(map(rebind, extra))
