"""Owned shared-affine head/norm/arrival composition; no global monkeypatches.

Existing compiled norm and native projection accumulation kernels own every
operation. Attention/position/activation/clip/AdamW are unchanged. Construction
and structural admission never claim full-model numerical acceptance.
"""
from dataclasses import dataclass, field, fields

import torch

from .causal_lm import CausalLMDeviceEdges
from .dense_biased_causal_edges import DenseBiasedDeviceEdges
from .dense_compiled_affine_norm import DenseCompiledAffineNorm
from .dense_compiled_affine_caller import DenseCompiledAffineCallerNorm
from .dense_native_norm_causal_edges import _NativeFinalNormFunction
from .dense_projection import DenseDestinations
from .dense_shared_affine_profile import (
    CONTRACT, ARRIVALS, SharedAffineSelection, shared_output_gradient_group, shared_input_projection_group)
from .dense_state import DenseNormState


class SharedAffineRuntime:
    def __init__(self, selection, engine):
        if (not isinstance(selection, SharedAffineSelection) or engine.device.type != 'xla'
                or getattr(engine, 'global_edges', None) is not None
                or getattr(engine, 'dropout_controller', None) is not None):
            raise ValueError('shared affine runtime requires its selected XLA canonical owner')
        selection.validate(engine.packed.canonical, engine.packed.shape.sequence_length,
            batch_size=getattr(engine.packed.shape,'batch_size',1))
        self.selection, self.engine = selection, engine
        self.layers, self.backward_calls, self.last_generation = {}, {}, {}
        self.head_training_calls = self.head_backward_calls = self.head_inference_calls = 0
        self.head_norm_owners = {}
        self.head_owners, self.head_records, self.head_contracts = {}, [], {}

    def prepare_layer(self, layer):
        from .dense_interleaved_eager_attention import DenseInterleavedEagerAttention
        from .dense_padded_interleaved_eager_attention import DensePaddedInterleavedEagerAttention
        index = layer.layer.index
        self.selection.validate(self.engine.packed.canonical, getattr(layer,'sequence_length',layer.tokens),
            batch_size=getattr(layer,'batch_size',1))
        if (layer.device != self.engine.device or layer.layer is not self.selection.canonical.layers[index]
                or index in self.layers or layer.numerical_contract is not None
                or getattr(layer, 'compiled_replay_owner', None) is not None
                or not layer.contract.parallel or layer.contract.attention_norm != 'input'
                or layer.contract.mlp_norm != 'input' or layer.post_norm or layer.gated_mlp is not None
                or layer.partial_words is not None or layer.layout is None
                or layer.residual_dropout or layer.output_dropout or layer.pending is not None
                or set(layer.projections) != {'qkv', 'o', 'mlp_up', 'mlp_down'}
                or not isinstance(layer.eager_attention, (DenseInterleavedEagerAttention, DensePaddedInterleavedEagerAttention))
                or 'input' not in layer.norms or layer.native_norms):
            raise ValueError('shared affine layer lost its actual idle shared norm/interleaved owners')
        memory = self.selection.physical_memory
        if memory is not None:
            if (memory.get('checkpoint_bound_destination_lifetime') is not True
                    or memory.get('physical_batch_size') != self.selection.batch_size
                    or memory.get('physical_sequence_buckets') != list(self.selection.sequence_buckets)
                    or not memory.get('only_layer_cache_references_retired_after_existing_complete_boundary')):
                raise ValueError('shared affine cache lifetime requires its actual physical memory admission')
        norm = layer.layer.input_norm
        input_group = shared_input_projection_group(layer.layer, layer.tokens, batch_size=getattr(layer,'batch_size',1))
        for member in input_group['members']:
            layer.projections[member['role']].bind_forward_input_group(
                member['reference_base_columns'], member['reference_rank_columns'])
        group = shared_output_gradient_group(layer.layer, layer.tokens, batch_size=getattr(layer,'batch_size',1))
        for member in group['members']:
            projection = layer.projections[member['role']]
            if projection.projection is not layer.layer.projection(member['role']):
                raise ValueError('shared output-gradient group lost its actual canonical projection')
            projection.bind_input_gradient_group(member.get('base_gradient_reference_columns',group['physical_reference_columns']))
        layer.native_norms['input'] = DenseCompiledAffineNorm(norm, rows=layer.tokens,
            device=layer.device, destinations=layer.destinations,
            prefix='shared_compiled_affine.input', adjoint_boundary='caller')
        layer.norms.pop('input')
        layer.compiled_replay_owner = self
        # This semantic owner accounts the linear layout buffers in its memory
        # contract; kernel construction stays lazy until actual execution.
        layer.fused_qkv_word_transport_enabled = True
        if memory is not None:
            # The existing full layer boundary rebinds every checkpoint and
            # returned alias before removing cache references. No new fence,
            # forced donation, checkpoint eviction or numerical owner.
            layer.checkpoint_bound_destination_lifetime = True
        self.layers[index] = layer
        self.backward_calls[index] = self.last_generation[index] = 0

    @torch.no_grad()
    def backward_layer(self, layer, gradient):
        index, saved = layer.layer.index, layer.pending
        if (self.layers.get(index) is not layer or layer.compiled_replay_owner is not self
                or saved is None or saved['generation'] != layer.generation
                or layer.generation <= self.last_generation[index]
                or gradient.shape != (layer.tokens, layer.descriptor.hidden_size)
                or gradient.dtype != torch.bfloat16 or gradient.device != layer.device):
            raise RuntimeError('shared affine backward lost its exact owner/forward generation')
        observation = self.selection.observations[index]
        if observation.arrivals != ARRIVALS:
            raise ValueError('shared affine runtime has an unrepresented actual arrival schedule')
        named = {}

        def projection(role, dy, accumulated=None):
            phase = observation.adapter_first(role) if role in observation.projection_order else False
            dx, values = layer.projections[role].backward(dy, accumulated=accumulated,
                adapter_gradient_first=phase)
            if named.keys() & values.keys():
                raise RuntimeError('shared affine layer produced duplicate adapter derivatives')
            named.update(values)
            return dx

        product = projection('mlp_down', gradient)
        activated = layer._activation_backward(saved['activation'], product)
        mlp_arrivals = projection('mlp_up', activated)
        head_gradient = projection('o', gradient)
        dq, dk, dv, *_ = saved['attention_owner'].backward(saved['attention'],
            head_gradient.reshape(getattr(layer,'batch_size',1),getattr(layer,'sequence_length',layer.tokens),
                layer.query_heads,layer.head_dimension).transpose(1, 2))
        fused = layer._join_fused_qkv(dq, dk, dv.transpose(1, 2)).reshape(layer.tokens, -1)
        # Keep all FOUR BF16 arrivals, rather than two pregrouped dx matrices.
        accumulated = projection('qkv', fused, accumulated=mlp_arrivals)
        normalized = layer._norm_backward('input', saved['norms']['input'], accumulated)
        result = layer._add(gradient, normalized, 'backward_input')
        layer.pending = None
        self.backward_calls[index] += 1
        self.last_generation[index] = layer.generation
        return result, named

    def validate_idle(self):
        if (len(self.layers) != len(self.selection.canonical.layers)
                or any(layer.pending is not None for layer in self.layers.values())
                or self.head_training_calls != self.head_backward_calls):
            raise RuntimeError('shared affine checkpoint requires complete healthy idle norm/arrival owners')
        for owner in getattr(self,'head_owners',{}).values():
            owner.validate_idle()

    def provenance(self):
        return dict(contract=CONTRACT, actual_decoder_norm_owners=len(self.layers),
            shared_arrival_backward_calls=sum(self.backward_calls.values()),
            per_layer_backward_calls=dict(self.backward_calls), last_generations=dict(self.last_generation),
            head_training_forward_calls=self.head_training_calls, head_backward_calls=self.head_backward_calls,
            head_inference_calls=self.head_inference_calls,
            actual_head_norm_owners=[owner.provenance() for owner in self.head_norm_owners.values()],
            actual_head_caller_elections=getattr(self,'head_contracts',{}),
            actual_unrounded_biased_head_owners=getattr(self,'head_records',[]),
            actual_shared_arrivals=ARRIVALS,
            fused_qkv_word_transport=[dict(layer_index=index,
                **layer._fused_qkv_words.provenance())
                for index,layer in sorted(self.layers.items())
                if getattr(layer,'_fused_qkv_words',None) is not None],
            projection_input_gradient_grouping='explicit_actual_shared_output_gradient_geometry',
            attention_position_activation_clip_AdamW_unchanged=True,
            bounded_counters_not_unbounded_step_history=True, numerical_accepted=False, lifecycle_accepted=False,
            **self._cache_lifetime_provenance())

    def _cache_lifetime_provenance(self):
        memory = getattr(self.selection, 'physical_memory', None)
        if memory is None:
            return {}
        return dict(checkpoint_bound_layer_destination_cache=dict(
            contract='completed_enclosing_layer_all_cache_roots_v1',
            saved_checkpoint_references_NOT_cleared=True,
            layer_records=[dict(layer_index=index,
                enabled=getattr(layer, 'checkpoint_bound_destination_lifetime', False),
                live_cache_entries=len(layer.destinations.values),
                boundary_release=layer.destinations.boundary_release_provenance())
                for index,layer in sorted(self.layers.items())]))

    def metrics_publisher(self, publish, packing_audit):
        if packing_audit.get('dense_shared_affine_profile', {}).get('contract') != CONTRACT:
            raise ValueError('shared affine metrics require their actual selected profile')
        def publish_profile():
            if self.engine.shared_affine_profile is not self:
                raise RuntimeError('shared affine metrics cannot follow a replaced numerical owner')
            packing_audit['dense_shared_affine_runtime'] = self.provenance()
            return publish()
        return publish_profile


class _FinalNormOwner(DenseCompiledAffineNorm):
    @torch.no_grad()
    def backward(self, saved, gradient):
        value = super().backward(saved, gradient)
        self.shared_profile.head_backward_calls += 1
        return value


class _FinalCallerNormOwner(DenseCompiledAffineCallerNorm):
    @torch.no_grad()
    def backward(self,saved,gradient):
        value=super().backward(saved,gradient)
        self.shared_profile.head_backward_calls+=1
        return value


@dataclass(frozen=True)
class SharedAffineDeviceEdges(CausalLMDeviceEdges):
    shared_profile: object = None
    norm_owners: dict = field(default_factory=dict, compare=False, repr=False)
    head_contracts: dict = field(default_factory=dict, compare=False, repr=False)
    head_owners: dict = field(default_factory=dict, compare=False, repr=False)
    head_bias: object = field(default=None, compare=False, repr=False)

    def _select_biased_head(self,hidden):
        profile=self.shared_profile
        if (not isinstance(profile,SharedAffineRuntime) or hidden.device!=profile.engine.device
                or hidden.dtype!=torch.bfloat16 or hidden.ndim!=3
                or hidden.shape[0]!=profile.selection.batch_size
                or hidden.shape[1] not in profile.selection.sequence_buckets
                or hidden.shape[2]!=self.final_norm_weight.numel()):
            raise ValueError('biased head selection changed its admitted actual batch/sequence/hidden geometry')
        record=self.head_contracts.get(hidden.shape[1])
        if record is None or record.get('caller_dtype') not in ('bf16','f32'):
            raise RuntimeError('biased head lacks its actual compiler-elected caller contract')
        return self._coupled_biased_head if record['caller_dtype']=='f32' else None

    def _coupled_biased_head(self,hidden,*,save_backward=True):
        if self._select_biased_head(hidden) is None:
            raise ValueError('unrounded biased head was not selected by the actual compiler')
        from .dense_compiled_biased_head import DenseCompiledBiasedHead
        profile=self.shared_profile;sequence=hidden.shape[1];batch=hidden.shape[0]
        if sequence not in self.head_owners:
            state=DenseNormState('observed_biased_head_final','layer_norm',self.final_norm_weight,
                self.final_norm_bias,self.final_norm_epsilon)
            normalizer=_FinalCallerNormOwner(state,rows=batch*sequence,device=hidden.device,
                destinations=DenseDestinations(hidden.device,namespace=(1<<44)+sequence),
                prefix='biased_compiled_affine_head',adjoint_boundary='caller')
            normalizer.shared_profile=profile
            owner=DenseCompiledBiasedHead(normalizer,self.lm_head_weight,self.head_bias,
                batch_size=batch,records=profile.head_records)
            self.head_owners[sequence]=owner;profile.head_owners[sequence]=owner
            profile.head_norm_owners[sequence]=normalizer
        if save_backward and hidden.requires_grad and torch.is_grad_enabled():
            profile.head_training_calls+=1
        else:profile.head_inference_calls+=1
        return self.head_owners[sequence].project(hidden,save_backward=save_backward)

    def final_norm(self, hidden):
        profile = self.shared_profile
        batch=getattr(getattr(profile,'selection',None),'batch_size',1)
        if (not isinstance(profile, SharedAffineRuntime) or hidden.device != profile.engine.device
                or hidden.dtype != torch.bfloat16 or hidden.ndim != 3 or hidden.shape[0] != batch
                or hidden.shape[1] not in profile.selection.sequence_buckets
                or hidden.shape[-1] != self.final_norm_weight.numel()
                or self.final_norm_kind != 'layer_norm' or self.final_norm_bias is None):
            raise ValueError(f'shared affine head requires its bound actual B{batch} physical bucket and biased output contract')
        sequence = hidden.shape[1]
        if sequence not in self.norm_owners:
            state = DenseNormState('observed_biased_head_final', 'layer_norm', self.final_norm_weight,
                self.final_norm_bias, self.final_norm_epsilon)
            owner = _FinalNormOwner(state, rows=batch*sequence, device=hidden.device,
                destinations=DenseDestinations(hidden.device, namespace=(1 << 44) + sequence),
                prefix='biased_compiled_affine_head', adjoint_boundary='caller')
            owner.shared_profile = profile
            self.norm_owners[sequence] = owner
            profile.head_norm_owners[sequence] = owner
        if hidden.requires_grad and torch.is_grad_enabled():
            profile.head_training_calls += 1
        else:
            profile.head_inference_calls += 1
        return _NativeFinalNormFunction.apply(hidden, self.norm_owners[sequence])


def bind_shared_affine_output(edges, profile):
    if (type(edges) is not DenseBiasedDeviceEdges or type(edges.base) is not CausalLMDeviceEdges
            or not isinstance(profile, SharedAffineRuntime)
            or edges.contract != profile.selection.output_contract
            or edges.final_norm_kind != 'layer_norm' or edges.final_norm_bias is None):
        raise ValueError('shared affine output binding needs the actual frozen biased head and selected profile')
    base = SharedAffineDeviceEdges(**{item.name: getattr(edges.base, item.name)
        for item in fields(CausalLMDeviceEdges)}, shared_profile=profile,head_bias=edges.bias)
    if base.lm_head_weight.device.type=='xla':
        from .dense_compiled_biased_head_contract import compile_biased_head_caller
        for sequence in profile.selection.sequence_buckets:
            base.head_contracts[sequence]=compile_biased_head_caller(base,edges.bias,
                rows=profile.selection.batch_size*sequence,batch_size=profile.selection.batch_size)
        profile.head_contracts.update(base.head_contracts)
    return DenseBiasedDeviceEdges(base, edges.bias, edges.contract)
