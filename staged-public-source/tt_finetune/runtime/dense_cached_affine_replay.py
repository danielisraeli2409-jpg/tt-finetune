"""Distinct cached/shared-affine checkpoint replay; never a new reference.

Reported builtin-SiLU forward owns loss. Only backward checkpoints use the
existing compiled FP32-sigmoid product and affine norm owners. Attention and
all adjoint/clip/AdamW kernels remain unchanged. No model-name selection.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass, field, fields

import torch

from .causal_lm import CausalLMDeviceEdges
from .dense_cached_affine_norm import CachedAffineDeviceEdges
from .dense_cached_split_attention import (COMPILED_CACHED_AFFINE_NORM, COMPILED_CACHED_AFFINE_ARRIVALS,
    COMPILED_CACHED_REPLAY_CONTRACTS)
from .dense_compiled_replay import DenseCompiledReplay


def replay_scratch_bytes(canonical):
    return sum(16 * 128 * canonical.architecture.for_layer(i).intermediate_size
        + 4 * 128 * canonical.architecture.for_layer(i).hidden_size
        for i in range(len(canonical.layers)))


def select_cached_affine_replay_precision(canonical, *, model, precision, dropout_controller,
        base_estimated_device_bytes, budget_bytes=None):
    if precision != COMPILED_CACHED_AFFINE_NORM or dropout_controller is not None:
        return precision
    from .dense_fused_gate_up_observation import observe_dense_fused_gate_up
    for mapping in canonical.mapping.layers:
        observed = observe_dense_fused_gate_up(model, mapping)
        if observed.gate_half != 1 or observed.product_order != ('up', 'activated_gate'):
            return precision
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    if (type(base_estimated_device_bytes) is not int or base_estimated_device_bytes <= 0
            or type(budget_bytes) is not int or budget_bytes <= 0):
        raise ValueError('cached replay needs positive base and device-budget estimates')
    norms = 16 * 128 * canonical.architecture.hidden_size * (len(canonical.layers) + 1)
    if estimated_memory_rejected(base_estimated_device_bytes + norms + replay_scratch_bytes(canonical),budget_bytes):
        raise MemoryError('cached replay estimated checkpoint scratch exceeds budget; NOT measured allocation proof')
    return COMPILED_CACHED_AFFINE_ARRIVALS


def observe_cached_shared_arrivals(model, canonical):
    """Actual PEFT structural probe, NOT a CPU training-byte reference.

The existing observer calls its first consumer 'mlp_up'; here that role names
the actual fused gate/up projection. Paths, not checkpoint names, bind it.
"""
    from .dense_shared_input_backward_observation import observe_shared_input_backward
    expected = (('mlp_up', 'adapter'), ('mlp_up', 'base'), ('qkv', 'adapter'), ('qkv', 'base'))
    observations = []
    for index, mapping in enumerate(canonical.mapping.layers):
        prefix = mapping.path + '.'
        def relative(path):
            if not path.startswith(prefix):
                raise ValueError('cached shared arrivals require actual mapped block children')
            return path.removeprefix(prefix)
        descriptor = canonical.architecture.for_layer(index)
        observed = observe_shared_input_backward(model.get_submodule(mapping.path),
            normalization_attribute=relative(mapping.input_norm_path),
            projection_attributes=dict(mlp_up=relative(mapping.projection('gate_up').path),
                qkv=relative(mapping.projection('qkv').path)),
            hidden_dimension=descriptor.hidden_size, rotary_dimension=descriptor.rope.rotary_dimension)
        if observed.arrivals != expected:
            raise ValueError('cached shared norm needs its actual four contiguous PEFT arrivals')
        observations.append(observed)
    return tuple(observations)


@torch.no_grad()
def cached_replay_product(owner, gate, up, *, save_backward):
    replay = getattr(owner, 'cached_affine_replay_owner', None)
    if (not isinstance(replay, DenseCachedAffineReplay) or not replay.recomputing
            or owner not in tuple(layer.gated_mlp for layer in replay.engine.chain.layers)
            or owner.device.type != 'xla' or not save_backward
            or owner.observation.gate_half != 1 or owner.observation.product_order != ('up', 'activated_gate')
            or owner.pending is not None or gate.shape != up.shape
            or tuple(gate.shape) != (owner.tokens, owner.intermediate)):
        raise RuntimeError('cached product needs its actual typed pending checkpoint replay')
    from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_replay
    if not hasattr(owner, '_cached_replay_product'):
        owner._cached_replay_product = build_compiled_replay(kind='swiglu', shape=tuple(gate.shape))
    return owner._cached_replay_product(gate, up,
        owner.destinations.buffer('cached_replay.product', tuple(gate.shape)))


class DenseCachedAffineReplay(DenseCompiledReplay):
    """One reported pass, one checkpoint pass, one current optimizer authority."""
    def __init__(self, engine, *, model=None):
        from .dense_ordinary_layer import DenseOrdinaryLayer
        from .dense_fused_gated_mlp import DenseFusedGatedMLP
        from .dense_compiled_affine_norm import DenseCompiledAffineNorm
        from .dense_cached_split_attention import DenseCachedSplitEagerAttention
        layers = engine.chain.layers
        if (engine.device.type != 'xla' or engine.global_edges is not None
                or engine.dropout_controller is not None or not layers
                or engine.compiled_replay_owner is not None or engine.numerical_contract is not None
                or engine._pending_shape is not None or engine._pending_gradients is not None
                or engine.chain._pending or engine.chain._failed
                or getattr(engine, 'sequence_buckets', (128,)) != (128,)):
            raise ValueError('cached replay requires a healthy distinct no-dropout B1/S128 engine')
        self.precision = layers[0].attention_execution_contract.key_scalar_precision
        if self.precision not in COMPILED_CACHED_REPLAY_CONTRACTS:
            raise ValueError('cached replay requires its explicit numerical identity')
        for layer in layers:
            mlp = layer.gated_mlp
            if (type(layer) is not DenseOrdinaryLayer or not layer.contract.parallel or layer.post_norm
                    or layer.contract.attention_norm != 'input' or layer.contract.mlp_norm != 'input'
                    or layer.tokens != 128 or layer.pending is not None
                    or not isinstance(mlp, DenseFusedGatedMLP) or mlp.pending is not None
                    or mlp.observation.gate_half != 1 or mlp.observation.product_order != ('up', 'activated_gate')
                    or mlp.activation_contract is not None or layer.residual_dropout or layer.output_dropout
                    or layer.module_causal_bucket is not None or layer.logical_head_attention is not None
                    or type(layer.eager_attention) is not DenseCachedSplitEagerAttention
                    or layer.attention_execution_contract.key_scalar_precision != self.precision
                    or layer.native_norms.keys() != {'input'} or layer.norms
                    or type(layer.native_norms['input']) is not DenseCompiledAffineNorm
                    or layer.native_norms['input'].adjoint_boundary != 'caller'
                    or any(p.pending is not None or p.logical_rank != 8 or p.projection.lora_scale != 1.
                        for p in (*layer.projections.values(), *mlp.projections.values()))):
                raise ValueError('cached replay requires its actual shared-affine fused/eager owners')
        self.engine = engine
        self.input_hidden = self.parameters = self.replay_hidden = self.float_top = None
        self.ready = self.recomputing = self.head_ready = False
        self.replay_calls = self.completed_backwards = 0
        self.calls = dict(checkpoint_replays=0, completed_backwards=0)
        self.arrival_observations = ()
        if self.precision == COMPILED_CACHED_AFFINE_ARRIVALS:
            if (model is None or any(layer.layout is None or getattr(layer, 'compiled_replay_owner', None) is not None
                    for layer in layers)):
                raise ValueError('cached four-arrival replay requires actual unbound fused projection consumers')
            self.arrival_observations = observe_cached_shared_arrivals(model, engine.packed.canonical)
            if len(self.arrival_observations) != len(layers):
                raise ValueError('cached arrivals require every actual shared-norm block')
            self.calls['shared_arrival_layers'] = 0
            for layer in layers:
                layer.compiled_replay_owner = self
        for layer in layers:
            layer.gated_mlp.cached_affine_replay_owner = self

    @torch.no_grad()
    def forward_hidden(self, hidden):
        self.validate_idle()
        # Only reported residual destinations are distinct. Frozen operands,
        # projection owners and attention/norm arithmetic are the same owners.
        originals = tuple(layer.destinations for layer in self.engine.chain.layers)
        try:
            for layer, destinations in zip(self.engine.chain.layers, originals, strict=True):
                layer.destinations = destinations.scoped('cached_reported_residual')
            return super().forward_hidden(hidden)
        finally:
            for layer, destinations in zip(self.engine.chain.layers, originals, strict=True):
                layer.destinations = destinations

    @torch.no_grad()
    def recompute_hidden(self, hidden):
        if (self.engine._pending_shape is None or self.ready or self.recomputing
                or hidden is not self.input_hidden or self.engine.optimizer_state is not self.parameters
                or self.engine.chain._pending or self.engine.chain._failed):
            raise RuntimeError('cached replay lost its unchanged reported input/optimizer generation')
        self.recomputing = True
        try:
            for layer in self.engine.chain.layers:
                layer.gated_mlp._cached_affine_replay_phase = True
            rows = self.engine.packed.trainable_pages.shape[0]
            output = self.engine.chain.forward_hidden(hidden.reshape(-1, hidden.shape[-1]),
                self.engine.optimizer_state[:rows], save_backward=True)
            self.replay_hidden = output.reshape(self.engine._pending_shape)
            self.ready = True
            self.replay_calls += 1
            self.calls['checkpoint_replays'] += 1
            return self.replay_hidden
        except BaseException:
            self.engine.chain._failed = True
            self.engine._pending_shape = None
            self.ready = False
            raise
        finally:
            self.recomputing = False
            for layer in self.engine.chain.layers:
                layer.gated_mlp._cached_affine_replay_phase = False

    def require_head_replay(self, hidden):
        super().require_head_replay(hidden)
        if self.head_ready or self.recomputing:
            raise RuntimeError('cached head replay can be consumed only once per checkpoint set')

    @torch.no_grad()
    def backward_layer(self, layer, gradient):
        if (self.precision != COMPILED_CACHED_AFFINE_ARRIVALS
                or layer not in self.engine.chain.layers or layer.compiled_replay_owner is not self
                or not self.ready or not self.head_ready or self.engine.optimizer_state is not self.parameters
                or layer.pending is None or layer.pending['generation'] != layer.generation
                or gradient.shape != (layer.tokens, layer.descriptor.hidden_size)
                or gradient.dtype != torch.bfloat16 or gradient.device != layer.device):
            raise RuntimeError('cached shared adjoint lost its actual pending replay generation')
        saved = layer.pending
        # Keep the first two arrivals as adapter + base, then append QKV's two
        # branches through the established accumulated-gradient primitive. Do
        # NOT independently pre-group QKV dX and then add two projection dX's.
        mlp, named = layer.gated_mlp.backward(gradient, adapter_gradient_first=True)
        head, values = layer.projections['o'].backward(gradient)
        named.update(values)
        dq, dk, dv, *_ = saved['attention_owner'].backward(saved['attention'],
            head.reshape(1, layer.tokens, layer.query_heads, layer.head_dimension).transpose(1, 2))
        fused = layer.layout.join(dq, dk, dv.transpose(1, 2)).reshape(layer.tokens, -1)
        accumulated, values = layer.projections['qkv'].backward(fused,
            accumulated=mlp, adapter_gradient_first=True)
        if named.keys() & values.keys():
            raise RuntimeError('cached shared adjoint produced duplicate adapter derivatives')
        named.update(values)
        normalized = layer._norm_backward('input', saved['norms']['input'], accumulated)
        result = layer._add(gradient, normalized, 'backward_input')
        layer.pending = None
        self.calls['shared_arrival_layers'] += 1
        return result, named

    def require_backward(self, initial_hidden):
        if (not self.ready or not self.head_ready or initial_hidden is not self.input_hidden
                or self.engine.optimizer_state is not self.parameters or not self.engine.chain._pending
                or self.engine.chain._failed or self.recomputing):
            raise RuntimeError('cached backward requires its paired head and unchanged optimizer generation')

    def finish_backward(self):
        if self.engine.chain._pending or any(layer.pending is not None or layer.gated_mlp.pending is not None
                for layer in self.engine.chain.layers):
            raise RuntimeError('cached backward left an unconsumed checkpoint')
        self.input_hidden = self.parameters = self.replay_hidden = None
        self.ready = self.head_ready = False
        self.completed_backwards += 1
        self.calls['completed_backwards'] += 1

    def validate_idle(self):
        if (self.ready or self.recomputing or self.head_ready or self.parameters is not None
                or self.input_hidden is not None or self.replay_hidden is not None
                or self.engine._pending_shape is not None or self.engine._pending_gradients is not None
                or self.engine.chain._pending or self.engine.chain._failed
                or any(layer.pending is not None or layer.gated_mlp.pending is not None
                    for layer in self.engine.chain.layers)):
            raise RuntimeError('cached checkpoint/optimizer requires a healthy fully consumed replay generation')

    def provenance(self):
        report = dict(contract=self.precision, replay_calls=self.replay_calls,
            completed_backwards=self.completed_backwards, one_optimizer_authority=True,
            actual_calls=self.calls,
            reported_forward='unchanged_builtin_SiLU_with_distinct_residual_destinations',
            backward_checkpoint='existing_FP32_sigmoid_SiLU_cast_BF16_product',
            attention_projection_activation_adjoint_clip_AdamW='unchanged_existing_owners',
            paired_head_BF16_adjoint=True, no_adjacent_FP32_norm_handoff=True,
            numerical_accepted=False, full_lifecycle_accepted=False)
        if self.precision == COMPILED_CACHED_AFFINE_ARRIVALS:
            report.update(actual_shared_input_observations=[value.provenance() for value in self.arrival_observations],
                shared_input_observer_first_role_is_actual_fused_gate_up=True,
                shared_norm_four_BF16_arrivals_not_two_projection_dX=True)
        return report


@dataclass(frozen=True)
class CachedReplayDeviceEdges(CachedAffineDeviceEdges):
    replay_binding: dict = field(default_factory=dict, compare=False, repr=False)

    def bind_cached_replay(self, replay):
        if (not isinstance(replay, DenseCachedAffineReplay) or replay.engine.device != self.lm_head_weight.device
                or self.replay_binding.get('owner', replay) is not replay):
            raise ValueError('cached causal replay requires its actual immutable engine authority')
        self.replay_binding['owner'] = replay

    def loss_and_top_gradient(self, final_hidden, labels, *, backward_hidden=None,
            compiled_backward_math=False, **kwargs):
        replay = self.replay_binding.get('owner')
        if replay is None or not compiled_backward_math or backward_hidden is None:
            raise RuntimeError('cached training head requires its explicitly paired checkpoint replay')
        replay.require_head_replay(backward_hidden)
        loss, top = CausalLMDeviceEdges.loss_and_top_gradient(self, final_hidden, labels,
            backward_hidden=backward_hidden, compiled_backward_math=True, **kwargs)
        replay.head_ready = True
        return loss, top


def bind_cached_replay_output(edges, engine, *, precision):
    if precision not in COMPILED_CACHED_REPLAY_CONTRACTS:
        return edges
    if type(edges) is not CachedAffineDeviceEdges or edges.norm_owners:
        raise ValueError('cached replay requires a fresh prepared compiled-affine head')
    result = CachedReplayDeviceEdges(**{item.name: getattr(edges, item.name) for item in fields(CachedAffineDeviceEdges)})
    result.bind_cached_replay(engine.compiled_replay_owner)
    return result
