"""Versioned cached/shared-affine norm spelling of the compiled-TT contract.

Reuse the existing compiled affine owner, not a new normalization formula.
Only represented actual cached, parallel shared-norm, fused-gated consumers
select it. Selection is NOT model numerical or lifecycle acceptance. Legacy,
AUTO/CPU, other profiles and unrepresented physical geometries stay unchanged.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass, field, fields
import math

import torch

from .causal_lm import CausalLMDeviceEdges
from .dense_cached_split_attention import (COMPILED_CACHED_ALIGNED_POSITION, COMPILED_CACHED_AFFINE_NORM,
    COMPILED_CACHED_REPLAY_CONTRACTS)
from .dense_compiled_affine_norm import DenseCompiledAffineNorm
from .dense_native_norm_causal_edges import _NativeFinalNormFunction
from .dense_projection import DenseDestinations
from .dense_state import DenseNormState


def cached_affine_replay_candidate(descriptor, *, rank, batch_size, sequence_length):
    """Admit static candidates for the existing loaded cached-affine probes."""
    from .dense_aligned_partial_position import aligned_partial_split_contract

    d = descriptor
    return (rank == 8 and batch_size == 1 and sequence_length == 128
            and not d.layer_geometries and d.norm_kind == 'layer_norm'
            and d.block_norm_placement in ('sequential_pre_norm', 'parallel_pre_norm')
            and d.qkv_projection_layout == 'fused_linear' and d.mlp_kind == 'swiglu'
            and d.gate_up_layout == 'fused' and d.mlp_activation == 'silu'
            and d.attention_heads == d.kv_heads and d.rope.uses_rope
            and aligned_partial_split_contract(logical_dimension=d.head_dimension,
                physical_dimension=d.head_dimension, rotary_dimension=d.rope.rotary_dimension) is not None)


def _affine(norm, width):
    return (norm is not None and norm.kind == 'layer_norm' and norm.native_caller is None
        and norm.weight is not None and norm.bias is not None
        and norm.weight.shape == norm.bias.shape == (width,)
        and norm.weight.dtype == norm.bias.dtype == torch.bfloat16
        and not norm.weight.requires_grad and not norm.bias.requires_grad
        and math.isfinite(norm.epsilon) and norm.epsilon > 0)


def select_cached_affine_norm_precision(canonical, *, model, precision, requested_family, device,
        sequence_buckets, batch_size, base_estimated_device_bytes, budget_bytes=None):
    """Refine v2 only for the explicitly represented actual affine consumers."""
    if (precision != COMPILED_CACHED_ALIGNED_POSITION or requested_family != 'original_tt'
            or torch.device(device).type != 'xla' or type(batch_size) is not int or batch_size != 1
            or tuple(sequence_buckets) != (128,)):
        return precision
    d = canonical.architecture
    if (d.norm_kind != 'layer_norm' or d.block_norm_placement != 'parallel_pre_norm'
            or d.mlp_kind != 'swiglu' or d.gate_up_layout != 'fused' or d.mlp_activation != 'silu'
            or d.attention_qk_norm is not None or d.attention_heads != d.kv_heads
            or d.hidden_size % 32 or d.local_attention_layers or d.attention_window is not None
            or d.moe is not None or canonical.global_projections or canonical.lm_head_bias is not None
            or not canonical.layers or not _affine(canonical.final_norm, d.hidden_size)):
        return precision
    norms = [canonical.final_norm]
    for index, layer in enumerate(canonical.layers):
        actual = d.for_layer(index)
        if (actual.norm_kind != d.norm_kind or actual.block_norm_placement != d.block_norm_placement
                or actual.hidden_size != d.hidden_size or actual.mlp_kind != d.mlp_kind
                or actual.gate_up_layout != d.gate_up_layout or actual.mlp_activation != d.mlp_activation
                or actual.attention_qk_norm is not None or actual.attention_heads != actual.kv_heads
                or actual.local_attention_layers or actual.attention_window is not None or actual.moe is not None
                or layer.post_norm is not None or layer.query_norm is not None or layer.key_norm is not None
                or {p.role for p in layer.projections} != {'qkv', 'o', 'gate_up', 'down'}
                or any(p.logical_rank != 8 or p.lora_scale != 1. or p.bias is not None
                    or p.source_storage_layout != 'out_in' for p in layer.projections)
                or not _affine(layer.input_norm, d.hidden_size)):
            return precision
        norms.append(layer.input_norm)
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    for norm in norms:
        module = model.get_submodule(norm.path)
        if (not isinstance(module, (torch.nn.LayerNorm, StableLayerNorm))
                or module.forward.__func__ not in (torch.nn.LayerNorm.forward, StableLayerNorm.forward)
                or tuple(module.normalized_shape) != (d.hidden_size,) or module.eps != norm.epsilon):
            raise ValueError('cached affine precision requires actual standard/stable frozen norm callers')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    if (type(base_estimated_device_bytes) is not int or base_estimated_device_bytes <= 0
            or type(budget_bytes) is not int or budget_bytes <= 0):
        raise ValueError('cached affine precision requires positive base and device-budget estimates')
    additional = 16 * 128 * d.hidden_size * len(norms)
    if estimated_memory_rejected(base_estimated_device_bytes + additional,budget_bytes):
        raise MemoryError('cached affine estimated norm scratch exceeds device budget; NOT measured allocation proof')
    return COMPILED_CACHED_AFFINE_NORM


def prepare_cached_affine_layer_norms(layer):
    """One same-owner compiled norm; inherited layer backward is unchanged."""
    contract = layer.attention_execution_contract
    if getattr(contract, 'key_scalar_precision', None) not in (COMPILED_CACHED_AFFINE_NORM,
            *COMPILED_CACHED_REPLAY_CONTRACTS):
        return
    if (layer.numerical_contract is not None or layer.pending is not None or layer.tokens != 128
            or not layer.contract.parallel or layer.contract.attention_norm != 'input'
            or layer.contract.mlp_norm != 'input' or layer.post_norm
            or layer.gated_mlp is None or layer.native_norms or set(layer.norms) != {'input'}
            or not _affine(layer.layer.input_norm, layer.descriptor.hidden_size)):
        raise ValueError('cached affine decoder requires its actual idle shared-norm owner')
    layer.native_norms['input'] = DenseCompiledAffineNorm(layer.layer.input_norm,
        rows=layer.tokens, device=layer.device, destinations=layer.destinations,
        prefix='cached_compiled_affine.input', adjoint_boundary='caller')
    layer.norms.pop('input')


class _FinalNormOwner(DenseCompiledAffineNorm):
    @torch.no_grad()
    def backward(self, saved, gradient):
        result = super().backward(saved, gradient)
        self.calls['backward'] += 1
        return result


@dataclass(frozen=True)
class CachedAffineDeviceEdges(CausalLMDeviceEdges):
    norm_owners: dict = field(default_factory=dict, compare=False, repr=False)
    calls: dict = field(default_factory=lambda: dict(training_forward=0, backward=0, inference_forward=0),
        compare=False, repr=False)

    def final_norm(self, hidden):
        if (hidden.ndim != 3 or tuple(hidden.shape[:2]) != (1, 128)
                or hidden.shape[-1] != self.hidden_features or hidden.dtype != torch.bfloat16
                or hidden.device != self.lm_head_weight.device or self.final_norm_kind != 'layer_norm'
                or self.final_norm_bias is None):
            raise ValueError('cached affine final norm requires its actual B1/S128 BF16 head')
        if 128 not in self.norm_owners:
            state = DenseNormState('cached_final', 'layer_norm', self.final_norm_weight,
                self.final_norm_bias, self.final_norm_epsilon)
            owner = _FinalNormOwner(state, rows=128, device=hidden.device,
                destinations=DenseDestinations(hidden.device, namespace=(1 << 45) + 128),
                prefix='cached_compiled_affine.final', adjoint_boundary='caller')
            owner.calls = self.calls
            self.norm_owners[128] = owner
        self.calls['training_forward' if hidden.requires_grad and torch.is_grad_enabled() else 'inference_forward'] += 1
        return _NativeFinalNormFunction.apply(hidden, self.norm_owners[128])


def bind_cached_affine_output(edges, *, precision):
    if precision not in (COMPILED_CACHED_AFFINE_NORM, *COMPILED_CACHED_REPLAY_CONTRACTS):
        return edges
    if (type(edges) is not CausalLMDeviceEdges or edges.final_norm_kind != 'layer_norm'
            or edges.final_norm_weight is None or edges.final_norm_bias is None
            or edges.final_norm_weight.shape != edges.final_norm_bias.shape
            or edges.final_norm_weight.dtype != torch.bfloat16
            or edges.final_norm_bias.dtype != edges.final_norm_weight.dtype
            or edges.lm_head_weight.dtype != torch.bfloat16
            or edges.final_norm_weight.requires_grad or edges.final_norm_bias.requires_grad):
        raise ValueError('cached affine output requires its actual frozen unbiased BF16 causal edge')
    return CachedAffineDeviceEdges(**{item.name: getattr(edges, item.name) for item in fields(CausalLMDeviceEdges)})


def configured_cached_affine_provenance(engine, edges, *, precision, base_estimated_device_bytes):
    if precision not in (COMPILED_CACHED_AFFINE_NORM, *COMPILED_CACHED_REPLAY_CONTRACTS):
        return None
    layers = engine.chain.layers
    if (not layers or not isinstance(edges, CachedAffineDeviceEdges) or any(
            set(layer.native_norms) != {'input'} or type(layer.native_norms['input']) is not DenseCompiledAffineNorm
            or layer.norms for layer in layers)):
        raise ValueError('cached affine provenance requires every actual prepared decoder/final owner')
    return dict(contract=precision,
        actual_decoder_norm_owners=len(layers), final_owner_class=type(edges).__name__,
        final_actual_calls=edges.calls, final_calls_are_execution_counters_NOT_numerical_acceptance=True,
        additional_reserved_bytes=16 * 128 * engine.packed.canonical.architecture.hidden_size * (len(layers) + 1),
        base_estimated_device_bytes=base_estimated_device_bytes, capacity_estimate_NOT_measured=True,
        decoder_norm='existing_compiled_affine_caller_BF16', final_norm='existing_compiled_affine_caller_BF16',
        attention_projection_activation_backward_join_clip_optimizer='unchanged_existing_owners',
        selection_NOT_numerical_acceptance=True, numerical_accepted=False, lifecycle_accepted=False)
