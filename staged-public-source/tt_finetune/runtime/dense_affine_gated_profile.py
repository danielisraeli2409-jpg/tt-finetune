"""Explicit affine/SwiGLU/subtile Original-TT profile, not model acceptance.

Actual semantics and physical buckets select this distinct numerical family.
AUTO and existing accepted families retain their old owners and constants.
Only frozen rotary constants cross the host; evolved training stays on device.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import copy
import hashlib
import inspect
import math
from pathlib import Path

import torch

CONTRACT='architecture_safe_compiled_tt_affine_gated_subtile_replay_v1'
FRONTEND=dict(tt_legacy_compile=True,tt_use_aot_autograd=False,
    tt_enable_torch_fx_fusion_pass=False,enable_const_eval=True)


def frozen_words(value):
    value=value.detach().contiguous()
    return hashlib.sha256((str(value.dtype)+str(tuple(value.shape))).encode()
        +value.view(torch.uint8).numpy().tobytes()).hexdigest()


def additional_replay_bytes(canonical,tokens,*,attention_memory_policy=None,batch_size=1):
    """Conservative extra arenas, NOT measured capacity or base-state bytes."""
    if attention_memory_policy is not None:
        from .dense_two_axis_affine_gated_attention import CANDIDATE_POLICY
        from .dense_affine_gated_attention_memory import AffineGatedAttentionWorkspace
        from .dense_two_axis_eager_attention import TwoAxisEagerPlan
        if attention_memory_policy!=CANDIDATE_POLICY:
            raise ValueError('unknown affine gated replay memory policy')
        saved=frozen=serial=0
        for index in range(len(canonical.layers)):
            d=canonical.architecture.for_layer(index)
            workspace=AffineGatedAttentionWorkspace(TwoAxisEagerPlan(batch_size,d.attention_heads,tokens,
                (d.head_dimension+31)//32*32),d.head_dimension)
            frozen+=workspace.frozen_position_bytes;saved+=workspace.checkpoint_bytes
            serial=max(serial,workspace.destination_bytes+workspace.conversion_bytes)
        # Necessary compact-attention reservation only. Actual packing binds
        # norm/projection/update/loss/checkpoint lifetimes before device upload.
        # Do not sum serial layer scratch or reuse legacy full-P placeholders.
        return math.ceil(1.25*(frozen+saved+serial))
    if batch_size != 1:
        raise ValueError('legacy affine gated memory does not represent true batches')
    extra=0
    for index,layer in enumerate(canonical.layers):
        d=canonical.architecture.for_layer(index)
        extra+=12*d.attention_heads*tokens*tokens
        extra+=64*tokens*d.hidden_size+16*tokens*d.intermediate_size
        extra+=8*tokens*sum((p.logical_rank+31)//32*32 for p in layer.projections)
    extra+=16*tokens*canonical.lm_head_weight.shape[0]+32*tokens*canonical.architecture.hidden_size
    return math.ceil(extra*1.25)


@dataclass(frozen=True,eq=False)
class AffineGatedSelection:
    canonical: object
    sequence_buckets: tuple[int,...]
    additional_reserved_bytes: int
    base_estimated_device_bytes: int
    budget_bytes: int
    attention_memory_policy: str|None=None
    physical_memory: dict|None=None
    batch_size: int=1

    def validate(self,canonical,sequence,*,batch_size=None):
        if (canonical is not self.canonical or sequence not in self.sequence_buckets
                or (batch_size is not None and (type(batch_size) is not int or batch_size!=self.batch_size))):
            raise ValueError('affine gated selection changed canonical state or physical bucket')

    def provenance(self):
        result=dict(contract=CONTRACT,requested_family='original_tt',
            physical_sequence_buckets=self.sequence_buckets,
            additional_reserved_bytes=self.additional_reserved_bytes,
            base_estimated_device_bytes=self.base_estimated_device_bytes,budget_bytes=self.budget_bytes,
            total_estimated_device_bytes=self.base_estimated_device_bytes+self.additional_reserved_bytes,
            capacity_estimate_NOT_measured=True,selection_NOT_numerical_acceptance=True,
            numerical_accepted=False,lifecycle_accepted=False)
        if self.attention_memory_policy is not None:
            result.update(attention_memory_policy=self.attention_memory_policy,
                selected_owned_memory=self.physical_memory)
        if self.batch_size != 1:
            result['physical_batch_size']=self.batch_size
        return result

    def checkpoint_identity(self,frozen):
        return dict(contract=CONTRACT,physical_sequence_buckets=self.sequence_buckets,
            **(dict(physical_batch_size=self.batch_size) if self.batch_size!=1 else {}),
            frontend=dict(FRONTEND),frozen_position=frozen,
            reported_attention='SDK_BF16',replay_attention='SDK_BF16_plus_separate_FP32_probability',
            block_norm='emitted_affine_variance_mean_caller_BF16',
            final_norm='emitted_affine_variance_mean_consumer_BF16',
            final_raw='generation_checked_NOT_adjacent_norm_input',
            branch_arrival='UP_GATE_then_V_K_Q_adapter_first_norm_then_residual')


def affine_gated_topology(descriptor):
    """Descriptor-level scope. The loaded owner verifies actual callsites and state."""
    d = descriptor
    return (d.block_norm_placement == "sequential_pre_norm" and d.norm_kind == "layer_norm"
            and d.mlp_kind == "swiglu" and d.mlp_activation == "silu" and d.gate_up_layout == "separate"
            and d.qkv_projection_layout == "separate" and d.attention_qk_norm is None
            and d.head_dimension in (64, 80) and d.attention_heads == d.kv_heads
            and d.rope.uses_rope and 0 < d.rope.rotary_dimension < 32 and not d.rope.rotary_dimension % 2
            and not d.local_attention_layers and d.attention_window is None and d.moe is None)


def select_affine_gated_profile(canonical,*,requested_family,sequence_buckets,device,batch_size,
        attention_contracts,base_estimated_device_bytes,other_numerical_contract=None,
        dropout_controller=None,budget_bytes=None):
    d=canonical.architecture
    if (requested_family!='original_tt' or torch.device(device).type!='xla'
            or other_numerical_contract is not None or dropout_controller is not None
            or not affine_gated_topology(d) or canonical.global_projections):
        return None
    buckets=tuple(sequence_buckets)
    from .dense_two_axis_affine_gated_attention import (
        configured_affine_gated_memory_policy,affine_gated_sequence_matches,CANDIDATE_POLICY)
    compact=configured_affine_gated_memory_policy()==CANDIDATE_POLICY
    from .dense_batch_geometry import compiled_affine_gated_batch_candidate
    if (not compiled_affine_gated_batch_candidate(canonical,batch_size)
            or not affine_gated_sequence_matches(buckets, batch_size=batch_size)
            or canonical.lm_head_bias is not None):
        return None
    if not canonical.layers or len(attention_contracts)!=len(canonical.layers):
        raise ValueError('affine gated profile requires every actual attention consumer')
    from .dense_attention_semantics import DenseAttentionExecutionContract
    norms=[canonical.final_norm]
    for index,(layer,attention) in enumerate(zip(canonical.layers,attention_contracts,strict=True)):
        actual=d.for_layer(index)
        if (actual.block_norm_placement!=d.block_norm_placement or actual.norm_kind!=d.norm_kind
                or actual.head_dimension!=d.head_dimension or actual.attention_heads!=actual.kv_heads
                or actual.attention_qk_norm is not None or actual.mlp_kind!='swiglu'
                or actual.mlp_activation!='silu' or actual.gate_up_layout!='separate'
                or actual.rope!=d.rope or actual.local_attention_layers or actual.attention_window is not None
                or actual.moe is not None or layer.query_norm is not None or layer.key_norm is not None
                or {p.role for p in layer.projections}!={'q','k','v','o','gate','up','down'}
                or any((not compact and (p.logical_rank!=8 or p.lora_scale!=1.))
                    or type(p.logical_rank) is not int or p.logical_rank<=0
                    or not math.isfinite(p.lora_scale) or p.lora_scale<=0 for p in layer.projections)
                or not isinstance(attention,DenseAttentionExecutionContract) or attention.algorithm!='sdpa'
                or attention.score_scale!=d.head_dimension**-.5 or attention.query_scale_operations
                or attention.query_scale_phases or attention.score_scale_operations or attention.position_provenance
                or attention.probability_dropout is not None):
            return None
        attention.requires_streamed_sdpa()
        norms.extend((layer.input_norm,layer.post_norm))
    if any(n is None or n.kind!='layer_norm' or n.native_caller is not None or n.weight is None or n.bias is None
            or n.weight.shape!=(d.hidden_size,) or n.bias.shape!=n.weight.shape
            or n.weight.dtype!=torch.bfloat16 or n.bias.dtype!=n.weight.dtype
            or n.weight.requires_grad or n.bias.requires_grad or not math.isfinite(n.epsilon) or n.epsilon<=0
            for n in norms):
        return None
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes=HardwareCapabilities().dram_bytes
    if (type(base_estimated_device_bytes) is not int or base_estimated_device_bytes<=0
            or type(budget_bytes) is not int or budget_bytes<=0):
        raise ValueError('affine gated profile requires positive base and budget estimates')
    policy=CANDIDATE_POLICY if compact else None
    extra=max(additional_replay_bytes(canonical,s,attention_memory_policy=policy,batch_size=batch_size) for s in buckets)
    if estimated_memory_rejected(base_estimated_device_bytes+extra,budget_bytes):
        raise MemoryError('affine gated replay estimated arena budget exceeds device budget; NOT measured allocation proof')
    return AffineGatedSelection(canonical,buckets,extra,base_estimated_device_bytes,budget_bytes,
        attention_memory_policy=policy,batch_size=batch_size)


def expanded_frozen_forward(rotary,hidden,*,rotary_width,physical_dimension):
    if not 0<rotary_width<physical_dimension or physical_dimension%32:
        raise ValueError('compiled frozen transport requires actual partial/tiled geometry')
    ids=torch.arange(hidden.shape[1],device=hidden.device).unsqueeze(0)
    cosine,sine=rotary(hidden,ids)
    if (cosine.shape!=(1,hidden.shape[1],rotary_width) or sine.shape!=cosine.shape
            or cosine.dtype!=hidden.dtype or sine.dtype!=cosine.dtype):
        raise ValueError('actual frozen rotary producer changed its output ABI')
    count=physical_dimension//math.gcd(physical_dimension,rotary_width)
    return torch.cat((cosine,)*count,-1),torch.cat((sine,)*count,-1)


def compile_affine_gated_rotary_tables(rotary, hidden, *, descriptor, device):
    """Run the original frozen partial-RoPE producer on the actual compiler lane."""
    from native_engine.compile_context import original_frozen_position_options
    from .segmented_resident_engine import _device_data_leaves

    class Producer(torch.nn.Module):
        def __init__(self, actual):
            super().__init__()
            self.rotary = copy.deepcopy(actual)

        def forward(self, value):
            return expanded_frozen_forward(self.rotary, value,
                rotary_width=descriptor.rope.rotary_dimension,
                physical_dimension=(descriptor.head_dimension + 31) // 32 * 32)

    producer = Producer(rotary).to(device=device)
    seed, = _device_data_leaves((hidden.to(device),), allow_materialized_aliases=True)
    with original_frozen_position_options(descriptor.to_dict()), torch.no_grad():
        compiled = torch.compile(producer, backend="tt", options=dict(FRONTEND))
        outputs = _device_data_leaves(tuple(compiled(seed)), allow_materialized_aliases=True)
        return tuple(value.cpu().contiguous() for value in outputs)


def compiled_affine_gated_rotary_provider(model,selection,previous,*,device,materialize=None):
    """Evaluate a tiny actual frozen producer; never a decoder/reference model."""
    from .execution_runtime import _rotary_owner
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    if not isinstance(selection,AffineGatedSelection) or not callable(previous) or torch.device(device).type!='xla':
        raise ValueError('compiled partial provider requires its selected physical XLA profile')
    canonical=selection.canonical;d=canonical.architecture
    for norm in (canonical.final_norm,*[n for layer in canonical.layers for n in (layer.input_norm,layer.post_norm)]):
        module=model.get_submodule(norm.path)
        if type(module) not in (torch.nn.LayerNorm,StableLayerNorm):
            raise ValueError('affine gated profile requires actual standard/stable affine norm semantics')
    actual=_rotary_owner(model,canonical.mapping.decoder_path)
    if (actual.inv_freq.device.type!='cpu' or actual.inv_freq.dtype!=torch.bfloat16
            or actual.inv_freq.shape!=(d.rope.rotary_dimension//2,)
            or getattr(actual,'attention_scaling',None)!=1. or getattr(actual,'rope_type',None)!='default'):
        raise ValueError('compiled partial producer needs immutable BF16/default/unit-amplitude frequencies')
    original=frozen_words(actual.inv_freq);cache={};table_hashes={}
    for sequence in selection.sequence_buckets:
        frozen=copy.deepcopy(actual)
        hidden=torch.zeros((1,sequence,d.hidden_size),dtype=torch.bfloat16)
        with torch.no_grad():expected=frozen(hidden,torch.arange(sequence).reshape(1,sequence))
        prior=previous(sequence)
        if any(frozen_words(a)!=frozen_words(b) for a,b in zip(expected,prior,strict=True)):
            raise ValueError('compiled partial producer changed the actual native frozen input grammar')
        if materialize is None:
            hosts = compile_affine_gated_rotary_tables(frozen, hidden, descriptor=d, device=device)
            width = math.lcm((d.head_dimension + 31) // 32 * 32, d.rope.rotary_dimension)
        else:
            hosts = materialize(frozen, descriptor=d, tokens=sequence, batch_size=selection.batch_size)
            width = d.rope.rotary_dimension
        if (len(hosts) != 2 or any(v.device.type != "cpu" or v.dtype != torch.bfloat16
                or v.shape != (1, sequence, width) or not bool(v.isfinite().all()) for v in hosts)
                or frozen_words(actual.inv_freq) != original):
            raise RuntimeError('compiled frozen tables are nonfinite or actual frequencies mutated')
        cache[sequence]=tuple(v[...,:d.rope.rotary_dimension].contiguous() for v in hosts)
        table_hashes[sequence]=[frozen_words(v) for v in cache[sequence]]
    source=inspect.getfile(type(actual))
    identity=dict(actual_module_source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        actual_BF16_frequency_sha256=original,table_word_sha256=table_hashes,
        rotary_width=d.rope.rotary_dimension,head_dimension=d.head_dimension,
        frozen_only_host_readback=True,evolved_host_training=False)
    if d.head_dimension%32:
        identity.update(physical_head_dimension=(d.head_dimension+31)//32*32,
            physical_padding_is_transport_not_scale=True)
    def tables(sequence):
        if sequence==32 and sequence not in cache:return previous(sequence)
        if sequence not in cache:raise ValueError('compiled partial tables requested outside the physical bucket plan')
        return cache[sequence]
    tables.profile_identity=identity
    return tables
