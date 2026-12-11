"""Explicit compiled frozen-score/affine owners, not model-name admission.

Preserve the direct baddbmm family and legacy quadratic reservations. Only an
explicitly selected, actually observed two-axis owner uses its separate linear
ownership ledger. Estimates never imply measured physical fit or acceptance.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass,fields
import math
import torch

CONTRACT='explicit_original_TT_frozen_baddbmm_affine_frontend_v1'
FROZEN_AFFINE_NORM_KIND = 'layer_norm'


def compiled_frozen_profile_matches(canonical,*,requested_family,device,frozen_score_observed,
        dropout_controller=None,other_numerical_contract=None):
    if (frozen_score_observed is not True or requested_family!='original_tt' or torch.device(device).type!='xla'
            or dropout_controller is not None or other_numerical_contract is not None):
        return False
    return compiled_frozen_semantics_match(canonical)


def compiled_frozen_semantics_match(canonical):
    """Construction candidate only; actual frozen consumer must bind later."""
    d=canonical.architecture
    if (d.norm_kind != FROZEN_AFFINE_NORM_KIND or d.block_norm_placement!='sequential_pre_norm'
            or d.attention_qk_norm is not None or d.mlp_kind!='ordinary'
            or d.moe is not None or canonical.global_projections or not canonical.layers):
        return False
    # The actual raw-QK frozen-score observer, not a legacy/default RoPE
    # metadata field, establishes the absence of a positional Q/K transform.
    norms=[canonical.final_norm]
    for i,layer in enumerate(canonical.layers):
        actual=d.for_layer(i)
        if (actual.attention_heads!=actual.kv_heads
                or {p.role for p in layer.projections}!={'qkv','o','mlp_up','mlp_down'}
                or layer.query_norm is not None or layer.key_norm is not None):
            return False
        norms.extend((layer.input_norm,layer.post_norm))
    return all(n is not None and n.kind=='layer_norm' and n.native_caller is None
        and n.weight is not None and n.bias is not None for n in norms)


def admit_compiled_frozen_memory(canonical,*,sequence_buckets,batch_size,
        base_estimated_device_bytes,budget_bytes=None,attention_observations=None):
    """Reserve all bucket-private scores/DPS/checkpoints BEFORE device upload."""
    buckets=tuple(sequence_buckets)
    if (type(batch_size) is not int or batch_size<=0 or not buckets
            or tuple(sorted(set(buckets)))!=buckets
            or any(type(s) is not int or s<=0 or s%32 for s in buckets)
            or type(base_estimated_device_bytes) is not int or base_estimated_device_bytes<=0):
        raise ValueError('compiled frozen profile needs actual B1/tiled or observed actual-B/tiled buckets and positive base estimate')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes=HardwareCapabilities().dram_bytes
    if type(budget_bytes) is not int or budget_bytes<=0:
        raise ValueError('compiled frozen budget must be a positive integer')
    from .dense_two_axis_frozen_score_attention import (
        compiled_frozen_score_attention_owner_class,DenseTwoAxisFrozenScoreAttention)
    if compiled_frozen_score_attention_owner_class() is DenseTwoAxisFrozenScoreAttention:
        from .dense_frozen_score_memory import admit_compact_frozen_memory
        from .dense_compiled_frozen_head import admit_unrounded_head_memory
        estimate=admit_compact_frozen_memory(canonical,buckets=buckets,batch_size=batch_size,
            base_estimated_device_bytes=base_estimated_device_bytes,budget_bytes=budget_bytes,
            observations=attention_observations)
        return admit_unrounded_head_memory(estimate,buckets=buckets,
            hidden_width=canonical.architecture.hidden_size,budget_bytes=budget_bytes,
            **(dict(batch_size=batch_size) if batch_size!=1 else {}))
    if batch_size!=1:
        raise ValueError('legacy frozen profile needs B1/tiled buckets; other batches require the bounded actual-batch owner and complete observations')
    persistent=transient=reserve=0
    for sequence in buckets:
        for i in range(len(canonical.layers)):
            actual=canonical.architecture.for_layer(i)
            scores=actual.attention_heads*sequence**2
            # Logical partial heads keep their actual TTNN operand shape;
            # allocator storage still occupies complete physical tiles.
            physical_dimension=(actual.head_dimension+31)//32*32
            vectors=actual.attention_heads*sequence*physical_dimension
            # FP32 QK/dQ/dK and BF16 PV/dV/dP destinations, plus saved
            # FP32 Q/K/P and BF16 V/P, and materialized transpose operands.
            persistent+=16*scores+32*vectors+2*sequence**2
            transient=max(transient,32*scores+24*vectors)
        reserve+=16*sequence*canonical.architecture.hidden_size*(len(canonical.layers)+1)
    total=base_estimated_device_bytes+persistent+transient+reserve
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('compiled frozen estimated physical buffers exceed budget; NOT measured capacity proof')
    estimate=dict(contract=CONTRACT,base_estimated_device_bytes=base_estimated_device_bytes,
        persistent_buffers_and_checkpoints_bytes=persistent,transient_peak_bytes=transient,
        affine_reserve_bytes=reserve,estimated_device_bytes=total,budget_bytes=budget_bytes,
        physical_sequence_buckets=list(buckets),physical_batch_size=batch_size,
        total_memory_NOT_sequence_bounded=True,estimate_NOT_measured_capacity=True,
        numerical_or_lifecycle_accepted=False)
    from .dense_compiled_frozen_head import admit_unrounded_head_memory
    return admit_unrounded_head_memory(estimate,buckets=buckets,
        hidden_width=canonical.architecture.hidden_size,budget_bytes=budget_bytes)


def bind_compiled_frozen_output(edges,*,sequence_buckets,batch_size=1):
    """Share the actual uploaded head; do not create a replay or duplicate model."""
    from .causal_lm import CausalLMDeviceEdges
    if (type(edges) is not CausalLMDeviceEdges or edges.final_norm_kind!='layer_norm'
            or edges.final_norm_weight is None or edges.final_norm_bias is None):
        raise ValueError('compiled frozen output requires its actual ordinary frozen affine edge')
    buckets=tuple(sequence_buckets)
    if (type(batch_size) is not int or batch_size<=0 or not buckets or tuple(sorted(set(buckets)))!=buckets
            or any(type(s) is not int or s<=0 or s%32 for s in buckets)):
        raise ValueError('compiled frozen output needs its admitted actual buckets')
    result=DenseCompiledFrozenDeviceEdges(**{f.name:getattr(edges,f.name) for f in fields(CausalLMDeviceEdges)},
        physical_batch_size=batch_size)
    result.admitted_buckets.update(buckets)
    if result.lm_head_weight.device.type=='xla':
        from .dense_compiled_head_contract import compile_frozen_head_caller
        for sequence in buckets:
            result.head_contracts[sequence]=compile_frozen_head_caller(result,rows=batch_size*sequence,
                **(dict(batch_size=batch_size) if batch_size!=1 else {}))
    return result


from dataclasses import field
from .causal_lm import CausalLMDeviceEdges


@dataclass(frozen=True)
class DenseCompiledFrozenDeviceEdges(CausalLMDeviceEdges):
    physical_batch_size:int=1
    norm_owners:dict=field(default_factory=dict,compare=False,repr=False)
    head_owners:dict=field(default_factory=dict,compare=False,repr=False)
    head_records:list=field(default_factory=list,compare=False,repr=False)
    head_contracts:dict=field(default_factory=dict,compare=False,repr=False)
    admitted_buckets:set=field(default_factory=set,compare=False,repr=False)

    def _norm_owner(self,hidden_states):
        from .dense_compiled_affine_caller import DenseCompiledAffineCallerNorm
        from .dense_state import DenseNormState
        from .dense_projection import DenseDestinations
        if (hidden_states.ndim!=3 or hidden_states.shape[0]!=self.physical_batch_size
                or hidden_states.shape[1] not in self.admitted_buckets
                or hidden_states.shape[-1]!=self.final_norm_weight.numel()
                or hidden_states.dtype!=torch.bfloat16 or hidden_states.device!=self.lm_head_weight.device):
            raise ValueError(f'compiled frozen final norm needs its admitted B{self.physical_batch_size} BF16 physical geometry')
        rows=math.prod(hidden_states.shape[:-1])
        if rows not in self.norm_owners:
            norm=DenseNormState('final','layer_norm',self.final_norm_weight,self.final_norm_bias,self.final_norm_epsilon)
            self.norm_owners[rows]=DenseCompiledAffineCallerNorm(norm,rows=rows,device=hidden_states.device,
                destinations=DenseDestinations(hidden_states.device,namespace=(1<<46)+rows),
                prefix='compiled_frozen_final',adjoint_boundary='consumer')
        return self.norm_owners[rows]

    def validate_idle(self):
        for owner in self.head_owners.values():owner.validate_idle()

    def final_norm(self,hidden_states):
        from .dense_native_norm_causal_edges import _NativeFinalNormFunction
        self.validate_idle()
        return _NativeFinalNormFunction.apply(hidden_states,self._norm_owner(hidden_states))

    def _coupled_norm_head_logits(self,hidden_states,*,save_backward=True):
        from .dense_compiled_frozen_head import DenseCompiledFrozenHead
        self.validate_idle()
        normalizer=self._norm_owner(hidden_states)
        rows=normalizer.rows
        if rows not in self.head_owners:
            self.head_owners[rows]=DenseCompiledFrozenHead(normalizer,self.lm_head_weight,records=self.head_records,
                **(dict(batch_size=self.physical_batch_size) if self.physical_batch_size!=1 else {}))
        return self.head_owners[rows].project(hidden_states,save_backward=save_backward)

    def _select_coupled_norm_head(self,hidden_states):
        self.validate_idle()
        if (hidden_states.ndim!=3 or hidden_states.shape[0]!=self.physical_batch_size
                or hidden_states.shape[1] not in self.admitted_buckets
                or hidden_states.shape[-1]!=self.final_norm_weight.numel()
                or hidden_states.dtype!=torch.bfloat16 or hidden_states.device!=self.lm_head_weight.device):
            raise ValueError(f'head caller selection changed actual admitted B{self.physical_batch_size} BF16 geometry')
        record=self.head_contracts.get(hidden_states.shape[1])
        if record is None or record.get('caller_dtype') not in ('bf16','f32'):
            raise RuntimeError('head caller lacks its actual compiler-elected precision contract')
        return self._coupled_norm_head_logits if record['caller_dtype']=='f32' else None

    def coupled_head_provenance(self):
        from .dense_compiled_head_contract import CONTRACT as head_contract
        return dict(contract=head_contract,physical_buckets=sorted(self.admitted_buckets),
            physical_batch_size=self.physical_batch_size,
            shared_BF16_frozen_head=True,FP32_weight_duplicate_bytes=0,
            reported_final_norm_BF16_unchanged=True,actual_head_caller='actual_compiler_election_per_physical_bucket',
            actual_compiler_elections=self.head_contracts,
            head_result='BF16',head_adjoint='BF16_matmul_then_existing_FP32_norm_owner',
            logits_destination='active_invocation_only',actual_owners=self.head_records,
            physical_peak='UNKNOWN',numerical_or_lifecycle_accepted=False)
