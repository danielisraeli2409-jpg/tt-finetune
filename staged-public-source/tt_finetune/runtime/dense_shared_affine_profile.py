"""Explicit shared-affine/interleaved Original-TT contract, not model support.

Select from actual semantics/physical buckets; AUTO and other numerical owners
remain unchanged. CPU admission must never instantiate this XLA-only profile.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import math

import torch

from .dense_shared_input_backward_observation import observe_shared_input_backward

CONTRACT = 'architecture_safe_compiled_tt_shared_affine_interleaved_arrivals_v1'
ARRIVALS = (('mlp_up', 'adapter'), ('mlp_up', 'base'), ('qkv', 'adapter'), ('qkv', 'base'))
SHARED_OUTPUT_GRADIENT = 'shared_output_gradient_frozen_and_adapter_input_adjoint_v1'


def shared_input_projection_group(layer, tokens, *, batch_size=1, roles=('qkv', 'mlp_up')):
    """Actual common-normalized-input matmul group, including mixed base bias.

    A biased base is a linear, not a matmul candidate. At unity scale the
    unbiased bases and ALL A projections remain common-LHS matmul candidates.
    The compiler fuses at least three candidates up to its represented width.
    This helper is meaningful only with the observed shared-affine input owner;
    matching shapes alone never establishes that two operands share an input.
    """
    from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
    from .dense_batch_geometry import compiled_parallel_scale_candidate
    if (not isinstance(roles, tuple) or len(roles) < 2 or len(set(roles)) != len(roles)
            or any(not isinstance(role, str) or not role for role in roles)):
        raise ValueError('shared input group needs distinct actual semantic projection roles')
    projections = tuple(layer.projection(role) for role in roles)
    if roles != ('qkv', 'mlp_up') and any(p.bias is not None for p in projections):
        raise ValueError('expanded shared input group requires represented unbiased projections')
    if (type(tokens) is not int or tokens <= 0 or tokens % 32
            or len({p.weight_out_in.shape[1] for p in projections}) != 1
            or any(type(p.logical_rank) is not int or p.logical_rank <= 0
                or not compiled_parallel_scale_candidate(p.lora_scale,batch_size) or any(n <= 0 or n % 32 for n in p.weight_out_in.shape)
                for p in projections)):
        raise ValueError('shared input group requires actual tiled unity-scale common-input owners')
    logical = sum(p.logical_rank for p in projections) + sum(
        p.weight_out_in.shape[0] for p in projections if p.bias is None)
    candidates = len(projections) + sum(p.bias is None for p in projections)
    fused = candidates >= 3 and logical <= 262144
    width = (logical + 31) // 32 * 32
    members = []
    for role, p in zip(roles, projections, strict=True):
        outputs, inputs = p.weight_out_in.shape
        base_columns = width if fused and p.bias is None else outputs
        rank_columns = width if fused else p.logical_rank
        phase = lambda columns: interleaved_matmul_k_phase(rows=tokens, reduction=inputs, columns=columns)
        members.append(dict(role=role, base_has_bias=p.bias is not None,
            reference_base_columns=base_columns, reference_rank_columns=rank_columns,
            isolated_base_k_phase=phase(outputs), selected_base_k_phase=phase(base_columns),
            isolated_rank_k_phase=phase(p.logical_rank), selected_rank_k_phase=phase(rank_columns)))
    return dict(contract=('observed_shared_input_mixed_bias_unity_projection_group_v1'
            if all(p.lora_scale==1. for p in projections) else 'observed_batched_shared_input_mixed_bias_projection_group_v2'),
        matmul_candidates=candidates, matmul_logical_columns=logical,
        matmul_reference_columns=width if fused else None, compiler_group_selected=fused,
        changes_default_phases=any(m['isolated_base_k_phase'] != m['selected_base_k_phase']
            or m['isolated_rank_k_phase'] != m['selected_rank_k_phase'] for m in members), members=members,
        **(dict(physical_batch_size=batch_size,projection_scales=[p.lora_scale for p in projections],
            actual_batched_result_views_before_scale=True) if any(p.lora_scale!=1. for p in projections) else {}))


def shared_output_gradient_group(layer, tokens, *, roles=('o', 'mlp_down'), batch_size=1):
    """Original-TT parallel-block O/down input-adjoint reduction context.

    Both projections consume the same output gradient. At the represented
    unity BF16 scale their frozen and ``dY @ B`` rank matmuls form the shared group.
    The selected caller establishes the actual parallel/shared-gradient
    contract and supplies its semantic projection roles. Do not infer groups
    for unrelated, sequential or non-unity callers from matching shapes.
    """
    from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
    if (not isinstance(roles,tuple) or len(roles)!=2 or len(set(roles))!=2
            or any(not isinstance(role,str) or not role for role in roles)):
        raise ValueError('shared output-gradient group needs two distinct actual projection roles')
    projections = tuple(layer.projection(role) for role in roles)
    from .dense_batch_geometry import compiled_parallel_scale_candidate
    if (any(p.lora_scale!=1. for p in projections)
            and all(compiled_parallel_scale_candidate(p.lora_scale,batch_size) for p in projections)):
        return _scaled_shared_output_gradient_group(projections,roles,tokens,batch_size)

    if (type(tokens) is not int or tokens <= 0 or tokens % 32
            or len({p.weight_out_in.shape[0] for p in projections}) != 1
            or any(type(p.logical_rank) is not int or p.logical_rank <= 0 or p.lora_scale != 1.
                or any(size <= 0 or size % 32 for size in p.weight_out_in.shape)
                for p in projections)):
        raise ValueError('shared output-gradient group needs actual tiled unity-scale parallel owners')
    logical = sum(p.weight_out_in.shape[1] + p.logical_rank for p in projections)
    if logical > 262144:
        raise ValueError('shared output-gradient group exceeds its represented compiler fusion width')
    width = (logical + 31) // 32 * 32
    members = []
    for role, projection in zip(roles, projections, strict=True):
        outputs, inputs = projection.weight_out_in.shape
        member = dict(role=role, input_features=inputs, output_features=outputs,
            logical_rank=projection.logical_rank,
            isolated_k_phase=interleaved_matmul_k_phase(rows=tokens,reduction=outputs,columns=inputs),
            selected_k_phase=interleaved_matmul_k_phase(rows=tokens,reduction=outputs,columns=width))
        rank_phase = interleaved_matmul_k_phase(rows=tokens,reduction=outputs,columns=projection.logical_rank)
        if rank_phase != member['selected_k_phase']:
            # Only changed geometries acquire new numerical/checkpoint
            # identity fields. Historical R8/R32 metadata stays byte-for-byte.
            member.update(isolated_rank_gradient_k_phase=rank_phase,
                selected_rank_gradient_k_phase=member['selected_k_phase'],
                rank_gradient_reference_columns=width)
        members.append(member)
    return dict(contract=SHARED_OUTPUT_GRADIENT, logical_columns=logical,
        physical_reference_columns=width, members=members)



def _scaled_shared_output_gradient_group(projections,roles,tokens,batch_size):
    """Partition TWO actual parallel owners by their identical upstream.

    Frozen inputs share unscaled dY. Only unity adapters share that dY.
    Other rank inputs consume their existing BF16-scaled dY; at most two
    such matmuls cannot reach this compiler's three-candidate fusion gate.
    No concatenated operands or changed multiplication/addition are built.
    """
    from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
    if (type(tokens) is not int or tokens<=0 or tokens%32
            or type(batch_size) is not int or batch_size<=0
            or len({p.weight_out_in.shape[0] for p in projections})!=1
            or any(type(p.logical_rank) is not int or p.logical_rank<=0
                or any(n<=0 or n%32 for n in p.weight_out_in.shape) for p in projections)):
        raise ValueError('scaled shared-gradient groups require actual tiled parallel owners')
    import math
    import torch
    source_scales=tuple(float(torch.tensor(p.lora_scale,dtype=torch.bfloat16,device='cpu'))for p in projections)
    if any(not math.isfinite(value)or value<=0 for value in source_scales):
        raise ValueError('parallel shared-gradient source BF16 scale must remain positive finite')
    source_unity={id(p):value==1. for p,value in zip(projections,source_scales,strict=True)}
    common_logical=sum(p.weight_out_in.shape[1] for p in projections)+sum(
        p.logical_rank for p in projections if source_unity[id(p)])
    common_candidates=len(projections)+sum(source_unity[id(p)] for p in projections)
    fused=common_candidates>=3 and common_logical<=262144
    common_width=(common_logical+31)//32*32
    members=[]
    for role,p in zip(roles,projections,strict=True):
        outputs,inputs=p.weight_out_in.shape
        base_columns=common_width if fused else inputs
        rank_columns=common_width if fused and source_unity[id(p)] else p.logical_rank
        phase=lambda n:interleaved_matmul_k_phase(rows=tokens,reduction=outputs,columns=n)
        members.append(dict(role=role,input_features=inputs,output_features=outputs,
            logical_rank=p.logical_rank,lora_scale=p.lora_scale,source_BF16_scale=next(value for peer,value in zip(projections,source_scales,strict=True)if peer is p),
            base_gradient_reference_columns=base_columns,rank_gradient_reference_columns=rank_columns,
            isolated_k_phase=phase(inputs),selected_k_phase=phase(base_columns),
            isolated_rank_gradient_k_phase=phase(p.logical_rank),selected_rank_gradient_k_phase=phase(rank_columns),
            rank_upstream='unscaled_common_dY' if source_unity[id(p)] else 'existing_BF16_scaled_dY'))
    return dict(contract='scale_partitioned_parallel_shared_gradient_reduction_context_v2',
        logical_columns=sum(p.weight_out_in.shape[1]+p.logical_rank for p in projections),
        physical_reference_columns=common_width if fused else None,
        unscaled_common_logical_columns=common_logical,unscaled_common_candidates=common_candidates,
        unscaled_group_selected=fused,physical_batch_size=batch_size,members=members,
        scaled_rank_groups_below_three_candidate_threshold=True,actual_BF16_scalar_identity_groups=True)

def _relative(path, block):
    if not isinstance(path, str) or not path.startswith(block + '.'):
        raise ValueError('shared affine consumer is not a child of its actual block')
    return path[len(block) + 1:]


@dataclass(frozen=True, eq=False)
class SharedAffineSelection:
    canonical: object
    sequence_buckets: tuple[int, ...]
    observations: tuple
    output_contract: object
    additional_reserved_bytes: int
    base_estimated_device_bytes: int
    budget_bytes: int
    batch_size: int = 1
    physical_memory: dict | None = None

    def validate(self, canonical, sequence, *, batch_size=None):
        if (canonical is not self.canonical or sequence not in self.sequence_buckets
                or type(self.batch_size) is not int or self.batch_size<=0
                or batch_size is not None and batch_size!=self.batch_size):
            raise ValueError('shared affine selection changed canonical state or physical bucket')
        if len(self.observations) != len(canonical.layers):
            raise ValueError('shared affine selection requires every actual shared-input consumer')
        for observation, mapping in zip(self.observations, canonical.mapping.layers, strict=True):
            attributes = tuple((role, _relative(mapping.projection(role).path, mapping.path))
                for role in ('mlp_up', 'qkv'))
            if (observation.arrivals != ARRIVALS or getattr(observation,'batch_size',1)!=self.batch_size or observation.projection_attributes != attributes
                    or observation.normalization_attribute != _relative(mapping.input_norm_path, mapping.path)):
                raise ValueError('shared affine backward observation changed its actual mapped paths/arrivals')
        for layer in canonical.layers:
            shared_output_gradient_group(layer, self.batch_size*sequence, batch_size=self.batch_size)
            shared_input_projection_group(layer, self.batch_size*sequence, batch_size=self.batch_size)

    def _changed_input_groups(self):
        groups = [shared_input_projection_group(layer, self.batch_size*self.sequence_buckets[0], batch_size=self.batch_size)
            for layer in self.canonical.layers]
        # Old no-op geometries retain their exact provenance/checkpoint schema.
        return dict(shared_input_projection_groups=groups) if any(g['changes_default_phases'] for g in groups) else {}

    def provenance(self):
        return dict(contract=CONTRACT, requested_family='original_tt',
            physical_sequence_buckets=self.sequence_buckets,
            norm_owner='existing_explicit_compiled_affine_variance_mean_adjoint',
            shared_input_arrivals=ARRIVALS, actual_backward_observations=[o.provenance() for o in self.observations],
            shared_output_gradient_groups=[shared_output_gradient_group(layer, self.batch_size*self.sequence_buckets[0], batch_size=self.batch_size)
                for layer in self.canonical.layers],
            additional_reserved_bytes=self.additional_reserved_bytes,
            base_estimated_device_bytes=self.base_estimated_device_bytes, budget_bytes=self.budget_bytes,
            capacity_estimate_NOT_measured=True, selection_NOT_numerical_acceptance=True,
            numerical_accepted=False, lifecycle_accepted=False, **self._changed_input_groups(),
            **(dict(physical_batch_size=self.batch_size) if self.batch_size!=1 else {}),
            **(dict(memory=self.physical_memory) if self.physical_memory is not None else {}))

    def checkpoint_identity(self):
        return dict(contract=CONTRACT, physical_sequence_buckets=self.sequence_buckets,
            decoder_norm='existing_compiled_affine_caller_BF16',
            final_norm='existing_compiled_affine_caller_BF16_before_biased_linear_FP32_output',
            backward_observations=[o.provenance() for o in self.observations],
            shared_output_gradient_groups=[shared_output_gradient_group(layer, self.batch_size*self.sequence_buckets[0], batch_size=self.batch_size)
                for layer in self.canonical.layers],
            frozen_output=self.output_contract.provenance(),
            attention_position_activation_clip_optimizer='existing_unchanged_owners', **self._changed_input_groups(),
            **(dict(physical_batch_size=self.batch_size) if self.batch_size!=1 else {}))


def select_shared_affine_profile(canonical, *, model, requested_family, sequence_buckets,
        device, batch_size, attention_contracts, output_contract, base_estimated_device_bytes,
        other_numerical_contract=None, dropout_controller=None, budget_bytes=None):
    d = canonical.architecture
    if (requested_family != 'original_tt' or torch.device(device).type != 'xla'
            or other_numerical_contract is not None or dropout_controller is not None
            or d.norm_kind != 'layer_norm' or d.block_norm_placement != 'parallel_pre_norm'
            or d.mlp_kind != 'ordinary' or d.mlp_activation != 'gelu_new'
            or d.attention_qk_norm is not None or canonical.global_projections or d.moe is not None):
        return None
    buckets = tuple(sequence_buckets)
    # One actually observed physical bucket. Multiple buckets need separately
    # represented attention/position observations, not extrapolation from one.
    if (type(batch_size) is not int or batch_size <= 0 or len(buckets) != 1
            or type(buckets[0]) is not int or buckets[0] <= 0 or buckets[0] % 32
            or d.hidden_size % 32 or d.attention_heads != d.kv_heads
            or not d.rope.uses_rope or not 0 < d.rope.rotary_dimension <= d.head_dimension
            or d.rope.rotary_dimension % 2 or d.local_attention_layers or d.attention_window is not None):
        return None
    if batch_size!=1:
        from .dense_batch_geometry import compiled_shared_affine_batch_candidate
        from .public_attention_memory_policy import public_attention_memory_report
        if not compiled_shared_affine_batch_candidate(canonical,batch_size) or public_attention_memory_report() is None:
            return None
    from .dense_biased_causal_edges import DenseBiasedOutputContract
    if (not isinstance(output_contract, DenseBiasedOutputContract)
            or output_contract.output_dtype != torch.float32
            or output_contract.hidden_features != d.hidden_size
            or output_contract.vocabulary_size != canonical.lm_head_weight.shape[0]
            or canonical.lm_head_bias is None):
        return None
    if not canonical.layers or len(attention_contracts) != len(canonical.layers):
        raise ValueError('shared affine selection needs every actual attention consumer')
    from .dense_attention_semantics import DenseAttentionExecutionContract
    from .dense_batch_geometry import compiled_parallel_scale_candidate
    norms = [canonical.final_norm]
    for index, (layer, attention) in enumerate(zip(canonical.layers, attention_contracts, strict=True)):
        actual = d.for_layer(index)
        if (actual.block_norm_placement != d.block_norm_placement or actual.norm_kind != d.norm_kind
                or actual.mlp_kind != 'ordinary' or actual.mlp_activation != 'gelu_new'
                or actual.attention_heads != actual.kv_heads or actual.attention_qk_norm is not None
                or actual.rope != d.rope or actual.head_dimension != d.head_dimension
                or actual.local_attention_layers or actual.attention_window is not None or actual.moe is not None
                or layer.post_norm is not None or layer.query_norm is not None or layer.key_norm is not None
                or {p.role for p in layer.projections} != {'qkv', 'o', 'mlp_up', 'mlp_down'}
                or any(type(p.logical_rank) is not int or p.logical_rank <= 0
                    or not compiled_parallel_scale_candidate(p.lora_scale,batch_size) or p.source_storage_layout != 'out_in'
                    for p in layer.projections)
                or not isinstance(attention, DenseAttentionExecutionContract) or attention.algorithm != 'eager'
                or attention.query_scale_operations or attention.query_scale_phases
                or attention.probability_dropout is not None
                or any(value != torch.float32 for value in (attention.score_operand_dtype,
                    attention.score_output_dtype, attention.softmax_input_dtype, attention.softmax_output_dtype))
                or attention.probability_dtype != torch.bfloat16):
            return None
        position = dict(attention.position_provenance)
        if (position.get('contract') != 'actual_interleaved_bf16_input_fp32_table_caller_v1'
                or position.get('head_dimension') != actual.head_dimension
                or position.get('rotary_dimension') != actual.rope.rotary_dimension
                or position.get('observed_tokens') != buckets[0]
                or position.get('query_heads') != actual.attention_heads
                or position.get('kv_heads') != actual.kv_heads
                or not position.get('split_prefix_tail')):
            return None
        attention.requires_bounded_eager()
        norms.append(layer.input_norm)
    if any(norm is None or norm.kind != 'layer_norm' or norm.native_caller is not None
            or norm.weight is None or norm.bias is None or norm.weight.shape != (d.hidden_size,)
            or norm.bias.shape != norm.weight.shape or norm.weight.dtype != torch.bfloat16
            or norm.bias.dtype != norm.weight.dtype or norm.weight.requires_grad or norm.bias.requires_grad
            or norm.weight.device.type != 'cpu' or norm.bias.device.type != 'cpu'
            or not math.isfinite(norm.epsilon) or norm.epsilon <= 0 for norm in norms):
        return None
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    if (type(base_estimated_device_bytes) is not int or base_estimated_device_bytes <= 0
            or type(budget_bytes) is not int or budget_bytes <= 0):
        raise ValueError('shared affine profile requires positive base and budget estimates')
    # Conservative additional scratch for explicit compiled norm statistics and
    # final-head retirement; NOT a measured allocation or whole capacity proof.
    additional = 16 * batch_size * buckets[0] * d.hidden_size * (len(canonical.layers) + 1)
    if estimated_memory_rejected(base_estimated_device_bytes + additional,budget_bytes):
        raise MemoryError('shared affine estimated norm scratch exceeds device budget; NOT measured allocation proof')
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    for norm in norms:
        module = model.get_submodule(norm.path)
        if (type(module) not in (torch.nn.LayerNorm, StableLayerNorm)
                or module.forward.__func__ not in (torch.nn.LayerNorm.forward, StableLayerNorm.forward)
                or tuple(module.normalized_shape) != (d.hidden_size,) or module.eps != norm.epsilon):
            raise ValueError('shared affine profile requires actual standard/stable frozen norm callers')
    observations = []
    for mapping in canonical.mapping.layers:
        observation = observe_shared_input_backward(model.get_submodule(mapping.path),
            normalization_attribute=_relative(mapping.input_norm_path, mapping.path),
            projection_attributes={role: _relative(mapping.projection(role).path, mapping.path)
                for role in ('mlp_up', 'qkv')},
            hidden_dimension=d.hidden_size, rotary_dimension=d.rope.rotary_dimension,
            **(dict(batch_size=batch_size) if batch_size!=1 else {}))
        if observation.arrivals != ARRIVALS:
            raise ValueError('actual shared-input PEFT arrivals need a distinct represented schedule')
        observations.append(observation)
    result = SharedAffineSelection(canonical, buckets, tuple(observations), output_contract, additional,
        base_estimated_device_bytes, budget_bytes,**(dict(batch_size=batch_size) if batch_size!=1 else {}))
    result.validate(canonical, buckets[0])
    return result
