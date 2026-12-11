"""Explicit raw-affine NORM profile, not whole-training reference equivalence.

Select only from actual frozen typed callers and an explicit original-TT
request. Versioned position/attention and observed unary primitive selection
remain separate from complete-training saved-word accuracy obligations.
"""
from dataclasses import dataclass,field,replace
import torch
from .dense_native_affine_layer_norm import require_bf16_affine_caller

CONTRACT='original_tt_raw_affine_norm_component_profile_v1'
FORWARD_CONTRACT='original_tt_raw_affine_aligned_partial_sdk_loss_observed_activation_profile_v3'
PROMOTED_AFFINE_CONTRACT='original_tt_raw_affine_FP32_adjoint_prefix_sdk_loss_observed_activation_profile_v4'
COMPILED_GQA_CONTRACT='original_tt_raw_affine_FP32_prefix_compiled_GQA_adjoint_profile_v5'
PROJECTION_ARRIVAL_CONTRACT='original_tt_raw_affine_compiled_GQA_observed_projection_arrivals_profile_v6'
DEVICE_AFFINE_CONTRACT='original_tt_raw_affine_compiled_GQA_device_prefix_observed_arrivals_profile_v7'


@dataclass(frozen=True)
class DenseRawAffineNormProfile:
    canonical: object = field(repr=False,compare=False)
    physical_sequence_buckets: tuple[int,...]
    norm_callers: tuple[tuple[str,str],...]
    aligned_partial_position_contract: str | None = None
    attention_contracts: tuple = ()
    projection_backward_observations: tuple = ()
    compact_gqa_geometry: bool = False
    prepared_forward_affines: tuple = field(default=(),repr=False,compare=False)
    physical_memory: dict | None = field(default=None,repr=False,compare=False)
    batch_size: int = 1

    @property
    def sdk_loss_forward(self):
        return self.aligned_partial_position_contract is not None

    @property
    def promoted_adjoint_affine(self):
        if not self.sdk_loss_forward:
            return False
        from .dense_raw_promoted_affine_norm import unit_offset_affine_caller
        norms=[self.canonical.final_norm]+[n for layer in self.canonical.layers for n in (layer.input_norm,layer.post_norm)]
        return all(unit_offset_affine_caller(norm.native_caller) for norm in norms)

    @property
    def compiled_gqa_adjoint(self):
        if not self.promoted_adjoint_affine:
            return False
        if self.batch_size != 1 and not self.compact_gqa_geometry:
            return False
        from .dense_sdk_loss_compiled_gqa import compiled_gqa_geometry_matches
        matcher=compiled_gqa_geometry_matches
        if self.compact_gqa_geometry:
            from .dense_two_axis_raw_gqa_attention import compact_raw_gqa_geometry_matches
            matcher=compact_raw_gqa_geometry_matches
        return all(matcher(query_heads=d.attention_heads,kv_heads=d.kv_heads,
            tokens=sequence,dimension=d.head_dimension,
            **(dict(batch_size=self.batch_size) if self.compact_gqa_geometry else {})) for sequence in self.physical_sequence_buckets
            for d in (self.canonical.architecture.for_layer(i) for i in range(len(self.canonical.layers))))

    def final_norm_provenance(self):
        """Bound factory selection for the lazily instantiated final owner."""
        result=dict(contract='explicit_raw_compiled_BF16_affine_FP32_var_mean_adjoint_v1',
            selected_by_bound_profile=True,actual_final_owner_instantiated_lazily=True)
        if self.promoted_adjoint_affine:
            from .dense_raw_promoted_affine_norm import CONTRACT as owner_contract
            result.update(contract=owner_contract,forward_affine_dtype='torch.bfloat16',
                adjoint_affine_dtype='torch.float32',
                adjoint_affine_prefix='widen_raw_BF16_weight_then_add_FP32_unit',
                frozen_prefix_prepared_once_on_host=True,no_evolving_host_arithmetic=True,
                default_fenced_raw_affine_owner_unchanged=True)
        if self.prepared_forward_affines:
            from .dense_raw_device_affine_norm import CONTRACT as device_contract
            result.update(frozen_prefix_prepared_once_on_host=False,
                frozen_forward_prefix_prepared_once_on_TT=True,
                frozen_forward_affine=dict(self.prepared_forward_affines)[self.canonical.final_norm.path].provenance(),
                contract=device_contract,
                adjoint_affine_prefix='widen_actual_TT_BF16_forward_prefix_after_device_rounding',
                actual_CPU_constant_evaluation=False,historical_CPU_folded_FP32_unit_offset_owner_PRESERVED=True)
        if self.physical_memory is not None:
            result['checkpoint_lifetime_selection']=dict(
                schedule=self.physical_memory['replay_checkpoint_schedule'],
                physical_memory_contract=self.physical_memory['contract'],
                estimated_device_bytes=self.physical_memory['estimated_device_bytes'],
                unchanged_budget_bytes=self.physical_memory['budget_bytes'],
                numerical_or_physical_acceptance=False)
        return result

    def with_projection_backward(self,model):
        """Observe actual shared-input consumers; never guess from model names."""
        if not self.compiled_gqa_adjoint:
            return self
        if self.projection_backward_observations:
            raise ValueError('raw affine projection arrivals cannot be rebound')
        from .dense_separate_qkv_backward_observation import observe_separate_qkv_backward
        observations=[]
        for index,mapping in enumerate(self.canonical.mapping.layers):
            attributes={role:mapping.projection(role).path.removeprefix(mapping.attention_path+'.')
                for role in ('q','k','v')}
            d=self.canonical.architecture.for_layer(index)
            observations.append(observe_separate_qkv_backward(model.get_submodule(mapping.attention_path),
                projection_attributes=attributes,hidden_dimension=d.hidden_size,rotary_dimension=d.rope.rotary_dimension))
        result=replace(self,projection_backward_observations=tuple(observations))
        result.validate(self.canonical,self.physical_sequence_buckets[0])
        return result

    def validate(self,canonical,tokens):
        if (canonical is not self.canonical or tokens not in self.physical_sequence_buckets
                or type(self.batch_size) is not int or self.batch_size<=0):
            raise ValueError('raw affine profile belongs to a different canonical state or physical bucket')
        norms=[canonical.final_norm]+[norm for layer in canonical.layers for norm in (layer.input_norm,layer.post_norm)]
        actual=[]
        for norm in norms:
            if (norm is None or norm.kind!='layer_norm' or norm.weight is None or norm.native_caller is None
                    or norm.weight.dtype!=torch.bfloat16 or norm.weight.requires_grad
                    or norm.weight.device.type!='cpu' or norm.weight.shape!=(canonical.architecture.hidden_size,)
                    or norm.epsilon!=norm.native_caller.epsilon
                    or norm.bias is not None and (norm.bias.requires_grad or norm.bias.dtype!=torch.bfloat16
                        or norm.bias.device.type!='cpu' or norm.bias.shape!=norm.weight.shape)):
                raise ValueError('raw affine profile needs unchanged actual frozen BF16 norm state')
            caller=require_bf16_affine_caller(norm.native_caller)
            actual.append((norm.path,caller.sha256))
        if tuple(actual)!=self.norm_callers:
            raise ValueError('raw affine profile actual norm caller lineage changed')
        if self.prepared_forward_affines:
            from .dense_raw_frozen_affine import PreparedFrozenAffine
            if (not self.compiled_gqa_adjoint or not self.compact_gqa_geometry
                    or tuple(p for p,_ in self.prepared_forward_affines)!=tuple(n.path for n in norms)):
                raise ValueError('prepared affine prefixes require every actual compact RAW norm in order')
            for norm,(_,prepared) in zip(norms,self.prepared_forward_affines,strict=True):
                if not isinstance(prepared,PreparedFrozenAffine):
                    raise ValueError('raw affine profile needs typed prepared frozen prefix words')
                prepared.validate(norm.native_caller,norm.weight,norm.bias)
        if self.sdk_loss_forward and _sdk_partial_contract(canonical,self.attention_contracts)!=self.aligned_partial_position_contract:
            raise ValueError('raw affine SDK loss profile actual attention/position lineage changed')
        if self.projection_backward_observations:
            from .dense_separate_qkv_backward_observation import SeparateQKVBackwardObservation
            if not self.compiled_gqa_adjoint or len(self.projection_backward_observations)!=len(canonical.layers):
                raise ValueError('raw affine projection arrivals need every actual represented layer')
            for observed,mapping in zip(self.projection_backward_observations,canonical.mapping.layers,strict=True):
                attributes=tuple((role,mapping.projection(role).path.removeprefix(mapping.attention_path+'.'))
                    for role in ('q','k','v'))
                if not isinstance(observed,SeparateQKVBackwardObservation) or observed.projection_attributes!=attributes:
                    raise ValueError('raw affine projection arrivals differ from actual mapped paths')

    def validate_attention(self,layer,contract):
        if not self.sdk_loss_forward or contract!=self.attention_contracts[layer]:
            raise ValueError('raw affine SDK loss profile requires its actual observed attention consumer')

    def build(self,norm,*,rows,device,destinations,prefix):
        if (type(self.batch_size) is not int or self.batch_size<=0
                or type(rows) is not int or rows<=0 or rows%self.batch_size):
            raise ValueError('raw affine rows must preserve actual B*S geometry')
        self.validate(self.canonical,rows//self.batch_size)
        norms=[self.canonical.final_norm]+[n for layer in self.canonical.layers for n in (layer.input_norm,layer.post_norm)]
        if not any(norm is item for item in norms):
            raise ValueError('raw affine norm is not owned by this canonical profile')
        from .dense_raw_compiled_affine_norm import DenseRawCompiledAffineNorm
        owner=DenseRawCompiledAffineNorm
        if self.promoted_adjoint_affine:
            from .dense_raw_promoted_affine_norm import DenseRawPromotedAffineNorm
            owner=DenseRawPromotedAffineNorm
        prepared=dict(self.prepared_forward_affines).get(norm.path)
        if prepared is not None:
            from .dense_raw_device_affine_norm import DenseRawDeviceAffineNorm
            owner=DenseRawDeviceAffineNorm
        return owner(norm.native_caller,norm.weight,norm.bias,rows=rows,
            device=device,destinations=destinations,prefix=prefix,
            **(dict(prepared_frozen_affine=prepared) if prepared is not None else {}))

    def provenance(self):
        result=dict(contract=CONTRACT,scope='normalization_only_NOT_complete_training_reference_equivalence',
            physical_sequence_buckets=list(self.physical_sequence_buckets),
            norm_callers=[dict(path=path,caller_sha256=digest) for path,digest in self.norm_callers],
            forward_owner='fused_BF16_affine_layer_norm',backward_owner='original_FP32_variance_mean_adjoint',
            attention_activation_loss_clip_optimizer_owners_unchanged=True,
            original_TT_reference_NOT_modified=True,numerical_accepted=False,lifecycle_accepted=False)
        if self.batch_size!=1:
            result['physical_batch_size']=self.batch_size
        if self.sdk_loss_forward:
            result.pop('attention_activation_loss_clip_optimizer_owners_unchanged')
            result.update(contract=FORWARD_CONTRACT,
                scope='norm_position_SDK_loss_observed_activation_NOT_complete_training_reference_equivalence',
                aligned_partial_position_contract=self.aligned_partial_position_contract,
                attention_loss_forward='existing_TTNN_SDK_causal_SDPA',
                attention_adjoint_saved_forward='existing_owned_BF16_output_FP32_LSE',
                attention_backward_kernel_unchanged=True,loss_clip_optimizer_owners_unchanged=True,
                activation_selection='per_layer_actual_DAG; represented_rectifier_uses_literal_BF16_TT_primitives',
                configured_attention=[contract.provenance() for contract in self.attention_contracts])
        if self.promoted_adjoint_affine:
            result.update(contract=PROMOTED_AFFINE_CONTRACT,
                scope='norm_FP32_adjoint_affine_position_SDK_loss_observed_activation_NOT_complete_training_reference_equivalence',
                forward_affine_prefix_dtype='torch.bfloat16',adjoint_affine_prefix_dtype='torch.float32',
                adjoint_affine_prefix='actual_frozen_unit_offset_in_FP32_before_weighted_gradient',
                default_fenced_BF16_affine_profile_preserved=True)
        if self.compiled_gqa_adjoint:
            result.update(contract=COMPILED_GQA_CONTRACT,
                scope='explicit_raw_norm_position_SDK_loss_compiled_GQA_adjoint_NOT_whole_training_acceptance',
                attention_adjoint_saved_forward='existing_compiled_FP32_probability_BF16_key_expand_before_widen',
                attention_backward_kernel_unchanged=False,existing_attention_kernel_sources_unchanged=True,
                previous_SDK_loss_owned_FP32_LSE_profile_preserved=True,
                query_adjoint_boundary='BF16_before_inverse_partial_position')
        if self.projection_backward_observations:
            result.update(contract=PROJECTION_ARRIVAL_CONTRACT,
                projection_backward_arrivals=[dict(layer=index,**observation.provenance())
                    for index,observation in enumerate(self.projection_backward_observations)],
                projection_input_adjoint='observed_actual_shared_input_branch_arrivals',
                projection_kernel_sources_unchanged=True)
        if self.prepared_forward_affines:
            result.update(contract=DEVICE_AFFINE_CONTRACT,
                adjoint_affine_prefix='actual_TT_BF16_forward_prefix_then_FP32_widen',
                historical_CPU_folded_FP32_unit_offset_owner_PRESERVED=True)
            result['frozen_forward_affine_placement']=dict(
                actual_TT_BF16_prefix=True,CPU_constant_evaluation=False,
                FP32_adjoint_prefix_UNCHANGED=False,
                variance_mean_adjoint_scalar_formula_UNCHANGED=True,
                norms=[dict(path=path,**v.provenance()) for path,v in self.prepared_forward_affines])
        if self.physical_memory is not None:
            result['checkpoint_lifetime_selection']=dict(
                schedule=self.physical_memory['replay_checkpoint_schedule'],
                physical_memory_contract=self.physical_memory['contract'],
                estimated_device_bytes=self.physical_memory['estimated_device_bytes'],
                unchanged_budget_bytes=self.physical_memory['budget_bytes'],
                numerical_or_physical_acceptance=False)
        return result


def _sdk_partial_contract(canonical,attention_contracts):
    from .dense_attention_semantics import DenseAttentionExecutionContract
    from .dense_aligned_partial_position import aligned_partial_split_contract
    d=canonical.architecture
    if (not attention_contracts or len(attention_contracts)!=len(canonical.layers)
            or d.local_attention_layers or d.attention_window is not None or not d.rope.uses_rope):
        return None
    result=aligned_partial_split_contract(logical_dimension=d.head_dimension,
        physical_dimension=d.head_dimension,rotary_dimension=d.rope.rotary_dimension)
    if result is None:
        return None
    for index,contract in enumerate(attention_contracts):
        actual=d.for_layer(index)
        if (actual.head_dimension!=d.head_dimension or actual.rope.rotary_dimension!=d.rope.rotary_dimension
                or not isinstance(contract,DenseAttentionExecutionContract) or contract.algorithm!='sdpa'
                or contract.query_scale_phases or contract.query_scale_operations or contract.score_scale_operations
                or contract.score_scale!=actual.head_dimension**-.5 or contract.eager_mask_provenance
                or contract.position_provenance):
            return None
        try:
            contract.requires_streamed_sdpa()
        except ValueError:
            return None
    return result


def select_raw_affine_norm_profile(canonical,*,requested_family,sequence_buckets,device,
                                   other_numerical_contract=None,dropout_controller=None,attention_contracts=(),batch_size=1):
    if requested_family!='original_tt' or torch.device(device).type!='xla' or other_numerical_contract is not None:
        return None
    d=canonical.architecture
    buckets=tuple(sequence_buckets)
    from .dense_two_axis_raw_gqa_attention import configured_raw_gqa_memory_policy,CANDIDATE_POLICY
    compact=configured_raw_gqa_memory_policy()==CANDIDATE_POLICY
    if (type(batch_size) is not int or batch_size<=0 or batch_size!=1 and not compact
            or (buckets!=(128,) and not (compact and len(buckets)==1 and type(buckets[0]) is int
                and 128<=buckets[0]<2**31 and buckets[0]%32==0))
            or d.block_norm_placement!='sequential_pre_norm' or d.norm_kind!='layer_norm'
            or d.mlp_kind!='ordinary' or d.attention_qk_norm is not None or d.hidden_size%32
            or d.moe is not None or canonical.global_projections or dropout_controller is not None
            or not canonical.layers or canonical.lm_head_bias is not None
            or any(layer.query_norm is not None or layer.key_norm is not None for layer in canonical.layers)):
        return None
    norms=[canonical.final_norm]+[norm for layer in canonical.layers for norm in (layer.input_norm,layer.post_norm)]
    try:
        if any(norm is None or norm.native_caller is None for norm in norms):
            return None
        position=_sdk_partial_contract(canonical,attention_contracts)
        profile=DenseRawAffineNormProfile(canonical,buckets,
            tuple((norm.path,require_bf16_affine_caller(norm.native_caller).sha256) for norm in norms),
            position,tuple(attention_contracts) if position is not None else (),compact_gqa_geometry=compact,
            batch_size=batch_size)
        profile.validate(canonical,buckets[0])
        if (buckets!=(128,) or batch_size!=1) and not profile.compiled_gqa_adjoint:
            return None
    except (ValueError,NotImplementedError):
        return None
    return profile
