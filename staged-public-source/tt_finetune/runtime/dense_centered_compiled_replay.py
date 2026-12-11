"""Explicit full-TT centered/shared-norm replay, never a model-name policy.

Reported SDK/mask/split-root and rematerialized FP32 P@V/SiLU are distinct.
Query position stays FP32 in replay; Key and per-head K/V adjoints retain
their observed BF16 boundaries. The isolated-module FP32-after-GQA contract
is NOT this contract. Existing Qwen/other numerical owners are unchanged.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass,field
import math

import torch
from torch.nn import functional as F

from .dense_compiled_replay import DenseCompiledReplay,projection_adjoint_arrivals
from .dense_projection import DenseDestinations

CONTRACT='original_tt_centered_shared_norm_interleaved_nope_actual_module_frozen_replay_v3'
SAFE_STREAMED_CONTRACT='original_tt_centered_shared_norm_safe_streamed_reported_inputs_local_joint_v2'


def additional_centered_replay_bytes(canonical,tokens):
    """Conservative additional phase/checkpoint budget, not measured HBM use."""
    total=16*tokens*canonical.lm_head_weight.shape[0]
    for index,layer in enumerate(canonical.layers):
        d=canonical.architecture.for_layer(index)
        h,q,k,i=d.hidden_size,d.attention_heads*d.head_dimension,d.kv_heads*d.head_dimension,d.intermediate_size
        total+=12*d.attention_heads*tokens*tokens+32*tokens*(3*h+2*q+k)+16*tokens*i
        total+=8*tokens*sum((p.logical_rank+31)//32*32 for p in layer.projections)
    return math.ceil(total*1.25)


def centered_shared_forward_context(layer, tokens, *, batch_size=1):
    """Context for this explicit parallel shared-normalization contract.

    The caller establishes actual common input ownership. Q/K/V and gate/up
    cannot keep independent reference widths when the compiler groups all five.
    This changes only represented reduction phases, never physical tensor sizes.
    """
    from .dense_shared_affine_profile import shared_input_projection_group
    from tt_finetune.kernels.interleaved_matmul_contract import (
        shared_lhs_projection_widths, interleaved_matmul_k_phase)
    roles = ('q', 'k', 'v', 'gate', 'up')
    group = shared_input_projection_group(layer, tokens, batch_size=batch_size, roles=roles)
    previous = {}
    for subset in (roles[:3], roles[3:]):
        projections = tuple(layer.projection(role) for role in subset)
        if (len({p.logical_rank for p in projections}) != 1
                or len({p.lora_scale for p in projections}) != 1
                or any(p.bias is not None for p in projections)):
            raise ValueError('centered shared forward needs its actual unbiased rank/scale owners')
        widths = shared_lhs_projection_widths(
            output_features=tuple(p.weight_out_in.shape[0] for p in projections),
            logical_rank=projections[0].logical_rank, scale=projections[0].lora_scale,
            outer_result_reshape=batch_size != 1 and subset == roles[3:])
        for role, width in zip(subset, widths, strict=True):
            previous[role] = dict(base=width[0], rank=width[1])
    changed = []
    for member in group['members']:
        p = layer.projection(member['role'])
        phase = lambda columns: interleaved_matmul_k_phase(
            rows=tokens, reduction=p.weight_out_in.shape[1], columns=columns)
        if (phase(previous[member['role']]['base']) != member['selected_base_k_phase']
                or phase(previous[member['role']]['rank']) != member['selected_rank_k_phase']):
            changed.append(member['role'])
    if not changed:
        return None  # Preserve historical programs and checkpoint metadata exactly.
    return dict(**group, previous_reference_widths=previous,
        bound_phase_changed_roles=changed, actual_common_normalized_input=True)


@dataclass(frozen=True)
class CenteredReplaySelection:
    canonical: object
    sequence_buckets: tuple
    output_contract: object
    additional_reserved_bytes: int
    base_estimated_device_bytes: int
    budget_bytes: int
    frozen_position: object = None
    attention_memory_policy: str | None = None
    physical_memory: object = field(default=None,repr=False,compare=False)
    public_loss_policy: str | None = None
    resource_budget_contract: str | None = None
    batch_size: int = 1
    reference_attention_family: str | None = None

    @property
    def execution_contract(self):
        if self.reference_attention_family not in (None,'safe_streamed'):
            raise ValueError('unknown centered Original TT reference attention family')
        return SAFE_STREAMED_CONTRACT if self.reference_attention_family=='safe_streamed' else CONTRACT

    def validate(self,canonical,sequence):
        self.execution_contract
        if self.reference_attention_family=='safe_streamed' and self.attention_memory_policy is None:
            raise ValueError('centered safe reference needs its explicit bounded native owner')
        if canonical is not self.canonical or sequence not in self.sequence_buckets:
            raise ValueError('centered replay changed canonical state or actual physical bucket')
        if self.attention_memory_policy is not None:
            from .dense_two_axis_centered_attention import CANDIDATE_POLICY
            from .dense_centered_replay_memory import CONTRACT as memory_contract,SHARED_INPUT_CONTRACT
            from .public_bf16_nll_centered_memory import CONTRACT as bounded_loss_contract,STREAMED_CONTRACT,BATCHED_CONTRACT,require_selected_centered_budget
            memory=self.physical_memory
            if self.reference_attention_family=='safe_streamed' and (not isinstance(memory,dict)
                    or memory.get('reference_attention_family')!='safe_streamed'):
                raise ValueError('centered safe reference lost its physical workspace contract')
            if self.public_loss_policy is not None:
                if not isinstance(memory,dict):
                    raise ValueError('selected centered loss needs actual complete physical packing admission')
                require_selected_centered_budget(memory,self)
            legacy_budget_ok=(memory.get('device_budget_unchanged') is True
                if isinstance(memory,dict) and self.public_loss_policy is None else self.public_loss_policy is not None)
            if (self.attention_memory_policy!=CANDIDATE_POLICY or not isinstance(memory,dict)
                    or memory.get('contract') not in (memory_contract,SHARED_INPUT_CONTRACT,bounded_loss_contract,STREAMED_CONTRACT,BATCHED_CONTRACT)
                    or (memory.get('contract') in (bounded_loss_contract,STREAMED_CONTRACT,BATCHED_CONTRACT))!=(self.public_loss_policy is not None)
                    or memory.get('physical_sequence_buckets')!=list(self.sequence_buckets)
                    or memory.get('physical_batch_size')!=self.batch_size or memory.get('budget_bytes')!=self.budget_bytes
                    or not legacy_budget_ok
                    or type(memory.get('estimated_device_bytes')) is not int
                    or not memory_contract_valid(memory['estimated_device_bytes'],self.budget_bytes)
                    or self.base_estimated_device_bytes+self.additional_reserved_bytes!=memory['estimated_device_bytes']):
                raise ValueError('bounded centered replay requires actual complete physical packing admission')
            if memory['contract'] in (SHARED_INPUT_CONTRACT,bounded_loss_contract,STREAMED_CONTRACT,BATCHED_CONTRACT):
                from .dense_joint_checkpoint_lifetime import JOINT_INPUT_REPLAY_SCHEDULE,REPORTED_INPUT_REPLAY_SCHEDULE
                expected_schedule=(REPORTED_INPUT_REPLAY_SCHEDULE if self.reference_attention_family=='safe_streamed'
                    else JOINT_INPUT_REPLAY_SCHEDULE)
                from .dense_native_norm_causal_edges import LINEAR_ONLY_UPLOAD_CONTRACT
                if (memory.get('replay_checkpoint_schedule')!=expected_schedule
                        or memory.get('shared_literal_position_sources') is not True
                        or memory.get('position_sharing_during_construction') is not True
                        or memory.get('output_upload_contract')!=LINEAR_ONLY_UPLOAD_CONTRACT
                        or memory.get('uploaded_lm_head_transpose_reserve_bytes')!=0
                        or memory.get('unused_generic_BF16_rotary_upload_omitted') is not True
                        or memory.get('global_joint_replay_all_checkpoints_overlap_loss') is not False
                        or memory.get('protected_public_loss_reserve_NOT_reduced') is not (self.public_loss_policy is None)):
                    raise ValueError('centered compact admission lost its actual storage/lifetime schedule')

    def checkpoint_identity(self):
        result=dict(contract=self.execution_contract,physical_sequence_buckets=self.sequence_buckets,
            norm_callers=[n.native_caller.sha256 for n in
                (self.canonical.final_norm,*(layer.input_norm for layer in self.canonical.layers))],
            output=self.output_contract.provenance(),reported='explicit_BF16_mask_split_root_SDK_fused_SiLU',
            frozen_position=None if self.frozen_position is None else self.frozen_position.checkpoint_identity(),
            replay='FP32_Query_position_BF16_Key_position_FP32_PV_sigmoid_product',
            KV_terminal='BF16_per_head_BEFORE_complete_GQA_sum',
            shared_arrivals=('up.adapter','up.base','gate.adapter','gate.base',
                'v.adapter','v.base','k.adapter','k.base','q.adapter','q.base'))
        if self.attention_memory_policy is not None:
            result.update(attention_memory_policy=self.attention_memory_policy,attention_tile=[32,32],
                attention_checkpoint='six_linear_FP32_qs_ks_BF16_K_V_FP32_max_inverse',
                actual_completed_layer_cache_retirement=True)
            if self.physical_memory is not None and self.physical_memory.get('replay_checkpoint_schedule') is not None:
                result.update(physical_memory_contract=self.physical_memory['contract'],
                    replay_checkpoint_schedule=self.physical_memory['replay_checkpoint_schedule'],
                    shared_literal_position_sources=self.physical_memory['shared_literal_position_sources'],
                    output_upload_contract=self.physical_memory['output_upload_contract'])
        if self.public_loss_policy is not None:
            result.update(public_loss_policy=self.public_loss_policy,resource_budget_contract=self.resource_budget_contract)
        if self.batch_size!=1:
            result['physical_batch_size']=self.batch_size
        contexts=[]
        reported_partitions=[]
        for sequence in self.sequence_buckets:
            for layer in self.canonical.layers:
                context=centered_shared_forward_context(layer,self.batch_size*sequence,batch_size=self.batch_size)
                if context is not None:
                    contexts.append(dict(layer=layer.index,physical_sequence_length=sequence,**context))
                    from .dense_centered_forward_partition import first_reported_partition
                    partition=first_reported_partition(self,layer,context,sequence=sequence)
                    if partition is not None:reported_partitions.append(partition)
        if contexts:result['shared_forward_input_contexts']=contexts
        if reported_partitions:result['initial_reported_projection_partitions']=reported_partitions
        if self.reference_attention_family=='safe_streamed':
            result.update(reference_attention_family='safe_streamed',reference_query_chunk_tokens=128,
                reported='SDK_causal_original_scale_BF16_Q_K_V_fused_SiLU',
                replay='FP32_Query_BF16_Key_SDK_output_sigmoid_product',
                KV_terminal='FP32_GQA_then_FP32_Key_inverse_or_NoPE_BF16_and_BF16_V',
                attention_checkpoint='three_linear_FP32_Q_BF16_K_V',
                frozen_table_contract='actual_TT_BF16_rotary_tables_widened_for_FP32_position_products',
                initial_attention_query_checkpoint='retired_BF16_root_widened_FP32_transport',
                decoder_replay='one_local_joint_layer_from_each_actual_reported_input',
                local_joint_outputs_propagated_to_neighbors=False,final_hidden='actual_reported_decoder_output')
        return result

    def provenance(self):
        result=dict(**self.checkpoint_identity(),additional_reserved_bytes=self.additional_reserved_bytes,
            base_estimated_device_bytes=self.base_estimated_device_bytes,budget_bytes=self.budget_bytes,
            estimated_total_bytes=self.base_estimated_device_bytes+self.additional_reserved_bytes,
            capacity_estimate_NOT_measured=True,numerical_accepted=False,lifecycle_accepted=False)
        if self.attention_memory_policy is not None:
            result.update(complete_physical_packing_admission_required=True,
                preliminary_base_NOT_complete_memory=self.physical_memory is None,
                complete_physical_memory=self.physical_memory)
        return result


def select_centered_replay(canonical,*,norm_contract,device,sequence_buckets,batch_size,
        output_contract,base_estimated_device_bytes,budget_bytes=None,reference_attention_family=None):
    from .dense_centered_norm_contract import LITERAL_CONTRACT,centered_norm_checkpoint_identity
    from .dense_scalar_causal_edges import DenseScalarOutputContract
    if norm_contract is None or torch.device(device).type!='xla':
        return None
    if reference_attention_family not in (None,'safe_streamed'):
        raise ValueError('unknown centered Original TT reference attention family')
    if norm_contract!=LITERAL_CONTRACT:
        raise ValueError('centered replay cannot replace another normalization contract')
    centered_norm_checkpoint_identity(canonical,contract=norm_contract,sequence_buckets=tuple(sequence_buckets))
    d=canonical.architecture
    from .dense_two_axis_centered_attention import configured_memory_policy,CANDIDATE_POLICY,require_bounded_geometry
    bounded=configured_memory_policy()==CANDIDATE_POLICY
    if reference_attention_family=='safe_streamed' and not bounded:
        raise NotImplementedError('centered safe reference needs its two-axis native owner')
    buckets=tuple(sequence_buckets)
    geometry_valid=(len(buckets)==1 and type(buckets[0]) is int and 32<=buckets[0]<2**31
        and buckets[0]%32==0) if bounded else buckets==(128,)
    if (type(batch_size) is not int or batch_size<=0 or batch_size!=1 and not bounded or not geometry_valid
            or d.moe is not None or d.attention_qk_norm is not None
            or canonical.global_projections or canonical.lm_head_bias is not None
            or not isinstance(output_contract,DenseScalarOutputContract)
            or output_contract.hidden_features!=d.hidden_size
            or output_contract.vocabulary_size!=canonical.lm_head_weight.shape[0]):
        raise NotImplementedError('centered full-TT replay does not represent this actual head/geometry')
    for index,layer in enumerate(canonical.layers):
        actual=d.for_layer(index)
        if ((actual.head_dimension%32!=0 if bounded else actual.head_dimension!=128)
                or actual.attention_heads<=actual.kv_heads
                or actual.kv_heads<=0 or actual.attention_heads%actual.kv_heads
                or actual.mlp_kind!='swiglu' or actual.mlp_activation!='silu'
                or actual.gate_up_layout!='separate' or actual.attention_qk_norm is not None
                or {p.role for p in layer.projections}!={'q','k','v','o','gate','up','down'}
                or any((type(p.logical_rank) is not int or p.logical_rank <= 0 if bounded else p.logical_rank!=8)
                    or p.lora_scale!=1. or p.bias is not None for p in layer.projections)):
            raise NotImplementedError('centered compiled replay requires actual separate R8/unity/full-D128 GQA/SwiGLU')
        if bounded:
            require_bounded_geometry(tokens=buckets[0],dimension=actual.head_dimension,
                query_heads=actual.attention_heads,kv_heads=actual.kv_heads,batch_size=batch_size)
        else:
            from tt_finetune.kernels.native_composed_attention_autograd import _head_chunks
            _head_chunks(sequence=128,query_heads=actual.attention_heads,kv_heads=actual.kv_heads)
    _default_budget=budget_bytes is None
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes=HardwareCapabilities().dram_bytes
    from .public_bf16_nll_centered_memory import configured_centered_loss_policy,RESOURCE_CONTRACT
    public_loss_policy=configured_centered_loss_policy()
    if public_loss_policy is not None:
        if (not bounded or not output_contract.post_head_phases
                or any(phase[-1]!=torch.bfloat16 for phase in output_contract.post_head_phases)
                or not any(phase[0]!='cast' for phase in output_contract.post_head_phases)):
            raise NotImplementedError('bounded centered loss memory requires its actual BF16 post-head materialization')
        # This is a distinct explicit complete-accounting policy, NOT an
        # increase to HardwareCapabilities().dram_bytes or the public guard.
        # Explicit caller budgets remain restrictive; select the existing
        # public P150a guard only when the caller did not choose a budget.
        if _default_budget:
            from .memory_planner import P150A_GUARDED_DRAM_BYTES
            budget_bytes=P150A_GUARDED_DRAM_BYTES
        from .memory_planner import P150A_GUARDED_DRAM_BYTES
        if (type(budget_bytes) is not int or budget_bytes<=0
                or estimated_memory_rejected(budget_bytes,P150A_GUARDED_DRAM_BYTES)):
            raise ValueError('selected centered loss budget cannot exceed the unchanged public device guard')
    if (type(base_estimated_device_bytes) is not int or base_estimated_device_bytes<=0
            or type(budget_bytes) is not int or budget_bytes<=0):
        raise ValueError('centered replay needs explicit positive base/device memory estimates')
    # The bounded owner has no P/mask/arena reservation. Actual physical packing
    # must replace this preliminary architectural baseline before ANY upload.
    extra=0 if bounded else additional_centered_replay_bytes(canonical,128)
    if estimated_memory_rejected(base_estimated_device_bytes+extra,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: additional centered replay estimate; not measured HBM failure')
    return CenteredReplaySelection(canonical,buckets,output_contract,extra,
        base_estimated_device_bytes,budget_bytes,batch_size=batch_size,reference_attention_family=reference_attention_family,
        **(dict(attention_memory_policy=CANDIDATE_POLICY) if bounded else {}),
        **(dict(public_loss_policy=public_loss_policy,resource_budget_contract=RESOURCE_CONTRACT)
            if public_loss_policy is not None else {}))


class _PhaseDestinations(DenseDestinations):
    """One serial authority, disjoint reported/joint DPS names, shared frozen state."""
    def __init__(self,parent,profile):
        if not isinstance(parent,DenseDestinations):
            raise ValueError('phase destinations require the actual containing allocator')
        self.parent,self.profile=parent,profile
        self.device,self.namespace=parent.device,parent.namespace

    @property
    def values(self):
        return self.parent.values

    @property
    def compiled_expression_profile(self):
        return self.parent.compiled_expression_profile

    @property
    def scalar_boundary_retirement_enabled(self):
        return self.parent.scalar_boundary_retirement_enabled

    def enable_completed_scalar_retirement(self):
        return self.parent.enable_completed_scalar_retirement()

    def buffer(self,name,shape,dtype=torch.bfloat16):
        if self.profile.phase not in ('reported','joint'):
            raise RuntimeError('unowned centered replay allocation phase')
        return self.parent.buffer('centered.'+self.profile.phase+'.'+name,shape,dtype)

    def cached_buffers(self,names):
        return self.parent.cached_buffers(self._phase_names(names))

    def rebind_after_boundary(self,name,*,source,replacement,retired_tensors):
        mapped,=self._phase_names((name,))
        return self.parent.rebind_after_boundary(mapped,source=source,
            replacement=replacement,retired_tensors=retired_tensors)

    def release_after_boundary(self,names,*,retired_tensors):
        return self.parent.release_after_boundary(self._phase_names(names),
            retired_tensors=retired_tensors)

    def _phase_names(self,names):
        if self.profile.phase not in ('reported','joint'):
            raise RuntimeError('unowned centered replay allocation phase')
        return tuple('centered.'+self.profile.phase+'.'+name for name in names)

    def release_all_after_boundary(self,*,retired_tensors):
        # .values exposes the ONE containing allocator, including both phase
        # banks. These are already absolute names: never prefix them again.
        self._phase_names(())
        return self.parent.release_all_after_boundary(retired_tensors=retired_tensors)

    def boundary_release_provenance(self):return self.parent.boundary_release_provenance()


def _retire_bf16(position,value,*,name):
    if position.device.type=='cpu':
        return value.bfloat16()
    from .segmented_resident_engine import _device_data_leaves
    from tt_finetune.kernels.tt_lang_fp32_bf16_zero_sign import build_fp32_bf16_zero_sign
    rounded,=_device_data_leaves((value.bfloat16(),),allow_materialized_aliases=True)
    result=build_fp32_bf16_zero_sign(rows=value.shape[0],columns=value.shape[1])(
        value,rounded,position.destinations.buffer('centered.retire.'+name,value.shape))
    return _device_data_leaves((result,),allow_materialized_aliases=True)[0]


def interleaved_query_replay(position,projection,*,name):
    """Same source-promoted products/pairing, omit ONLY replay's absent BF16 cast."""
    from .dense_promoted_interleaved_position import DensePromotedInterleavedRowPosition
    if type(position) is not DensePromotedInterleavedRowPosition:
        raise ValueError('unrounded interleaved Query requires its actual typed position owner')
    rows=position.pack(projection,name=name)
    direct=position._wide(rows,'centered.'+name)
    swapped=position._wide(position._swap_bf16(rows,'centered.'+name),'centered.swap.'+name)
    rotated=position._fp32_binary(swapped,position.sign,operation='mul',name='centered.sign.'+name)
    a=position._fp32_binary(direct,position.cosine,operation='mul',name='centered.cos.'+name)
    b=position._fp32_binary(rotated,position.sine,operation='mul',name='centered.sin.'+name)
    return position._fp32_binary(a,b,operation='add',name='centered.sum.'+name)


def interleaved_query_inverse(position,gradient,*,name):
    """Existing zero-expanded pair/direct derivative with an FP32 incoming Query."""
    if (gradient.dtype!=torch.float32 or gradient.shape!=position.forward_plan.head_shape
            or gradient.device!=position.device):
        raise ValueError('centered replay Query inverse lost its FP32 row boundary')
    if position.device.type=='cpu':
        from .dense_promoted_interleaved_position import promoted_interleaved_backward
        return position.unpack(promoted_interleaved_backward(gradient,position.cosine,position.sine),name=name)
    from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
    from .segmented_resident_engine import _device_data_leaves
    term=position._fp32_binary(gradient,position.sine,operation='mul',name=name+'.sine')
    swapped=build_tt_lang_dense_column_permutation(rows=term.shape[0],columns=term.shape[1],
        order=tuple(i^1 for i in range(term.shape[1])),dtype=torch.float32)(term,
            position.destinations.buffer(name+'.inverse_pair',term.shape,torch.float32))
    swapped,=_device_data_leaves((swapped,),allow_materialized_aliases=True)
    signed=position._fp32_binary(swapped,position.inverse_sign,operation='mul',name=name+'.sign')
    joined=position._fp32_binary(signed,position.slice_zero,operation='add',name=name+'.slice_join')
    direct=position._fp32_binary(gradient,position.cosine,operation='mul',name=name+'.cosine')
    output=position._fp32_binary(direct,joined,operation='add',name=name+'.direct_join')
    return position.unpack(_retire_bf16(position,output,name=name),name=name)


class CenteredCompiledAttention:
    def __init__(self,original,profile):
        from .public_attention_memory_policy import require_two_axis_attention_owner
        require_two_axis_attention_owner(self)
        from .dense_promoted_interleaved_head_attention import DensePromotedInterleavedHeadAttention
        if type(original) is not DensePromotedInterleavedHeadAttention:
            raise ValueError('centered replay cannot replace another attention semantic')
        self.original,self.profile=original,profile
        t=original.tokens
        allowed=torch.arange(t)[:,None]>=torch.arange(t)[None,:]
        mask=torch.where(allowed,0.,-float('inf')).reshape(1,1,t,t)
        self.sdk_mask,self.probability_mask=profile.boundary((mask.bfloat16().to(original.device),mask.to(original.device)))

    def __getattr__(self,name):
        return getattr(self.original,name)

    @property
    def tensors(self):
        return (*self.original.tensors,self.sdk_mask,self.probability_mask)

    def rebind(self,mapping):
        self.original.rebind(mapping)
        self.sdk_mask,self.probability_mask=mapping[id(self.sdk_mask)],mapping[id(self.probability_mask)]

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        hq,hk,t,d=self.query_geometry.heads,self.kv_geometry.heads,self.tokens,self.query_geometry.logical_dimension
        if (scale!=self.scale or query.shape!=(1,t,hq,d) or key.shape!=(1,t,hk,d)
                or value.shape!=(1,hk,t,d) or any(x.dtype!=torch.bfloat16 or x.device!=self.device for x in (query,key,value))):
            raise ValueError('centered replay attention changed actual projected BF16 inputs')
        joint=self.profile.phase=='joint'
        rotary=self.bucket_contract.position is not None
        q=(interleaved_query_replay(self.query_position,query.reshape(t,hq*d),name='q')
            if joint and rotary else self.query_position.forward(query.reshape(t,hq*d),name='q'))
        k=self.key_position.forward(key.reshape(t,hk*d),name='k')
        v=self.value_transport.pack(value.transpose(1,2).reshape(t,hk*d),name='v')
        q,k,v=self.profile.boundary((q.reshape(1,hq,t,d),k.reshape(1,hk,t,d),v.reshape(1,hk,t,d)))
        if not joint:
            import tt_torch.custom_ops  # noqa: F401
            from .dense_compiled_attention import compiled_sdpa_loss_scale
            result=torch.ops.tt.scaled_dot_product_attention(q,k,v,self.sdk_mask,False,
                compiled_sdpa_loss_scale(scale,contract='compiled_tt_split_root_scale'))
        else:
            from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability,build_compiled_replay
            from tt_finetune.kernels.native_composed_attention_autograd import _head_chunks
            root=math.sqrt(scale)
            qs,ks=self.profile.boundary((q.float()*root,k.float()*root))
            expanded_k,expanded_v=self.profile.boundary((k.repeat_interleave(hq//hk,dim=1),v.repeat_interleave(hq//hk,dim=1)))
            expanded,=self.profile.boundary((expanded_k.float()*root,))
            p=build_compiled_probability(heads=hq,tokens=t,head_dimension=d)(qs,expanded,self.probability_mask,
                self.destinations.buffer('centered.probability',(1,hq,t,t),torch.float32))
            qs,ks,v,p=self.profile.boundary((qs,ks,v,p))
            chunks=_head_chunks(sequence=t,query_heads=hq,kv_heads=hk)
            arenas=tuple(self.destinations.buffer(f'centered.adjoint.{i}',((q1-q0+2*(k1-k0))*t,d),torch.float32)
                for i,(q0,q1,k0,k1) in enumerate(chunks))
            context.module_chunks,context.module_root=chunks,root
            context.centered_owner,context.centered_consumed=self,False
            context.save_for_backward(qs,ks,v,p,*arenas)
            product=build_compiled_replay(kind='probability_value',shape=(1,hq,t,d))
            result=product(p,expanded_v.float(),self.destinations.buffer('centered.value_fp32',(1,hq,t,d),torch.float32))
            result=_retire_bf16(self.query_position,result.reshape(hq*t,d),name='attention_output').reshape(1,hq,t,d)
        matrix=self.query_position.unpack(result.reshape(hq*t,d),name='centered.output')
        self.profile.attention_calls.append(dict(layer=self.profile.layer_indices[id(self.original)],phase=self.profile.phase,
            position='interleaved' if rotary else 'NoPE',reported_SDK=not joint,replay_FP32_PV=joint))
        return matrix.reshape(1,t,hq,d).transpose(1,2)

    @torch.no_grad()
    def backward(self,context,gradient):
        from .dense_module_compiled_replay import module_compiled_backward
        hq,hk,t,d=self.query_geometry.heads,self.kv_geometry.heads,self.tokens,self.query_geometry.logical_dimension
        if (getattr(context,'centered_owner',None) is not self or context.centered_consumed
                or gradient.shape!=(1,hq,t,d) or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise RuntimeError('centered attention lost its same-owner unconsumed replay checkpoint')
        packed=self.query_position.pack(gradient.transpose(1,2).reshape(t,hq*d),name='centered.dy')
        dq,dk,dv=module_compiled_backward(self,context,packed.reshape(1,hq,t,d))
        qm=(interleaved_query_inverse(self.query_position,dq,name='centered.dq')
            if self.bucket_contract.position is not None else
            self.query_position.unpack(_retire_bf16(self.query_position,dq,name='NoPE.dq'),name='centered.dq'))
        km=self.key_position.backward(dk.bfloat16(),name='centered.dk')
        vm=self.value_transport.unpack(dv.bfloat16(),name='centered.dv')
        context.centered_consumed=True
        return qm.reshape(1,t,hq,d),km.reshape(1,t,hk,d),vm.reshape(1,t,hk,d).transpose(1,2)


class CenteredCompiledReplay(DenseCompiledReplay):
    def __init__(self,engine,profile):
        self.engine,self.profile=engine,profile
        self.input_hidden=self.parameters=self.replay_hidden=self.float_top=None
        self.ready=self.head_ready=False
        self.replay_calls=0
        self.adjacent_norm_handoffs,self.branch_arrivals=[],[]
        for layer in engine.chain.layers:
            layer.compiled_replay_owner=self
        self.joint_checkpoint_lifetime=None
        memory=getattr(getattr(profile,'selection',None),'physical_memory',None)
        if memory is not None and memory.get('replay_checkpoint_schedule') is not None:
            self.joint_checkpoint_lifetime=self.build_checkpoint_lifetime(memory)

    def build_checkpoint_lifetime(self,memory):
        from .dense_joint_checkpoint_lifetime import DenseJointCheckpointLifetime,JOINT_INPUT_REPLAY_SCHEDULE
        if memory['replay_checkpoint_schedule']!=JOINT_INPUT_REPLAY_SCHEDULE:
            raise ValueError('unknown admitted centered joint replay checkpoint lifetime')
        return DenseJointCheckpointLifetime(self)

    def recompute_hidden(self,hidden):
        if self.profile.phase!='reported':
            raise RuntimeError('centered replay phase already active')
        self.profile.phase='joint'
        try:
            lifetime=self.joint_checkpoint_lifetime
            if lifetime is not None:
                lifetime.begin(hidden)
            result=super().recompute_hidden(hidden)
            if lifetime is not None:
                lifetime.finish(result)
            return result
        finally:
            self.profile.phase='reported'

    @torch.no_grad()
    def backward_layer(self,owner,gradient):
        from .dense_compiled_pre_norm_replay import backward_pre_norm_mlp
        if self.joint_checkpoint_lifetime is not None:
            self.joint_checkpoint_lifetime.materialize(owner)
        saved=owner.pending
        if (not self.ready or not self.head_ready or self.parameters is not self.engine.optimizer_state
                or saved is None or saved['generation']!=owner.generation):
            raise RuntimeError('centered adjoint lost its head/checkpoint/optimizer generation')
        post,named=backward_pre_norm_mlp(owner.gated_mlp,gradient)
        head,values=owner.projections['o'].backward(gradient,adapter_gradient_first=True)
        named.update(values)
        batch=getattr(owner,'batch_size',1)
        dq,dk,dv=owner.logical_head_attention.backward(saved['attention'],
            head.reshape(batch,owner.tokens//batch,owner.query_heads,owner.head_dimension).transpose(1,2))
        joined,values=projection_adjoint_arrivals(owner.projections,
            (('v',dv.transpose(1,2).reshape(owner.tokens,-1)),('k',dk.reshape(owner.tokens,-1)),
             ('q',dq.reshape(owner.tokens,-1))),post)
        named.update(values)
        dx=owner.native_norms[owner.contract.attention_norm].backward(saved['norms'][owner.contract.attention_norm],joined)
        dx=owner._add(gradient,dx,'centered.backward_input')
        owner.pending=None
        self.branch_arrivals.append(owner.layer.index)
        if owner is self.engine.chain.layers[0]:
            self.ready=self.head_ready=False
            self.input_hidden=self.parameters=self.replay_hidden=None
        return dx,named

    def provenance(self):
        result=dict(contract=self.profile.selection.execution_contract,replay_calls=self.replay_calls,backward_layers=list(self.branch_arrivals),
            one_optimizer_authority=True,one_backward_checkpoint_generation=True,
            no_raw_FP32_final_norm_handoff=True,numerical_accepted=False,lifecycle_accepted=False)
        if self.joint_checkpoint_lifetime is not None:
            result['joint_checkpoint_lifetime']=self.joint_checkpoint_lifetime.provenance()
        return result


@dataclass(frozen=True)
class CenteredReplayDeviceEdges:
    base: object
    profile: object

    def __getattr__(self,name):
        return getattr(self.base,name)

    def project_logits(self,hidden):
        raise NotImplementedError('centered compiled replay evaluation requires separate qualification')

    def loss_and_top_gradient(self,hidden,labels,*,loss_contract='public_logits',backward_hidden=None,compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        return self.profile.loss_and_top_gradient(hidden,labels,edges=self.base,loss_contract=loss_contract,
            backward_hidden=backward_hidden,compiled_backward_math=compiled_backward_math, **loss_divisor_options(loss_divisor))


class CenteredCompiledProfile:
    @staticmethod
    def bind_shared_forward_input_context(layer):
        if (not layer.contract.parallel or layer.contract.attention_norm != layer.contract.mlp_norm
                or layer.gated_mlp is None):
            raise ValueError('centered forward grouping needs the actual shared normalized input')
        context = centered_shared_forward_context(layer.layer, layer.tokens,
            batch_size=getattr(layer, 'batch_size', 1))
        if context is None:
            return None
        owners = dict(layer.projections, **layer.gated_mlp.projections)
        # Validate every current owner before changing any program/context.
        for role, previous in context['previous_reference_widths'].items():
            owner = owners[role]
            if (owner.projection is not layer.layer.projection(role)
                    or owner.reference_base_width != previous['base']
                    or owner.reference_rank_width != previous['rank']):
                raise ValueError('centered common input lost its actual canonical projection/context')
            if (owner.pending is not None or owner.generation != 0 or owner.a is not None
                    or owner.b is not None or owner.reference_forward_input_group is not None):
                raise RuntimeError('centered common input requires unbound initial projection owners')
        for member in context['members']:
            if member['role'] in context['bound_phase_changed_roles']:
                owners[member['role']].bind_forward_input_group(
                    member['reference_base_columns'], member['reference_rank_columns'])
        return context

    @staticmethod
    def bind_shared_output_gradient_context(layer):
        """Bind the observed common dY before any parameter generation.

        The parallel residual gives O/down the SAME incoming gradient. Their
        unity-scale base/rank matmuls share the Original-TT reduction context.
        Isolated O can cross a narrow-shape boundary as physical B*S changes.
        Reuse the existing projection owner; leave same-phase programs alone.
        """
        from .dense_shared_affine_profile import shared_output_gradient_group
        if (not layer.contract.parallel or layer.contract.attention_norm!=layer.contract.mlp_norm
                or layer.gated_mlp is None):
            raise ValueError('centered shared dY requires its observed parallel shared-norm block')
        group=shared_output_gradient_group(layer.layer,layer.tokens,roles=('o','down'))
        changed=[]
        for member in group['members']:
            if (member['isolated_k_phase']==member['selected_k_phase']
                    and 'rank_gradient_reference_columns' not in member):
                continue
            projection=(layer.projections['o'] if member['role']=='o'
                else layer.gated_mlp.projections['down'])
            if projection.projection is not layer.layer.projection(member['role']):
                raise ValueError('centered shared dY lost its actual canonical projection')
            projection.bind_input_gradient_group(group['physical_reference_columns'])
            changed.append(member['role'])
        return dict(**group,bound_phase_changed_roles=changed) if changed else None

    def __init__(self,engine,selection):
        from .dense_centered_norm_contract import LITERAL_CONTRACT
        from .dense_promoted_interleaved_head_attention import DensePromotedInterleavedHeadAttention
        from .dense_centered_frozen_position import FrozenCenteredPosition,bind_centered_frozen_position
        selection.validate(engine.packed.canonical,engine.packed.shape.sequence_length)
        bounded=selection.attention_memory_policy is not None
        if bounded and selection.physical_memory.get('shared_literal_position_sources',False):
            from .dense_centered_position_factory import CenteredFrozenPositionFactory
            factory=getattr(engine,'centered_position_factory',None)
            if not isinstance(factory,CenteredFrozenPositionFactory) or factory.selection is not selection:
                raise ValueError('centered compact replay requires actual construction-time frozen sharing')
        tokens=engine.packed.shape.sequence_length if bounded else 128
        if (engine.device.type!='xla' or engine.compiled_replay_owner is not None
                or engine.packed.shape.batch_size!=selection.batch_size
                or engine.centered_norm_contract!=LITERAL_CONTRACT
                or engine.sequence_buckets!=(selection.sequence_buckets if bounded else (128,))
                or engine.dropout_controller is not None or engine.global_edges is not None
                or engine.chain._pending or engine.chain._failed or not engine.chain.layers):
            raise ValueError('centered full replay requires its healthy distinct literal-centered engine')
        if not isinstance(selection.frozen_position,FrozenCenteredPosition):
            raise ValueError('centered full replay requires its compiled FP32 frozen position authority')
        selection.frozen_position.validate(tokens=tokens,dimension=selection.canonical.architecture.head_dimension)
        self.engine,self.selection=engine,selection
        self.phase='reported'
        self.attention_calls=[]
        self.layer_indices={}
        self.head_edges=None
        self.head_calls=0
        self.shared_output_gradient_contexts=[]
        self.shared_forward_input_contexts=[]
        self.reported_forward_partitions=[]
        for index,layer in enumerate(engine.chain.layers):
            if (type(layer.logical_head_attention) is not DensePromotedInterleavedHeadAttention
                    or not layer.contract.parallel or layer.contract.attention_norm!=layer.contract.mlp_norm
                    or layer.gated_mlp is None or layer.gated_mlp.activation_contract is not None
                    or layer.pending is not None or layer.gated_mlp.pending is not None
                    or set(layer.native_norms)!={'input'} or layer.centered_causal_bucket.tokens!=tokens
                    or layer.native_norms['input'].execution_contract!=LITERAL_CONTRACT):
                raise ValueError('centered compiled replay differs from the actual shared-norm block')
            original_programs=None
            if selection.reference_attention_family=='safe_streamed' and layer is engine.chain.layers[0]:
                owners=dict(layer.projections,**layer.gated_mlp.projections)
                original_programs={role:(owner.forward_program,owner.reference_base_width,owner.reference_rank_width)
                    for role,owner in owners.items() if role in ('q','k','v','gate','up')}
            forward_context=self.bind_shared_forward_input_context(layer)
            if forward_context is not None:
                self.shared_forward_input_contexts.append(dict(layer=index,**forward_context))
                if original_programs is not None:
                    from .dense_centered_forward_partition import bind_first_reported_partition
                    partition=bind_first_reported_partition(self,layer,forward_context,original_programs)
                    if partition is not None:self.reported_forward_partitions.append(partition)
            context=self.bind_shared_output_gradient_context(layer)
            if context is not None:
                self.shared_output_gradient_contexts.append(dict(layer=index,**context))
            parent=layer.destinations
            destinations=_PhaseDestinations(parent,self)
            layer.destinations=layer.gated_mlp.destinations=destinations
            for owner in (*layer.projections.values(),*layer.gated_mlp.projections.values(),*layer.native_norms.values()):
                owner.destinations=destinations
            original=layer.logical_head_attention
            bind_centered_frozen_position(original,selection.frozen_position)
            original.destinations=destinations
            for position in (original.query_position,original.key_position,original.value_transport):
                position.destinations=destinations
            self.layer_indices[id(original)]=index
            from .dense_two_axis_centered_attention import centered_attention_owner_class
            layer.logical_head_attention=centered_attention_owner_class(CenteredCompiledAttention)(original,self)
            if selection.reference_attention_family=='safe_streamed':
                from .dense_two_axis_centered_safe_attention import DenseTwoAxisCenteredSafeAttention
                layer.logical_head_attention=DenseTwoAxisCenteredSafeAttention(original,self,
                    initial_retired_query=index==0)
            if bounded:layer.checkpoint_bound_destination_lifetime=True
            layer.rebind(engine.chain._boundary)
        if selection.reference_attention_family=='safe_streamed':
            from .dense_centered_safe_reported_replay import CenteredSafeReportedReplay
            self.replay=CenteredSafeReportedReplay(engine,self)
        else:
            self.replay=CenteredCompiledReplay(engine,self)
        engine.centered_compiled_profile=self
        engine.compiled_replay_owner=self.replay
        engine.compiled_backward_recompute=True
        self.head_destinations=_PhaseDestinations(DenseDestinations(engine.device,namespace=1<<43),self)

    @staticmethod
    def boundary(values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def bind_output(self,output):
        from .dense_scalar_causal_edges import DenseScalarDeviceEdges
        from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        if (not isinstance(output,DenseScalarDeviceEdges) or not isinstance(output.base,DenseNativeNormDeviceEdges)
                or output.contract is not self.selection.output_contract
                or output.base.native_caller is not self.selection.canonical.final_norm.native_caller
                or not output.base.centered_norm_binding or output.base.compiled_replay_binding
                or self.head_edges is not None):
            raise ValueError('centered replay requires its fresh actual scalar/literal-final-norm edge')
        self.head_edges=output
        return CenteredReplayDeviceEdges(output,self)

    def _logits(self,hidden,edges):
        from .dense_scalar_causal_edges import _ScalarPhases
        normalized=edges.base.final_norm(hidden)
        pre=_ScalarPhases.apply(normalized,edges.contract.pre_head_phases,self.head_destinations,'head.input')
        logits=F.linear(pre,edges.base.lm_head_weight)
        return _ScalarPhases.apply(logits,edges.contract.post_head_phases,self.head_destinations,'head.output')

    def loss_and_top_gradient(self,hidden,labels,*,edges,loss_contract,backward_hidden,compiled_backward_math, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        if (edges is not self.head_edges or loss_contract!='public_logits' or backward_hidden is None
                or not compiled_backward_math or self.replay.head_ready or self.phase!='reported'
                or hidden.dtype!=torch.bfloat16 or backward_hidden.shape!=hidden.shape
                or backward_hidden.dtype!=hidden.dtype or backward_hidden.device!=hidden.device
                or labels.shape!=hidden.shape[:-1]):
            raise RuntimeError('centered head requires its actual matched reported/replay generation')
        self.replay.require_head_replay(backward_hidden)
        logits=self._logits(hidden.detach().requires_grad_(True),edges).detach().requires_grad_(True)
        nll_binding=getattr(self,'_public_bf16_nll_binding',None)
        if nll_binding is None:
            loss=F.cross_entropy(logits[...,:-1,:].contiguous().reshape(-1,edges.vocabulary_size),
                labels[...,1:].contiguous().reshape(-1),ignore_index=edges.ignored_index,reduction='mean')
            gradient,=torch.autograd.grad(loss_for_backward(loss, loss_divisor),logits)
        elif getattr(nll_binding,'requires_reported_logit_handoff',False):
            prepared=nll_binding.prepare_logprob(logits,labels,
                loss_contract=loss_contract,backward_hidden=backward_hidden, **loss_divisor_options(loss_divisor))
            del logits
            loss,gradient=nll_binding.finish_prepared(prepared)
        else:
            loss,gradient=nll_binding.loss_and_logit_gradient(logits,labels,loss_contract=loss_contract, **loss_divisor_options(loss_divisor))
        loss,gradient=self.boundary((loss,gradient))
        if nll_binding is not None and not getattr(nll_binding,'requires_reported_logit_handoff',False):
            # The loss/VJP is complete and the JOINT head builds its own
            # graph. Drop ONLY this no-longer-consumed reported logit root.
            del logits
        self.phase='joint'
        try:
            replay=backward_hidden.detach().requires_grad_(True)
            top,=torch.autograd.grad(self._logits(replay,edges),replay,gradient)
        finally:
            self.phase='reported'
        self.replay.head_ready=True
        self.head_calls+=1
        return loss,top

    def validate_idle(self):
        nll_binding=getattr(self,'_public_bf16_nll_binding',None)
        if nll_binding is not None:
            nll_binding.validate_idle()
        lifetime=getattr(self.replay,'joint_checkpoint_lifetime',None)
        if lifetime is not None and (lifetime.state not in ('idle','done')
                or lifetime.parameters is not None or lifetime.active is not None
                or lifetime.active_attention_context is not None or any(v is not None for v in lifetime.leases)):
            raise RuntimeError('centered checkpoint cannot abandon pending joint input leases')
        if (self.phase!='reported' or self.replay.ready or self.replay.head_ready
                or self.replay.parameters is not None or self.engine.chain._pending or self.engine.chain._failed
                or self.engine._pending_shape is not None or self.engine._pending_gradients is not None
                or any(layer.pending is not None or layer.gated_mlp.pending is not None for layer in self.engine.chain.layers)):
            raise RuntimeError('centered checkpoint/optimizer requires a healthy fully retired replay generation')

    def provenance(self):
        result=dict(selection=self.selection.provenance(),contract=self.selection.execution_contract,phase=self.phase,
            replay=self.replay.provenance(),attention_calls=list(self.attention_calls),head_calls=self.head_calls,
            distinct_reported_joint_DPS_banks=True,existing_kernel_arithmetic_unchanged=True,
            original_reference_unchanged=True,counters_NOT_emitted_dispatch_proof=True,
            numerical_accepted=False,lifecycle_accepted=False)
        if self.shared_output_gradient_contexts:
            result['shared_output_gradient_contexts']=self.shared_output_gradient_contexts
        if self.shared_forward_input_contexts:
            result['shared_forward_input_contexts']=self.shared_forward_input_contexts
        if self.reported_forward_partitions:
            result['initial_reported_projection_partitions']=self.reported_forward_partitions
        if self.selection.attention_memory_policy is not None:
            result.update(attention_memory_policy=self.selection.attention_memory_policy,
                attention_owners=[layer.logical_head_attention.provenance() for layer in self.engine.chain.layers],
                actual_completed_layer_cache_retirement=True)
        return result

    def metrics_publisher(self,publish,packing_audit):
        def refresh():
            if getattr(self.engine,'centered_compiled_profile',None) is not self:
                raise RuntimeError('centered metrics lost their engine/profile identity')
            packing_audit['dense_centered_compiled_profile']=self.provenance()
            return publish()
        return refresh
