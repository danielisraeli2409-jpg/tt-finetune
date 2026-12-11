"""Explicit instance-owned scaled RMS/GQA Original-TT numerical profile.

Selection uses observed semantic roles/callers and actual physical buckets.
AUTO/legacy remain unchanged. Selection/estimates are not model acceptance.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass,field
from types import MethodType
import math
import torch
import torch.nn.functional as F
from .dense_scaled_rms_norm import CONTRACT,FRONTEND,MatrixScaledRMS,_FinalMatrixNorm,require_branch_rounded_rms
from .dense_scaled_rms_position import CompiledPromotedForwardContext
from .dense_scaled_rms_replay import ScaledRMSReplay,PromotedSDKCompiledGQA,require_geometry,realized_residual_tree,residual_branch_indices


def additional_replay_bytes(canonical,tokens):
    """Conservative extra P/replay/norm/head arena allowance; not measured HBM.

    Uses EVERY actual layer, not a model label or uniform maximum surrogate.
    The ordinary execution plan's frozen/optimizer/base owners remain separate.
    """
    extra=0
    for index,layer in enumerate(canonical.layers):
        d=canonical.architecture.for_layer(index)
        h,q,k,i=d.hidden_size,d.attention_heads*d.head_dimension,d.kv_heads*d.head_dimension,d.intermediate_size
        ranks=sum((p.logical_rank+31)//32*32 for p in layer.projections)
        extra+=(12*d.attention_heads*tokens*tokens+6*tokens*tokens
            +32*tokens*(3*h+2*q+k)+16*tokens*i+8*tokens*ranks)
    extra+=16*tokens*canonical.lm_head_weight.shape[0]+32*tokens*canonical.architecture.hidden_size
    return math.ceil(extra*1.25)


@dataclass(frozen=True)
class ScaledRMSSelection:
    canonical: object
    sequence_buckets: tuple
    output_contract: object
    additional_reserved_bytes: int
    base_estimated_device_bytes: int
    budget_bytes: int
    attention_memory_policy: str | None = None
    physical_memory: object = field(default=None,repr=False,compare=False)
    batch_size: int = 1

    def validate(self,canonical,sequence,*,batch_size=None):
        if (canonical is not self.canonical or sequence not in self.sequence_buckets
                or type(self.batch_size) is not int or self.batch_size<=0
                or batch_size is not None and batch_size!=self.batch_size):
            raise ValueError('scaled RMS selection cannot change canonical state/physical geometry')
        if self.attention_memory_policy is not None:
            from .dense_two_axis_promoted_gqa_attention import CANDIDATE_POLICY
            from .dense_scaled_rms_memory import CONTRACT as memory_contract
            m=self.physical_memory
            if (self.attention_memory_policy!=CANDIDATE_POLICY or not isinstance(m,dict)
                    or m.get('contract')!=memory_contract or m.get('physical_sequence_buckets')!=list(self.sequence_buckets)
                    or m.get('physical_batch_size')!=self.batch_size or m.get('budget_bytes')!=self.budget_bytes
                    or m.get('device_budget_unchanged') is not True
                    or type(m.get('estimated_device_bytes')) is not int
                    or not memory_contract_valid(m['estimated_device_bytes'],self.budget_bytes)
                    or self.base_estimated_device_bytes+self.additional_reserved_bytes!=m['estimated_device_bytes']):
                raise ValueError('bounded scaled RMS execution requires actual complete physical packing admission')
            schedule=m.get('replay_checkpoint_schedule')
            if schedule is not None:
                from .dense_joint_checkpoint_lifetime import JOINT_INPUT_REPLAY_SCHEDULE
                if (schedule!=JOINT_INPUT_REPLAY_SCHEDULE
                        or m.get('original_full_checkpoint_estimated_device_bytes',0)<=self.budget_bytes
                        or m.get('maximum_live_expanded_checkpoint_layers')!=1
                        or m.get('inputs_are_original_joint_NOT_reported_SDK') is not True):
                    raise ValueError('joint replay lifetime needs explicit geometry/resource admission')

    def provenance(self):
        result=dict(contract=CONTRACT,requested_family='original_tt',
            physical_sequence_buckets=self.sequence_buckets,additional_reserved_bytes=self.additional_reserved_bytes,
            base_estimated_device_bytes=self.base_estimated_device_bytes,budget_bytes=self.budget_bytes,
            total_estimated_device_bytes=self.base_estimated_device_bytes+self.additional_reserved_bytes,
            capacity_estimate_NOT_measured=True,selection_NOT_numerical_acceptance=True,
            numerical_accepted=False,lifecycle_accepted=False)
        if self.batch_size!=1:result['physical_batch_size']=self.batch_size
        if self.attention_memory_policy is not None:
            result.update(attention_memory_policy=self.attention_memory_policy,
                complete_physical_packing_admission_required=True,
                complete_physical_memory=self.physical_memory,
                preliminary_base_NOT_complete_memory=self.physical_memory is None)
        return result

    def checkpoint_identity(self):
        """Static numerical ABI only; no live counters or capacity estimates."""
        result=dict(contract=CONTRACT,physical_sequence_buckets=self.sequence_buckets,
            frontend=dict(FRONTEND),output=self.output_contract.provenance(),
            final_norm_caller=self.canonical.final_norm.native_caller.sha256,
            decoder_norm_callers=[dict(input=layer.input_norm.native_caller.sha256,
                post=layer.post_norm.native_caller.sha256) for layer in self.canonical.layers],
            residual_arrival='(residual + BF16_direct) + BF16_variance',
            promoted_forward='compiled_full_split_source_FP32_products_join_then_BF16',
            query_inverse='FP32_padded_slice_join_plus_cosine_then_ONE_BF16_cast')
        if self.batch_size!=1:result['physical_batch_size']=self.batch_size
        if self.attention_memory_policy is not None:
            result.update(attention_memory_policy=self.attention_memory_policy,
                attention_checkpoint='six_linear_FP32_qs_ks_BF16_K_V_FP32_max_inverse',attention_tile=[32,32],
                joint_query_primal='live_FP32_promoted_producer_before_SDK_BF16_cast_v2')
            if self.physical_memory is not None and self.physical_memory.get('replay_checkpoint_schedule') is not None:
                result['replay_checkpoint_schedule']=self.physical_memory['replay_checkpoint_schedule']
        return result


def select_scaled_rms_profile(canonical,*,requested_family,sequence_buckets,device,batch_size,
        output_contract,attention_contracts,base_estimated_device_bytes,
        other_numerical_contract=None,dropout_controller=None,budget_bytes=None):
    d=canonical.architecture
    if (requested_family!='original_tt' or torch.device(device).type!='xla'
            or other_numerical_contract is not None or dropout_controller is not None
            or d.block_norm_placement!='sequential_pre_norm' or d.norm_kind!='rms_norm'
            or d.attention_qk_norm is not None or canonical.global_projections or d.moe is not None):
        return None
    norms=[canonical.final_norm,*[n for layer in canonical.layers for n in (layer.input_norm,layer.post_norm)]]
    try:
        for norm in norms:
            if norm is None or norm.weight is None or norm.bias is not None:return None
            residual_branch_indices(norm.native_caller)
    except (ValueError,AttributeError,TypeError):
        return None
    # Recognized numerical family fails closed on unrepresented geometry.
    buckets=tuple(sequence_buckets)
    from .dense_two_axis_promoted_gqa_attention import configured_memory_policy,CANDIDATE_POLICY,require_bounded_geometry
    bounded=configured_memory_policy()==CANDIDATE_POLICY
    geometry_valid=(bool(buckets) and all(type(s) is int and 32<=s<2**31 and s%32==0 for s in buckets)
        and tuple(sorted(set(buckets)))==buckets) if bounded else buckets==(128,)
    from .dense_scalar_causal_edges import DenseScalarOutputContract
    if (type(batch_size) is not int or batch_size<=0 or batch_size!=1 and not bounded
            or not geometry_valid or not canonical.layers
            or d.mlp_kind!='swiglu' or d.mlp_activation!='silu' or d.gate_up_layout!='separate'
            or d.attention_window is not None or d.local_attention_layers or canonical.lm_head_bias is not None
            or not isinstance(output_contract,DenseScalarOutputContract) or not output_contract.pre_head_phases
            or output_contract.hidden_features!=d.hidden_size
            or tuple(canonical.lm_head_weight.shape)!=(output_contract.vocabulary_size,d.hidden_size)
            or canonical.lm_head_weight.dtype!=torch.bfloat16
            or output_contract.post_head_phases!=(('cast',None,torch.float32),)
            or len(attention_contracts)!=len(canonical.layers)):
        raise NotImplementedError('explicit scaled RMS Original-TT profile does not represent actual semantics/geometry')
    for index,(layer,attention) in enumerate(zip(canonical.layers,attention_contracts,strict=True)):
        actual=d.for_layer(index)
        if (actual.block_norm_placement!='sequential_pre_norm' or actual.norm_kind!='rms_norm'
                or actual.attention_qk_norm is not None or actual.mlp_kind!='swiglu'
                or actual.mlp_activation!='silu' or actual.gate_up_layout!='separate'
                or actual.attention_window is not None or actual.local_attention_layers
                or actual.moe is not None):
            raise NotImplementedError('scaled RMS profile does not represent a different actual layer semantic')
        for sequence in buckets:
            (require_bounded_geometry if bounded else require_geometry)(tokens=sequence,dimension=actual.head_dimension,
                query_heads=actual.attention_heads,kv_heads=actual.kv_heads)
        provenance=dict(attention.position_provenance)
        if (attention.algorithm!='sdpa' or attention.query_scale_operations
                or attention.score_scale!=actual.head_dimension**-.5
                or provenance.get('contract')!='actual_indexed_split_source_promoted_before_products_v1'
                or provenance.get('table_dtype')!='torch.bfloat16'
                or {p.role for p in layer.projections}!={'q','k','v','o','gate','up','down'}
                or any((type(p.logical_rank) is not int or p.logical_rank<=0 if bounded else p.logical_rank!=8)
                    or p.lora_scale!=1. or p.bias is not None for p in layer.projections)):
            raise NotImplementedError('explicit scaled RMS profile differs from actual position/projection consumer')
        attention.requires_streamed_sdpa()
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes=HardwareCapabilities().dram_bytes
    if type(base_estimated_device_bytes) is not int or base_estimated_device_bytes<=0 or type(budget_bytes) is not int or budget_bytes<=0:
        raise ValueError('scaled RMS replay needs explicit positive base and device budget estimates')
    # Bounded selection must bind REAL packing before allocation. Do not carry
    # the legacy quadratic estimate into the new complete physical ledger.
    extra=0 if bounded else additional_replay_bytes(canonical,128)
    if estimated_memory_rejected(base_estimated_device_bytes+extra,budget_bytes):
        raise ValueError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: scaled RMS replay estimate exceeds device budget; not measured HBM failure')
    return ScaledRMSSelection(canonical,buckets,output_contract,extra,base_estimated_device_bytes,budget_bytes,
        **(dict(attention_memory_policy=CANDIDATE_POLICY) if bounded else {}),
        **(dict(batch_size=batch_size) if batch_size!=1 else {}))


class ScaledRMSProfile:
    def __init__(self, engine, selection):
        from tt_finetune.runtime.dense_ordinary_layer import DenseOrdinaryLayer
        from tt_finetune.runtime.dense_scaled_block import DenseScaledBlockContract
        from tt_finetune.runtime.dense_promoted_head_attention import DensePromotedHeadAttention
        from tt_finetune.runtime.dense_promoted_split_position import PromotedSplitPositionContract
        selection.validate(engine.packed.canonical,engine.packed.shape.sequence_length,batch_size=engine.packed.shape.batch_size)
        self.selection=selection
        bounded=selection.attention_memory_policy is not None
        from .dense_two_axis_promoted_gqa_attention import require_bounded_geometry
        c,d=engine.packed.canonical,engine.packed.canonical.architecture
        (require_bounded_geometry if bounded else require_geometry)(tokens=engine.packed.shape.sequence_length,dimension=d.head_dimension,
            query_heads=d.attention_heads,kv_heads=d.kv_heads)
        if (engine.device.type != 'xla' or engine.packed.shape.batch_size != selection.batch_size
                or engine.compiled_replay_owner is not None or engine._pending_shape is not None
                or engine._pending_gradients is not None or engine.chain._pending or engine.chain._failed
                or engine.numerical_contract is not None or engine.dropout_controller is not None
                or engine.global_edges is not None or c.global_projections or d.moe is not None
                or d.block_norm_placement != 'sequential_pre_norm' or d.norm_kind != 'rms_norm'
                or d.attention_qk_norm is not None or d.mlp_kind != 'swiglu' or d.mlp_activation != 'silu'
                or d.gate_up_layout != 'separate' or d.attention_window is not None or d.local_attention_layers
                or tuple(getattr(engine,'sequence_buckets',())) != (selection.sequence_buckets if bounded else (128,))
                or getattr(engine,'four_norm_profile',None) is not None or getattr(engine,'raw_affine_norm_profile',None) is not None
                or not engine.chain.layers):
            raise ValueError('scaled RMS profile requires a fresh distinct actual sequential GQA engine')
        for layer in engine.chain.layers:
            head=layer.logical_head_attention
            if (not isinstance(layer, DenseOrdinaryLayer) or not isinstance(layer.contract,DenseScaledBlockContract)
                    or type(head) is not DensePromotedHeadAttention
                    or not isinstance(head.query_position.contract,PromotedSplitPositionContract)
                    or head.query_position.contract.table_dtype != torch.bfloat16 or head.scale != d.head_dimension**-.5
                    or layer.gated_mlp is None or layer.gated_mlp.activation_contract is not None
                    or layer.pending is not None or layer.gated_mlp.pending is not None
                    or set(layer.native_norms) != {'input','post'}
                    or {p.role for p in layer.layer.projections} != {'q','k','v','o','gate','up','down'}
                    or any((type(p.logical_rank) is not int or p.logical_rank<=0 if bounded else p.logical_rank!=8)
                        or p.lora_scale != 1. or p.bias is not None for p in layer.layer.projections)):
                raise ValueError('scaled RMS profile differs from actual represented position/projection/DAG semantics')
            realized_residual_tree(layer.contract.output_tree)
            for norm in (layer.layer.input_norm,layer.layer.post_norm):
                require_branch_rounded_rms(norm.native_caller)
        require_branch_rounded_rms(c.final_norm.native_caller)
        self.engine,self.canonical=engine,c
        self.phase='reported'
        self.reported_head_retirements=self.interleaved_residual_layers=self.fp32_query_inverse_calls=0
        self.promoted_forward_contexts=[]
        self.calls=[]
        self.final_owner=self.head_edges=None
        self._bind_layers()
        self.replay=ScaledRMSReplay(engine,self)
        engine.compiled_replay_owner=self.replay
        engine.compiled_backward_recompute=True

    @staticmethod
    def boundary(values):
        from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def record(self, kind, **fields):
        self.calls.append(dict(kind=kind,**fields))

    def metrics_publisher(self,publish,packing_audit):
        """Refresh actual counters immediately before each worker publication.

        The worker retains this same packing-audit dictionary in execution
        metrics. Construction counters are not passed off as final execution
        counters, and Python observations are not emitted owner-ID evidence.
        """
        if packing_audit.get('dense_scaled_rms_compiled_profile',{}).get('contract')!=CONTRACT:
            raise ValueError('scaled RMS metrics need the actual bound profile audit')
        def publish_profile_metrics():
            if getattr(self.engine,'scaled_rms_profile',None) is not self:
                raise RuntimeError('scaled RMS metrics cannot follow a replaced engine profile')
            packing_audit['dense_scaled_rms_compiled_profile']=self.provenance()
            return publish()
        return publish_profile_metrics

    def _bind_layers(self):
        from tt_finetune.runtime.dense_compiled_pre_norm_replay import backward_pre_norm_mlp
        for layer in self.engine.chain.layers:
            for slot,norm in (('input',layer.layer.input_norm),('post',layer.layer.post_norm)):
                layer.native_norms[slot]=MatrixScaledRMS(norm.native_caller,norm.weight,profile=self,
                    rows=layer.tokens,device=layer.device,destinations=layer.destinations,prefix='scaled_profile.'+slot)
            attention_owner=PromotedSDKCompiledGQA
            if self.selection.attention_memory_policy is not None:
                from .dense_two_axis_promoted_gqa_attention import DenseTwoAxisPromotedSDKGQA
                attention_owner=DenseTwoAxisPromotedSDKGQA
            layer.logical_head_attention=attention_owner(layer.logical_head_attention,self)
            if self.selection.attention_memory_policy is not None:
                layer.checkpoint_bound_destination_lifetime=True
            for position in (layer.logical_head_attention.query_position,layer.logical_head_attention.key_position):
                self.promoted_forward_contexts.append(CompiledPromotedForwardContext(position,
                    batch_size=self.engine.packed.shape.batch_size))
            forward,adjoint=layer._expression,layer._expression_adjoint
            def expression(owner,tree,values,name,frame=None,bound=forward):
                return bound(realized_residual_tree(tree),values,name,frame)
            def expression_adjoint(owner,tree,gradient,frame,*,stop=None,name='expression_adjoint',bound=adjoint):
                return bound(realized_residual_tree(tree),gradient,frame,
                    stop=realized_residual_tree(stop),name=name)
            layer._expression=MethodType(expression,layer)
            layer._expression_adjoint=MethodType(expression_adjoint,layer)
            for projection in {**layer.projections,**layer.gated_mlp.projections}.values():
                original=projection.backward
                def backward(owner,gradient,*,accumulated=None,adapter_gradient_first=False,bound=original):
                    return bound(gradient,accumulated=accumulated,adapter_gradient_first=True)
                projection.backward=MethodType(backward,projection)
            def mlp_backward(owner,gradient,*,residual=None):
                if residual is not None:
                    raise ValueError('scaled pre-norm joins the residual after its actual norm')
                return backward_pre_norm_mlp(owner,gradient)
            layer.gated_mlp.backward=MethodType(mlp_backward,layer.gated_mlp)
            layer.rebind(self.engine.chain._boundary)

    def _head(self, edges):
        from tt_finetune.runtime.dense_scalar_causal_edges import DenseScalarDeviceEdges
        from tt_finetune.runtime.dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        from tt_finetune.runtime.dense_projection import DenseDestinations
        output=getattr(edges,'output_edges',edges)
        if (not isinstance(output,DenseScalarDeviceEdges) or not isinstance(output.base,DenseNativeNormDeviceEdges)
                or output.contract.pre_head_phases == ()
                or output.contract.post_head_phases != (('cast',None,torch.float32),)
                or output.base.native_caller is not self.canonical.final_norm.native_caller
                or output.base.final_norm_weight is not self.canonical.final_norm.weight
                or output.base.norm_owners or output.base.compiled_replay_binding or output.base.four_norm_binding
                or output.base.raw_affine_binding or output.base.recorded_module_binding):
            raise ValueError('scaled final edge requires actual fresh observed scalar/RMS causal state')
        if self.head_edges is not None and self.head_edges is not output:
            raise RuntimeError('scaled profile cannot replace its frozen head identity')
        if self.final_owner is None:
            norm=self.canonical.final_norm
            self.final_owner=MatrixScaledRMS(norm.native_caller,norm.weight,profile=self,final=True,
                rows=self.engine.packed.shape.batch_size*self.engine.packed.shape.sequence_length,device=self.engine.device,
                destinations=DenseDestinations(self.engine.device,namespace=1<<45),prefix='scaled_profile.final')
            self.head_edges=output
        return output

    def _logits(self, hidden, output):
        from tt_finetune.runtime.dense_scalar_causal_edges import _ScalarPhases
        normalized=_FinalMatrixNorm.apply(hidden,self.final_owner)
        pre=_ScalarPhases.apply(normalized,output.contract.pre_head_phases,
            self.final_owner.destinations,'scaled_profile.head.input')
        logits=F.linear(pre,output.base.lm_head_weight)
        return _ScalarPhases.apply(logits,output.contract.post_head_phases,
            self.final_owner.destinations,'scaled_profile.head.output')

    def loss_and_top_gradient(self,hidden,labels,*,edges,backward_hidden=None,compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        if (backward_hidden is None or not compiled_backward_math or self.replay.head_ready
                or self.phase!='reported'):
            raise RuntimeError('scaled head requires one actual paired reported/joint replay')
        self.replay.require_head_replay(backward_hidden)
        output=self._head(edges)
        leaf=hidden.detach().requires_grad_(True)
        logits=self._logits(leaf,output).detach().requires_grad_(True)
        loss=F.cross_entropy(logits[...,:-1,:].contiguous().reshape(-1,output.vocabulary_size),
            labels[...,1:].contiguous().reshape(-1),ignore_index=output.ignored_index,reduction='mean')
        gradient,=torch.autograd.grad(loss_for_backward(loss, loss_divisor),logits)
        # The two roots must be materialized before any joint norm/scalar DPS reuse.
        # Keep actual backend words/reduction order; no CPU read or altered formula.
        loss,gradient=self.boundary((loss,gradient))
        self.reported_head_retirements+=1
        self.phase='joint'
        try:
            replay=backward_hidden.detach().requires_grad_(True)
            replay_logits=self._logits(replay,output)
            top,=torch.autograd.grad(replay_logits,replay,gradient)
        finally:
            self.phase='reported'
        self.replay.head_ready=True
        self.record('paired_head',reported_loss=True,unchanged_public_logits_shift=True,
            scalar_contract=output.contract.provenance(),no_raw_FP32_handoff=True,
            reported_loss_and_gradient_retired_before_joint_head=True)
        return loss,top
    
    

    def provenance(self):
        result=dict(contract=CONTRACT,per_engine_instance_strategies_no_class_global_patches=True,
            numerical_accepted=False,full_lifecycle_accepted=False,selection=self.selection.provenance(),
            phase=self.phase,calls=self.calls,replay=self.replay.provenance(),
            promoted_position_forward_contexts=[c.provenance() for c in self.promoted_forward_contexts],
            reported_head_retirements=self.reported_head_retirements,
            reported_head_retirement_is_device_only=True,no_changed_head_arithmetic=True,
            interleaved_residual_layers=self.interleaved_residual_layers,
            residual_arrival='(residual + BF16_direct) + BF16_variance',
            final_norm_without_residual_unchanged=True,no_norm_formula_or_cast_change=True,
            fp32_query_inverse_calls=self.fp32_query_inverse_calls,
            unchanged_native_position_inverse=False,unchanged_native_key_position_inverse=True,
            existing_BF16_query_inverse_implementation_NOT_modified=True,
            attention_probability_core_and_forward_unchanged=True,
            query_inverse_contract='literal_FP32_padded_slice_join_plus_cosine_then_ONE_BF16_cast',
            no_original_reference_change=True,existing_kernel_sources_unchanged=True,
            counters_are_actual_Python_owner_observations_NOT_emitted_dispatch_registry=True,
            evaluation_NOT_qualified=True)
        if self.selection.attention_memory_policy is not None:
            result.update(attention_probability_core_and_forward_unchanged=False,
                attention_numerical_reference_contract_UNCHANGED=True,
                bounded_attention_owners=[layer.logical_head_attention.provenance() for layer in self.engine.chain.layers])
        return result


def scaled_rms_provenance(engine):
    """Describe actual typed owners without inventing emitted execution proof."""
    replay=getattr(engine,'compiled_replay_owner',None)
    profile=getattr(engine,'scaled_rms_profile',None)
    layers=getattr(getattr(engine,'chain',None),'layers',())
    if (not isinstance(replay,ScaledRMSReplay) or not isinstance(profile,ScaledRMSProfile)
            or replay.engine is not engine or profile.engine is not engine
            or replay.profile is not profile or profile.replay is not replay or not layers):
        raise ValueError('scaled RMS provenance requires its actual same-engine profile/replay')
    rows=[]
    for index,layer in enumerate(layers):
        owner=layer.logical_head_attention
        if (not isinstance(owner,PromotedSDKCompiledGQA) or owner.profile is not profile
                or getattr(layer,'compiled_replay_owner',None) is not replay
                or layer.eager_attention is not None or owner.device.type!='xla'
                or set(layer.native_norms)!={'input','post'}
                or any(not isinstance(n,MatrixScaledRMS) or n.profile is not profile
                    for n in layer.native_norms.values())):
            raise ValueError('scaled RMS provenance cannot mislabel mixed attention/norm/optimizer owners')
        rows.append(dict(layer_index=index,
            owner_class=type(owner).__module__+'.'+type(owner).__qualname__,
            query_heads=owner.query_geometry.heads,kv_heads=owner.kv_geometry.heads,
            head_dimension=owner.query_geometry.logical_dimension,
            physical_sequence=getattr(owner,'sequence_length',owner.tokens),
            physical_batch_size=getattr(owner,'batch_size',1),projection_and_position_rows=owner.tokens,
            saved_forward_contract='prescaled_FP32_QK_BF16_V_FP32_probability_complete_GQA_arena',
            loss_forward='actual_SDK_SDPA_BF16_expanded_KV_explicit_BF16_causal_mask',
            query_inverse='FP32_padded_slice_join_plus_cosine_then_ONE_BF16_cast',
            existing_key_inverse_unchanged=True,
            probability_builder='tt_finetune.kernels.tt_lang_compiled_dense.build_compiled_probability',
            backward_builder='tt_finetune.kernels.tt_lang_attention_resident_backward.build_tt_lang_attention_resident_backward',
            norm_owners=[dict(slot=slot,owner_class=type(norm).__module__+'.'+type(norm).__qualname__,
                caller_sha256=norm.caller.sha256,rows=norm.rows,width=norm.width,
                primal='SDK_RMS_matrix',adjoint='matrix_tensor_power_two_BF16_branches')
                for slot,norm in layer.native_norms.items()]))
        if profile.selection.attention_memory_policy is not None:
            from .dense_two_axis_promoted_gqa_attention import DenseTwoAxisPromotedSDKGQA
            if type(owner) is not DenseTwoAxisPromotedSDKGQA:
                raise ValueError('bounded scaled RMS provenance cannot label a legacy probability owner')
            rows[-1].update(saved_forward_contract='six_linear_FP32_qs_ks_BF16_K_V_FP32_max_inverse',
                loss_forward='actual_SDK_SDPA_BF16_compact_KV_implicit_causal',
                probability_builder='tt_finetune.kernels.tt_lang_two_axis_fp32_probability',
                backward_builder='two_axis_FP32_probability_separate_key_dQ_ordered_BF16_GQA',
                actual_configured_owner=owner.provenance())
    return dict(backward_owner='library_original_compiled_TT_scaled_RMS_GQA_joint_profile',
        configured_original_contract_attention=rows,configured_scaled_rms_replay=replay.provenance(),
        owner_provenance_scope='initial_constructed_chain_only_not_executed_binary_proof',
        numerical_accepted=False,full_lifecycle_accepted=False)

