"""Actual unscaled RMS batch contract on the existing native owners.

Distinct from scaled two-BF16-branch replay: direct and variance meet in
FP32 before ONE source BF16 input-adjoint cast. No artificial unit scalar,
new training engine, CPU model arithmetic, or numerical acceptance by selection.
"""
from dataclasses import dataclass,field
import math
import torch

from .dense_native_rms_norm import DenseNativeRMSNorm,DenseRMSCheckpoint
from .dense_rms_norm_caller import DenseRMSNormCaller,_OPS,_decode
from .dense_unscaled_rms_block import DenseUnscaledRMSBlockContract
from .dense_two_axis_raw_gqa_attention import DenseTwoAxisRawSDKGQA,raw_gqa_probability_plans
from .dense_head_attention import DenseLogicalHeadAttention
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_separate_key_adjoint import SeparateKeyDQPlan
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan

CONTRACT='original_unscaled_RMS_true_batch_single_FP32_adjoint_join_v1'
POLICY_ENV='TT_FINETUNE_UNSCALED_RMS_BATCH_POLICY'
CANDIDATE_POLICY='typed_original_candidate_v1'
ORIGINAL_PRIMAL_CONTRACT='ORIGINAL_TT_UNSCALED_RMS_FUSED_PRIMAL_LITERAL_ADJOINT_V1'


def configured_unscaled_rms_batch_policy():
    import os
    policy=os.environ.get(POLICY_ENV,'legacy')
    if policy not in('legacy',CANDIDATE_POLICY):raise ValueError('Unknown unscaled RMS batch numerical policy')
    return policy



def require_unscaled_rms_caller(caller):
    if not isinstance(caller,DenseRMSNormCaller):
        raise ValueError('Unscaled RMS needs its actual observed source caller')
    forward={n.output:n for n in caller.forward_nodes}
    backward={n.output:n for n in caller.backward_nodes}
    last=caller.backward_nodes[-1]
    if (last.output!=caller.gradient_index or last.operator!='aten._to_copy.default'
            or last.dtype!=torch.bfloat16 or len(last.args)!=1 or last.args[0][0]!='tensor'
            or dict(last.kwargs).get('dtype')!=('literal',torch.bfloat16)):
        raise ValueError('Unscaled RMS requires ONE terminal BF16 adjoint boundary')
    joined=backward.get(last.args[0][1])
    if (joined is None or joined.operator!='aten.add.Tensor' or joined.dtype!=torch.float32
            or len(joined.args)!=2 or joined.kwargs
            or any(arg[0]!='tensor'or arg[1]not in backward or backward[arg[1]].dtype!=torch.float32 for arg in joined.args)):
        raise ValueError('Unscaled RMS requires the actual FP32 direct/variance join before BF16')
    end=forward[caller.output_index]
    if (end.operator!='aten.mul.Tensor'or end.dtype!=torch.bfloat16 or end.kwargs
            or ('tensor',1)not in end.args):
        raise ValueError('Unscaled RMS requires actual BF16 gamma and normalized BF16 source')
    other=next(arg for arg in end.args if arg!=('tensor',1))
    normalized=forward.get(other[1])if other[0]=='tensor'else None
    if (normalized is None or normalized.operator!='aten._to_copy.default'
            or normalized.dtype!=torch.bfloat16):
        raise ValueError('Unscaled RMS normalized-source cast cannot move past gamma')
    for node in(*caller.forward_nodes,*caller.backward_nodes):
        if node.operator in('aten.mean.dim','aten.sum.dim_IntList')and node.args[1]not in(
                ('sequence',(('literal',-1),)),('sequence',(('literal',2),))):
            raise ValueError('Unscaled batch RMS cannot reduce across examples or sequence positions')
    return caller


@dataclass(frozen=True)
class UnscaledRMSBatchCheckpoint(DenseRMSCheckpoint):
    caller_shape:tuple


class DenseBatchedUnscaledRMSNorm(DenseNativeRMSNorm):
    """Original fused primal and literal adjoint with its real positive B/S axes.

    B1 literal-primal differences are preserved as failed evidence14512. This
    explicit owner reuses the established B2 fused-primal mechanism; it does
    not reclassify DenseNativeRMSNorm or grant whole-model acceptance.
    """
    def __init__(self,caller,weight,*,batch_size,sequence_length,**kwargs):
        require_unscaled_rms_caller(caller)
        if (type(batch_size)is not int or batch_size<=0 or type(sequence_length)is not int
                or sequence_length<=0 or sequence_length%32
                or kwargs.get('rows')!=batch_size*sequence_length):
            raise ValueError('Unscaled norm requires its actual independent tiled B/S axes')
        self.caller_shape=(batch_size,sequence_length,caller.hidden_width)
        super().__init__(caller,weight,**kwargs)
        # Actual OriginalTT14297 fuses this observed unscaled primal to
        # ttnn.rms_norm. Preserve that established compiler operation, while
        # its separately computed FP32 statistics/literal adjoint stay intact.
        from .compiled_rms_norm_composite import CompiledRMSNormComposite
        self._source_primal=CompiledRMSNormComposite((self.width,),caller.epsilon)

    def _replay_device(self,nodes,bindings):
        shape=self.caller_shape
        for node in nodes:
            if node.output in self.frozen:
                bindings[node.output]=self.frozen[node.output];continue
            args=tuple(_decode(value,bindings,shape)for value in node.args)
            kwargs={key:_decode(value,bindings,shape)for key,value in node.kwargs}
            if (self.device.type=='xla'and node.operator=='aten._to_copy.default'
                    and args[0].dtype==torch.bfloat16 and kwargs.get('dtype')==torch.float32):
                if tuple(args[0].shape)!=shape:
                    raise ValueError('Actual batch RMS word widening lost the original caller geometry')
                value=self._widen(args[0].reshape(self.rows,self.width),'node_'+str(node.output)).reshape(shape)
            else:value=_OPS[node.operator](*args,**kwargs)
            if value.dtype!=node.dtype or value.device!=self.device:
                raise ValueError('Actual batch RMS changed source precision or device')
            bindings[node.output]=value

    @torch.no_grad()
    def forward(self,source):
        self._check(source)
        values={0:source.reshape(self.caller_shape),**self.frozen}
        self._replay_device(self.caller.forward_nodes,values)
        saved=UnscaledRMSBatchCheckpoint(tuple((i,values[i])for i in self.saved_indices),
            self.caller.sha256,self.caller_shape)
        output=values[self.caller.output_index]
        if self.device.type=='xla':
            output=self._source_primal(source.reshape(self.caller_shape),self.frozen[1])
            if output.shape!=self.caller_shape or output.dtype!=torch.bfloat16 or output.device!=self.device:
                raise ValueError('Original compiled RMS primal changed its actual BF16 B/S/H port')
        return output.reshape_as(source),saved

    @torch.no_grad()
    def backward(self,saved,gradient):
        self._check(gradient)
        if (not isinstance(saved,UnscaledRMSBatchCheckpoint)or saved.caller_shape!=self.caller_shape
                or saved.caller_sha256!=self.caller.sha256
                or tuple(i for i,_ in saved.bindings)!=self.saved_indices
                or any(v.device!=self.device or v.dtype not in(torch.bfloat16,torch.float32)for v in saved.tensors)):
            raise ValueError('Actual batch RMS adjoint lost its typed caller checkpoint')
        values={**dict(saved.bindings),**self.frozen,2:gradient.reshape(self.caller_shape)}
        self._replay_device(self.caller.backward_nodes,values)
        return values[self.caller.gradient_index].reshape_as(gradient)

    def provenance(self):
        return dict(super().provenance(),contract=CONTRACT,caller_shape=list(self.caller_shape),
            norm_execution_contract=ORIGINAL_PRIMAL_CONTRACT,
            reduction_axis='hidden_only',adjoint='FP32_direct_plus_variance_THEN_one_BF16_cast',
            artificial_scalar_phases=False,
            forward_primal='ORIGINAL_TT_FUSED_RMS_NORM_via_existing_per_owner_composite',
            backward_statistics='UNCHANGED_LITERAL_SOURCE_FP32_STATISTICS_AND_SINGLE_BF16_ADJOINT_JOIN',
            compiler_composite_identity=self._source_primal.provenance(),
            numerical_accepted=False,physical_peak='UNKNOWN')


def require_unscaled_batch_attention_geometry(*,batch_size,tokens,dimension,query_heads,kv_heads):
    if (any(type(n)is not int or n<=0 for n in(batch_size,tokens,dimension,query_heads,kv_heads))
            or batch_size<=1 or tokens%32 or dimension%32
            or query_heads<=kv_heads or query_heads%kv_heads):
        raise ValueError('Unscaled RMS batch attention requires actual independent B/GQA/S/aligned-D geometry')
    geometry=TwoAxisEagerPlan(batch_size,query_heads,tokens,dimension)
    from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,PHASES
    # This distinct Source contract uses expanded FP32 operands and the
    # original FP32 repeat-adjoint sum. It does not allocate the older BF16
    # one-pack group kernel or separate-compact-key dQ program.
    forward=FP32ProbabilityForwardPlan(geometry,'additive')
    backward={phase:FP32ProbabilityBackwardPlan(geometry,phase,'additive')for phase in PHASES}
    return geometry,forward,backward


from .dense_source_math_gqa_attention import DenseSourceMathGQAAttention


class DenseBatchedUnscaledRMSAttention(DenseSourceMathGQAAttention):
    """Actual unscaled caller's compiled-TT promoted math/GQA contract.

    Distinct from accepted BF16 SDK-primal/raw-GQA owners. All bounded score
    kernels are reused through the existing source-FP32 capability. Source
    position/FP32 repeat/VJP ordering remains explicit and architecture driven.
    """
    def provenance(self):
        return dict(super().provenance(),contract=CONTRACT,
            source_position='actual_full_width_split_half_BF16_before_promoted_math_SDPA',
            source_norm='FP32_direct_plus_variance_before_single_BF16_cast',
            old_D128_raw_geometry_guard_UNCHANGED=True,artificial_scalar_phases=False)


@dataclass(frozen=True)
class UnscaledRMSBatchSelection:
    canonical:object
    batch_size:int
    sequence_buckets:tuple
    residual_contracts:tuple
    output_contract:object
    physical_memory:object=field(default=None,repr=False,compare=False)
    compiled_gqa_adjoint:bool=True
    compact_gqa_geometry:bool=True

    @property
    def physical_sequence_buckets(self):return self.sequence_buckets

    def validate(self,canonical,sequence,*,batch_size=None):
        if (canonical is not self.canonical or sequence not in self.sequence_buckets
                or batch_size is not None and batch_size!=self.batch_size):
            raise ValueError('Unscaled batch selection changed its original canonical or physical geometry')
        for layer in canonical.layers:
            d=canonical.architecture.for_layer(layer.index)
            require_unscaled_batch_attention_geometry(batch_size=self.batch_size,tokens=sequence,
                dimension=d.head_dimension,query_heads=d.attention_heads,kv_heads=d.kv_heads)
            for norm in(layer.input_norm,layer.post_norm):require_unscaled_rms_caller(norm.native_caller)
        require_unscaled_rms_caller(canonical.final_norm.native_caller)
        if self.physical_memory is not None:
            m=self.physical_memory
            if(m.get('contract')!=CONTRACT or m.get('physical_batch_size')!=self.batch_size
                    or m.get('physical_sequence_buckets')!=list(self.sequence_buckets)
                    or m.get('quadratic_attention_storage_bytes')!=0):
                raise ValueError('Unscaled RMS owner changed its actual bounded memory ledger')

    def provenance(self):
        return dict(contract=CONTRACT,physical_batch_size=self.batch_size,
            physical_sequence_buckets=list(self.sequence_buckets),residuals=[c.provenance()for c in self.residual_contracts],
            norm_caller_shape='actual_B_S_H',attention_shape='actual_B_H_S_D',
            norm_adjoint='FP32_direct_plus_variance_THEN_one_BF16_cast',artificial_scalar_phases=False,
            numerical_accepted=False,physical_accepted=False,actual_peak='UNKNOWN',
            physical_memory=self.physical_memory)


def select_unscaled_rms_batch_profile(canonical,*,requested_family,device,batch_size,sequence_buckets,
        residual_contracts,output_contract,attention_contracts,other_numerical_contract=None,dropout_controller=None):
    d=canonical.architecture
    if(requested_family!='original_tt'or torch.device(device).type!='xla'or batch_size==1
            or other_numerical_contract is not None or dropout_controller is not None):return None
    if(type(batch_size)is not int or batch_size<=1 or not isinstance(residual_contracts,tuple)
            or len(residual_contracts)!=len(canonical.layers)
            or not all(type(c)is DenseUnscaledRMSBlockContract for c in residual_contracts)):
        return None
    if(d.norm_kind!='rms_norm'or d.block_norm_placement!='sequential_pre_norm'
            or d.attention_qk_norm is not None or d.mlp_kind!='swiglu'or d.mlp_activation!='silu'
            or d.gate_up_layout!='separate'or not d.rope.uses_rope
            or d.rope.rotary_dimension!=d.head_dimension or d.moe is not None
            or d.attention_window is not None or d.local_attention_layers or canonical.global_projections
            or canonical.final_norm is None or canonical.lm_head_bias is not None):return None
    if (len(attention_contracts)!=len(canonical.layers)or any(a.algorithm!='sdpa'or a.query_scale_operations
            or a.score_scale!=canonical.architecture.for_layer(i).head_dimension**-.5
            for i,a in enumerate(attention_contracts))):
        raise ValueError('Unscaled RMS batch needs every original implicit causal SDPA consumer')
    from .dense_scalar_causal_edges import DensePlainOutputContract
    if not isinstance(output_contract,DensePlainOutputContract):
        raise ValueError('Unscaled RMS batch cannot invent outer head scaling or cast phases')
    buckets=tuple(sequence_buckets)
    if not buckets or tuple(sorted(set(buckets)))!=buckets:
        raise ValueError('Unscaled RMS batch requires its observed physical bucket set')
    selection=UnscaledRMSBatchSelection(canonical,batch_size,buckets,residual_contracts,output_contract)
    for sequence in buckets:selection.validate(canonical,sequence,batch_size=batch_size)
    return selection


from .dense_raw_gqa_memory import RawGQAAttentionWorkspace


class UnscaledRMSAttentionWorkspace(RawGQAAttentionWorkspace):
    """Same actual bounded attention programs; FULL source position geometry.

    Reuses conservative storage terms only, not another family's numerical
    qualification. No partial-position contract or legacy D128 guard changes.
    """
    def __post_init__(self):
        g=self.geometry
        if self.rotary_dimension!=g.dimension:
            raise ValueError('Unscaled RMS attention workspace requires the actual full source rotary width')
        require_unscaled_batch_attention_geometry(batch_size=g.batch_size,tokens=g.tokens,
            dimension=g.dimension,query_heads=g.heads,kv_heads=self.kv_heads)

    def destination_specs(self):
        from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan
        p=FP32ProbabilityForwardPlan(self.geometry,'additive')
        return {**{name:(p.vector_shape,torch.float32)for name in('output','dq','dk','dv')},
            **{name:(p.statistics_shape,torch.float32)for name in('maximum','inverse','correction')}}

    @property
    def checkpoint_bytes(self):
        from .dense_raw_gqa_memory import _bytes
        from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan
        p=FP32ProbabilityForwardPlan(self.geometry,'additive')
        return 3*_bytes(p.vector_shape,torch.float32)+2*_bytes(p.statistics_shape,torch.float32)

    @property
    def frozen_position_bytes(self):
        from .dense_raw_gqa_memory import _bytes
        g=self.geometry
        return 2*_bytes((1,1,g.tokens,g.dimension))

    def provenance(self):
        from .dense_raw_gqa_memory import _bytes
        from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan
        g=self.geometry;forward=FP32ProbabilityForwardPlan(g,'additive')
        phases=('row_correction','dq','dkdv')
        backward={phase:FP32ProbabilityBackwardPlan(g,phase,'additive')for phase in phases}
        # Preserve the common conservative conversion reserve rather than
        # granting unverified alias/lifetime credits to original SDK group
        # reductions, scalar/cast/layout temporaries or position expressions.
        return dict(contract='unscaled_source_FP32_math_GQA_workspace_v2',
            physical_sequence=g.tokens,physical_batch_size=g.batch_size,query_heads=g.heads,
            kv_heads=self.kv_heads,physical_head_dimension=g.dimension,rotary_dimension=self.rotary_dimension,
            attention_tile=[32,32],persistent_destination_bytes=self.destination_bytes,
            five_expanded_FP32_checkpoint_bytes=self.checkpoint_bytes,
            six_linear_checkpoint_bytes=self.checkpoint_bytes,
            legacy_checkpoint_field_name_is_NOT_tensor_count=True,
            frozen_position_bytes=self.frozen_position_bytes,serial_conversion_bytes=self.conversion_bytes,
            source_L1_CB_bytes_per_core_by_phase=dict(forward=forward.cb_bytes,
                **{phase:plan.cb_bytes for phase,plan in backward.items()}),
            independent_head_grid=list(getattr(forward,'core_grid',(1,1))),
            L1_CB_phases_NOT_added_to_DRAM=True,quadratic_attention_storage_bytes=0,
            group_reduction='actual_FP32_reshape_B_KV_group_S_D_sum_dim2_BEFORE_BF16',
            group_and_layout_compiler_private_peak='UNKNOWN',physical_alias_credit_claimed=False,
            destinations={name:dict(shape=list(shape),dtype=str(dtype),physical_tiled_bytes=_bytes(shape,dtype))
                for name,(shape,dtype)in self.destination_specs().items()},
            metadata_NOT_semantic_geometry_or_measured_capacity_acceptance=True)


def admit_unscaled_rms_batch_memory(canonical,selection,*,packed,plan,budget_bytes=None):
    from .dense_raw_gqa_memory import admit_raw_gqa_memory
    if type(selection)is not UnscaledRMSBatchSelection:
        raise ValueError('Unscaled RMS physical account needs its actual typed selection')
    # Reuse the existing conservative projection/update/residual/loss ledger.
    # Its LayerNorm intermediate bound over-reserves this simpler RMS DAG;
    # that reserve is NOT a numerical contract or observed physical peak.
    # Automatic rematerialization is deliberately NOT borrowed: this path has
    # not qualified the raw affine forward-input checkpoint schedule.
    value=admit_raw_gqa_memory(canonical,selection,packed=packed,plan=plan,budget_bytes=budget_bytes,
        _workspace_class=UnscaledRMSAttentionWorkspace)
    if value.get('replay_checkpoint_schedule')is not None:
        raise ValueError('Unscaled RMS cannot borrow an unqualified affine rematerialization schedule')
    return dict(value,contract=CONTRACT,
        attention_workspace='same actual bounded SDK/raw GQA programs; full-width source positions',
        norm_workspace='conservative raw-source norm bound; NOT borrowed LayerNorm numerical evidence',
        exact_source_norm_order='FP32 direct plus variance then one BF16 cast',
        no_scaled_residual_or_two_BF16_branch_substitution=True,
        actual_physical_peak='UNKNOWN',numerical_or_lifecycle_accepted=False,
        numerical_owners_UNCHANGED=False,existing_buffer_lifetimes_and_numerical_owners_UNCHANGED=False,
        existing_accepted_execution_paths_unchanged=True)
