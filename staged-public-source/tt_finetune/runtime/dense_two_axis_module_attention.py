"""Opt-in complete compact module-QK attention, not broad qualification.

SDK explicit finite-mask primal and the distinct FP32 probability adjoint are
both bounded in query AND key axes. Preserve actual norm/position, rounded
score-K versus original dQ-K, BF16 member boundaries and one-pack GQA order.
No parent full mask/probability/resident-arena constructor is called.
"""
import math
import os
import torch

from .dense_module_qk_head_attention import DenseModuleQKHeadAttention
from .dense_module_causal_domain import actual_finite_causal_pattern,module_causal_domain
from .dense_compiled_module_position import CompiledModuleChunkPositionContract
from .dense_module_qk_position import DenseModuleQKPosition
from .dense_row_head_position import DenseRowHeadPosition
from .dense_head_geometry import DenseHeadGeometry
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from .module_cache_storage import selected_module_cache_storage,PERSISTENT,COMPLETED
from ..kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan
from ..kernels.tt_lang_finite_mask_probability import plan_types
from ..kernels.tt_lang_sdk_finite_mask_forward import SDKFiniteForwardPlan,build_sdk_finite_forward
from ..kernels.tt_lang_separate_key_adjoint import SeparateKeyDQPlan,build_separate_key_dq
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan,build_bounded_gqa_reduce
from ..kernels.tt_lang_two_axis_fp32_probability import build_fp32_probability_forward,build_fp32_probability_backward,PHASES

POLICY_ENV='TT_FINETUNE_COMPILED_MODULE_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'


def module_attention_memory_owner_class():
    policy=os.environ.get(POLICY_ENV,'legacy')
    cache_storage=selected_module_cache_storage()
    if policy=='legacy':
        if cache_storage!=PERSISTENT:
            raise ValueError('completed module cache storage requires its actual two-axis owner')
        # Keep the existing late constructor boundary, including HOST mocks.
        from . import dense_module_qk_head_attention as legacy
        return legacy.DenseModuleQKHeadAttention
    if policy==CANDIDATE_POLICY:return DenseTwoAxisModuleAttention
    raise ValueError('unknown compiled module attention memory policy')


def module_workspace_specs(plan):
    if not isinstance(plan,SDKFiniteForwardPlan):raise ValueError('module workspace needs actual typed SDK geometry')
    q,k=plan.query_shape,plan.kv_shape;stats=(q[0],32)
    result={'sdk.output':(q,torch.bfloat16)}
    result.update({name:(q,torch.float32) for name in ('statistics.pv','dq.raw','dk.raw','dv.raw')})
    result.update({name:(stats,torch.float32) for name in ('maximum','inverse','row_correction')})
    if plan.heads!=plan.kv_heads:result.update({name:(k,torch.bfloat16) for name in ('dk.group','dv.group')})
    return result


class DenseTwoAxisModuleAttention(DenseModuleQKHeadAttention):
    fixed_attention_tile_tokens=32

    def __init__(self,*,bucket,query_norm,key_norm,cosine,sine,device,destinations):
        observation=bucket.observation
        if (torch.device(device).type!='xla' or torch.device(device)!=destinations.device
                or not isinstance(observation.position,CompiledModuleChunkPositionContract)
                or observation.gqa_mode not in ('mha','repeat_kv') or observation.sdpa_enable_gqa):
            raise ValueError('compact module owner requires actual XLA explicit-mask compiled module/QK semantics')
        observation.execution.requires_streamed_sdpa()
        layout=observation.fused_layout
        self.pattern=actual_finite_causal_pattern(bucket)
        self.domain=module_causal_domain(bucket,query_norm,key_norm,cosine,sine,mask_pattern=self.pattern)
        self.device,self.destinations=torch.device(device),destinations
        self.destination_cache_storage=selected_module_cache_storage()
        self.completed_layer_destination_cache_retirement=self.destination_cache_storage==COMPLETED
        self.tokens,self.scale=observation.tokens,observation.execution.score_scale
        self.observation=observation
        self.query_geometry=DenseHeadGeometry.tiled(heads=layout.query_heads,logical_dimension=layout.head_dimension)
        self.kv_geometry=DenseHeadGeometry.tiled(heads=layout.kv_heads,logical_dimension=layout.head_dimension)
        if layout.head_dimension%32 or (observation.gqa_mode=='mha' and layout.query_heads!=layout.kv_heads):
            raise ValueError('compact module owner does not represent partial-head or mismatched MHA geometry yet')
        self.plan=ExplicitScaleSDPAPlan(observation.batch_size,layout.query_heads,layout.kv_heads,self.tokens,layout.head_dimension,self.scale)
        self.sdk_plan=SDKFiniteForwardPlan(observation.batch_size,layout.query_heads,layout.kv_heads,self.tokens,
            layout.head_dimension,self.pattern,float(self.scale))
        self.geometry=TwoAxisEagerPlan(observation.batch_size,layout.query_heads,self.tokens,layout.head_dimension,mask_fill=self.pattern.floor)
        Forward,Backward=plan_types()
        self.native_forward_plan=Forward(self.geometry,pattern=self.pattern)
        self.native_backward_plans={phase:Backward(self.geometry,phase,pattern=self.pattern) for phase in PHASES}
        self.separate_key_plan=SeparateKeyDQPlan(self.native_backward_plans['dq'],layout.kv_heads)
        self.group_plan=BoundedGQAReducePlan(observation.batch_size,layout.query_heads,layout.kv_heads,self.tokens,layout.head_dimension)
        self.workspace_specs=module_workspace_specs(self.sdk_plan)
        common=dict(observation=observation,cosine=cosine,sine=sine,device=device,destinations=destinations)
        self.query_position=DenseModuleQKPosition(role='q',norm=query_norm,prefix='module.head.q',**common)
        self.key_position=DenseModuleQKPosition(role='k',norm=key_norm,prefix='module.head.k',**common)
        self.value_transport=DenseRowHeadPosition(heads=layout.kv_heads,tokens=self.tokens,dimension=layout.head_dimension,
            device=device,destinations=destinations,prefix='module.head.v',batch_size=observation.batch_size)
        self.sdk_loss_forward=True;self.sdk_mask=None
        self.statistics_precision='FP32_compact_finite_mask_rematerialized_adjoint'
        self.pending=None;self.generation=0
        self.forward_calls=self.checkpoint_calls=self.backward_calls=0

    def _retire(self,*values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def _buffer(self,role,shape,dtype):
        if self.workspace_specs.get(role)!=(tuple(shape),dtype):
            raise ValueError('compact module destination differs from its admitted linear workspace')
        return self.destinations.buffer('two_axis_module.'+role,shape,dtype)

    def _score_operands(self,qs,ks,value):
        """Retain the original producer graph, including its actual FP32 repeat.

        Do not replace this by repeating BF16 K before root scaling: that is a
        different numerical profile. dQ separately receives ORIGINAL compact K.
        """
        h,hk,s,d=self.query_geometry.heads,self.kv_geometry.heads,self.tokens,self.geometry.dimension
        repeated_key,repeated_value=self._retire(
            ks.reshape(self.plan.batch,hk,s,d).repeat_interleave(h//hk,dim=1),
            value.float().reshape(self.plan.batch,hk,s,d).repeat_interleave(h//hk,dim=1))
        return self._retire(qs.reshape(self.plan.q_shape),repeated_key.reshape(self.plan.q_shape),
            repeated_value.reshape(self.plan.q_shape))

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if self.pending is not None:raise RuntimeError('consume compact module checkpoint before scratch reuse')
        qg,kg,p=self.query_geometry,self.kv_geometry,self.native_forward_plan
        training=getattr(context,'training',True)
        batch=self.plan.batch
        if (type(training) is not bool or query.shape!=(batch,self.tokens,qg.heads,qg.logical_dimension)
                or key.shape!=(batch,self.tokens,kg.heads,kg.logical_dimension)
                or value.shape!=(batch,kg.heads,self.tokens,kg.logical_dimension) or scale!=self.scale
                or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('compact module forward changed actual BF16 projection/geometry contract')
        if training and (not getattr(self,'module_joint_bound',False) or not getattr(self,'_original_replay_phase',False)):
            raise NotImplementedError('compact module training requires its actual bound compiled-joint rematerialization contract')
        query_source=query.reshape(batch*self.tokens,qg.logical_columns)
        if training:
            q,score_query=self.query_position.forward_score_edges(query_source,name='q',save_backward=True)
        else:
            q=self.query_position.forward(query_source,name='q',save_backward=False)
        k=self.key_position.forward(key.reshape(batch*self.tokens,kg.logical_columns),name='k',save_backward=training)
        v=self.value_transport.pack(value.transpose(1,2).reshape(batch*self.tokens,kg.logical_columns),name='v')
        q,k,v=self._retire(q,k,v)
        output,=self._retire(build_sdk_finite_forward(self.sdk_plan)(q,k,v,
            self._buffer('sdk.output',self.plan.q_shape,torch.bfloat16)))
        context.saved_tensors=()
        if training:
            root=math.sqrt(self.scale)
            qs,ks=self._retire(score_query*root,k.float()*root)
            operands=self._score_operands(qs,ks,v)
            _,maximum,inverse=self._retire(*build_fp32_probability_forward(p)(*operands,
                self._buffer('statistics.pv',p.vector_shape,torch.float32),
                self._buffer('maximum',p.statistics_shape,torch.float32),
                self._buffer('inverse',p.statistics_shape,torch.float32)))
            context.save_for_backward(qs,ks,v,maximum,inverse)
            self.generation+=1;context.compact_module_generation=self.generation
            self.pending=context;self.checkpoint_calls+=1
        self.forward_calls+=1
        matrix=self.query_position.unpack(output,name='output')
        return matrix.reshape(batch,self.tokens,qg.heads,qg.logical_dimension).transpose(1,2)

    @torch.no_grad()
    def backward(self,context,gradient):
        qg,kg,p=self.query_geometry,self.kv_geometry,self.native_forward_plan
        if (self.pending is not context or getattr(context,'compact_module_generation',None)!=self.generation
                or len(context.saved_tensors)!=5 or gradient.shape!=(self.plan.batch,qg.heads,self.tokens,qg.logical_dimension)
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('compact module backward lost its current checkpoint/optimizer generation')
        qs,ks,value,maximum,inverse=context.saved_tensors
        shapes=(self.plan.q_shape,self.plan.kv_shape,self.plan.kv_shape,p.statistics_shape,p.statistics_shape)
        dtypes=(torch.float32,torch.float32,torch.bfloat16,torch.float32,torch.float32)
        if any(tuple(t.shape)!=shape or t.dtype!=dtype or t.device!=self.device
                for t,shape,dtype in zip(context.saved_tensors,shapes,dtypes,strict=True)):
            raise ValueError('compact module checkpoint changed actual logical/physical precision geometry')
        dy=self.query_position.pack(gradient.transpose(1,2).reshape(self.plan.batch*self.tokens,qg.logical_columns),name='dy')
        operands=self._score_operands(qs,ks,value)
        dy,=self._retire(dy.float())
        common=(*operands,dy,maximum,inverse)
        correction,=self._retire(build_fp32_probability_backward(self.native_backward_plans['row_correction'])(
            *common,self._buffer('row_correction',p.statistics_shape,torch.float32)))
        dq,=self._retire(build_separate_key_dq(self.separate_key_plan)(*common,correction,ks,
            self._buffer('dq.raw',p.vector_shape,torch.float32)))
        dk,dv=self._retire(*build_fp32_probability_backward(self.native_backward_plans['dkdv'])(*common,correction,
            self._buffer('dk.raw',p.vector_shape,torch.float32),self._buffer('dv.raw',p.vector_shape,torch.float32)))
        root=math.sqrt(self.scale)
        dq,dk,dv=self._retire(dq*root,(dk*root).bfloat16(),dv.bfloat16())
        if qg.heads!=kg.heads:
            reduction=build_bounded_gqa_reduce(self.group_plan)
            dk,dv=self._retire(*(reduction(t,self._buffer(role+'.group',self.plan.kv_shape,torch.bfloat16))
                for role,t in (('dk',dk),('dv',dv))))
        qm=self.query_position.backward(dq,name='dq')
        km=self.key_position.backward(dk,name='dk')
        vm=self.value_transport.unpack(dv,name='dv')
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return (qm.reshape(self.plan.batch,self.tokens,qg.heads,qg.logical_dimension),
            km.reshape(self.plan.batch,self.tokens,kg.heads,kg.logical_dimension),
            vm.reshape(self.plan.batch,self.tokens,kg.heads,kg.logical_dimension).transpose(1,2))

    def provenance(self):
        report=super().provenance()
        report.update(contract='two_axis_compiled_module_finite_mask_compact_checkpoint_candidate_v1',
            owner_class=type(self).__module__+'.'+type(self).__qualname__,configured_memory_policy=CANDIDATE_POLICY,
            attention_tile=[32,32],saved_forward='original compact FP32 qs/ks, BF16 V, FP32 row max/inverse only',
            score_query='actual compiled FP32 rotary before terminal BF16 SDK-primal cast',
            loss_forward='unchanged SDK HiFi2/BF16 compute; procedural actual explicit finite-min/negative-zero tiles',
            adjoint_checkpoint='FP32 probability/dP/dS recomputed in fixed32x32 native tiles; original dQ key distinct',
            no_full_mask_tensor=True,probability_checkpoint_bytes=0,full_adjoint_arena_bytes=0,
            no_Cq_times_S_or_S_times_Ck_attention_workspace=True,
            compact_checkpoint_shapes=[list(self.plan.q_shape),list(self.plan.kv_shape),list(self.plan.kv_shape),
                list(self.native_forward_plan.statistics_shape),list(self.native_forward_plan.statistics_shape)],
            owned_workspace={n:dict(shape=list(shape),dtype=str(dtype)) for n,(shape,dtype) in self.workspace_specs.items()},
            source_CB_bytes_per_phase=dict(SDK=self.sdk_plan.cb_bytes,statistics=self.native_forward_plan.cb_bytes,
                group=self.group_plan.cb_bytes,**{n:v.cb_bytes for n,v in self.native_backward_plans.items()}),
            forward_calls=self.forward_calls,checkpoint_calls=self.checkpoint_calls,backward_calls=self.backward_calls,
            source_bounds_NOT_actual_physical_memory_evidence=True,physical_peak='UNKNOWN',
            destination_cache_storage=dict(policy=getattr(self,'destination_cache_storage',PERSISTENT),
                completed_layer_cache_retirement=getattr(self,'completed_layer_destination_cache_retirement',False),
                captured_at_owner_construction=True,
                preexisting_complete_layer_boundary=True,
                checkpoint_references_and_joint_replay_NOT_replaced=True,
                containing_cache_retirement=self.destinations.boundary_release_provenance()),
            default_public_selected=False,whole_engine_two_axis_accepted=False)
        return report
