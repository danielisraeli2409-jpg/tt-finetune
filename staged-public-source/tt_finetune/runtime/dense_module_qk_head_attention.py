"""Actual per-head RMS/module CHUNK + existing bounded native causal SDPA.

Separate raw-row owner; never borrows the indexed position inverse. Full actual
mask semantics require the typed finite-domain contract before allocation.
Native norm/attention numerical exactness and full-model acceptance are OPEN.
"""
import torch

from .dense_head_attention import DenseLogicalHeadAttention
from .dense_head_geometry import DenseHeadGeometry
from .dense_module_qk_position import DenseModuleQKPosition
from .dense_module_causal_domain import actual_finite_causal_mask,module_causal_domain
from .dense_row_head_position import DenseRowHeadPosition
from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan


class DenseModuleQKHeadAttention(DenseLogicalHeadAttention):
    def __init__(self,*,bucket,query_norm,key_norm,cosine,sine,device,destinations):
        self.domain=module_causal_domain(bucket,query_norm,key_norm,cosine,sine)
        observation=bucket.observation
        if (observation.gqa_mode not in ('mha','repeat_kv','enable_gqa')
                or type(observation.sdpa_enable_gqa) is not bool):
            raise ValueError('module head requires the actual SDPA/GQA consumer spelling')
        self.observation=observation
        observation.execution.requires_streamed_sdpa()
        layout=observation.fused_layout
        self.device,self.destinations=torch.device(device),destinations
        self.tokens,self.scale=observation.tokens,observation.execution.score_scale
        self.statistics_precision='fp32-scratch-adjoint-v2' if self.device.type=='xla' else 'sdk'
        self.query_geometry=DenseHeadGeometry.tiled(heads=layout.query_heads,logical_dimension=layout.head_dimension)
        self.kv_geometry=DenseHeadGeometry.tiled(heads=layout.kv_heads,logical_dimension=layout.head_dimension)
        self.plan=ExplicitScaleSDPAPlan(1,layout.query_heads,layout.kv_heads,self.tokens,layout.head_dimension,self.scale)
        common=dict(observation=observation,cosine=cosine,sine=sine,device=device,destinations=destinations)
        self.query_position=DenseModuleQKPosition(role='q',norm=query_norm,prefix='module.head.q',**common)
        self.key_position=DenseModuleQKPosition(role='k',norm=key_norm,prefix='module.head.k',**common)
        self.value_transport=DenseRowHeadPosition(heads=layout.kv_heads,tokens=self.tokens,dimension=layout.head_dimension,
            device=device,destinations=destinations,prefix='module.head.v')
        self.cpu_mask=actual_finite_causal_mask(bucket)
        from .dense_compiled_module_position import CompiledModuleChunkPositionContract
        self.sdk_loss_forward=isinstance(observation.position,CompiledModuleChunkPositionContract)
        if self.sdk_loss_forward and observation.gqa_mode not in ('mha','repeat_kv'):
            raise NotImplementedError('compiled module SDK profile needs actual MHA/explicit KV-repeat lineage')
        self.sdk_mask=(self.cpu_mask.to(self.device)
            if self.sdk_loss_forward and self.device.type=='xla' else None)

    @property
    def tensors(self):
        return (*super().tensors,*(() if self.sdk_mask is None else (self.sdk_mask,)))

    def rebind(self,mapping):
        super().rebind(mapping)
        if self.sdk_mask is not None:self.sdk_mask=mapping[id(self.sdk_mask)]

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        qg,kg,plan=self.query_geometry,self.kv_geometry,self.plan
        if (query.shape!=(1,self.tokens,qg.heads,qg.logical_dimension)
                or key.shape!=(1,self.tokens,kg.heads,kg.logical_dimension)
                or value.shape!=(1,kg.heads,self.tokens,kg.logical_dimension) or scale!=self.scale
                or any(item.dtype!=torch.bfloat16 or item.device!=self.device for item in (query,key,value))):
            raise ValueError('module QK attention differs from actual per-layer fused/head geometry')
        training=getattr(context,'training',True)
        q=self.query_position.forward(query.reshape(self.tokens,qg.logical_columns),name='q',save_backward=training)
        k=self.key_position.forward(key.reshape(self.tokens,kg.logical_columns),name='k',save_backward=training)
        v=self.value_transport.pack(value.transpose(1,2).reshape(self.tokens,kg.logical_columns),name='v')
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import build_tt_lang_explicit_scale_sdpa
            q,k,v=_device_data_leaves((q,k,v),allow_materialized_aliases=True)
            if self.sdk_loss_forward and getattr(self,'_original_replay_phase',False):
                from .dense_module_compiled_replay import module_compiled_checkpoint
                module_compiled_checkpoint(self,context,q,k,v)
            else:
                operation=build_tt_lang_explicit_scale_sdpa(plan,statistics_precision=self.statistics_precision)
                output,stats=operation(q,k,v,self.destinations.buffer('module.sdpa.output',plan.q_shape),
                    self.destinations.buffer('module.sdpa.lse',plan.stats_shape,torch.float32))
                context.save_for_backward(q,k,v,output,stats)
            if self.sdk_loss_forward:
                from .dense_module_sdk_forward import module_sdk_attention_forward
                # SDK remains the primal in BOTH phases. Adjoint checkpoints
                # are either the coherent native output/LSE pair or explicit
                # original-TT probability operands, never a mixed pair.
                output=module_sdk_attention_forward(
                    q.reshape(1,qg.heads,self.tokens,qg.logical_dimension),
                    k.reshape(1,kg.heads,self.tokens,kg.logical_dimension),
                    v.reshape(1,kg.heads,self.tokens,kg.logical_dimension),self.sdk_mask,
                    gqa_mode=self.observation.gqa_mode,scale=self.scale)
                output,=_device_data_leaves((output,),allow_materialized_aliases=True)
                output=output.reshape(plan.q_shape)
        else:
            output=self._cpu_sdpa(q,k,v).reshape(plan.q_shape)
            context.save_for_backward(q,k,v)
        matrix=self.query_position.unpack(output,name='output')
        return matrix.reshape(1,self.tokens,qg.heads,qg.logical_dimension).transpose(1,2)

    def _cpu_sdpa(self,q,k,v):
        qg,kg=self.query_geometry,self.kv_geometry
        query=q.reshape(1,qg.heads,self.tokens,qg.logical_dimension)
        key=k.reshape(1,kg.heads,self.tokens,kg.logical_dimension)
        value=v.reshape(1,kg.heads,self.tokens,kg.logical_dimension)
        if self.observation.gqa_mode=='repeat_kv':
            key=key.repeat_interleave(qg.heads//kg.heads,1)
            value=value.repeat_interleave(qg.heads//kg.heads,1)
        # Preserve the OBSERVED original CPU dispatcher contract. Explicit KV
        # repetition and enable_gqa can select different CPU attention kernels;
        # substituting the latter is not an original-training word oracle.
        return torch.nn.functional.scaled_dot_product_attention(
            query,key,value,attn_mask=self.cpu_mask,scale=self.scale,
            enable_gqa=self.observation.sdpa_enable_gqa)

    @torch.no_grad()
    def backward(self,context,gradient):
        qg,kg,plan=self.query_geometry,self.kv_geometry,self.plan
        compiled=getattr(context,'module_compiled_adjoint',False)
        if (gradient.shape!=(1,qg.heads,self.tokens,qg.logical_dimension)
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device
                or len(context.saved_tensors)!=(4+len(context.module_chunks) if compiled
                    else 5 if self.device.type=='xla' else 3)):
            raise ValueError('module QK attention adjoint requires its unchanged raw-row checkpoint')
        q,k,v=context.saved_tensors[:3]
        dy=self.query_position.pack(gradient.transpose(1,2).reshape(self.tokens,qg.logical_columns),name='dy')
        if compiled:
            from .dense_module_compiled_replay import module_compiled_backward
            dq,dk,dv=module_compiled_backward(self,context,dy)
        elif self.device.type=='xla':
            from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import build_tt_lang_explicit_scale_sdpa
            output,stats=context.saved_tensors[3:]
            operation=build_tt_lang_explicit_scale_sdpa(plan,backward=True,statistics_precision=self.statistics_precision)
            dq,dk,dv=operation(dy,q,k,v,output,stats,self.destinations.buffer('module.sdpa.dq',plan.q_shape),
                self.destinations.buffer('module.sdpa.dk',plan.kv_shape),self.destinations.buffer('module.sdpa.dv',plan.kv_shape))
        else:
            # CPU diagnostic oracle ONLY, never a native fallback. Use actual
            # finite-mask SDPA and its input adjoint rather than renaming an
            # implicit mask as the real model's CPU contract.
            with torch.enable_grad():
                leaves=tuple(item.detach().requires_grad_() for item in (q,k,v))
                output=self._cpu_sdpa(*leaves)
                dq,dk,dv=torch.autograd.grad(output,leaves,dy.reshape_as(output))
        qm=self.query_position.backward(dq.reshape(plan.q_shape),name='dq')
        km=self.key_position.backward(dk.reshape(plan.kv_shape),name='dk')
        vm=self.value_transport.unpack(dv.reshape(plan.kv_shape),name='dv')
        return (qm.reshape(1,self.tokens,qg.heads,qg.logical_dimension),
                km.reshape(1,self.tokens,kg.heads,kg.logical_dimension),
                vm.reshape(1,self.tokens,kg.heads,kg.logical_dimension).transpose(1,2))

    def provenance(self):
        joint=getattr(self,'module_joint_bound',False)
        return dict(contract='actual_fused_head_rms_module_chunk_raw_row_streamed_sdpa_v1',
            domain=self.domain.provenance(),query=self.query_position.provenance(),key=self.key_position.provenance(),
            statistics_precision=self.statistics_precision,
            saved_forward=('actual prescaled FP32 Q/K, BF16 V, FP32 P and complete-group destination arenas'
                if joint else 'actual post-norm/position Q/K, raw V, actual FW output/FP32 LSE'),
            loss_forward=('literal SDK explicit finite-mask and observed KV-repeat' if self.sdk_loss_forward
                else 'existing implicit-causal bounded SDPA'),
            adjoint_checkpoint=('existing compiled-TT FP32 probability/core, SDK primal NOT P@V'
                if joint else 'existing native causal output/LSE pair, NOT substituted SDK output'),
            adjoint_original_TT_exactness_accepted=False,
            CPU_path='actual explicit finite-mask reference only; never selected for XLA fallback',
            all_pending_norm_tensors_rebound=True,native_numerical_accepted=False,full_model_accepted=False,lifecycle_accepted=False)
