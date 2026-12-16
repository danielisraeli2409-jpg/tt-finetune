"""Native logical-head attention around physical tiled head storage.

Experimental coverage, not a model qualification claim. The historical default
retains TTNN Flash and recomputes SDK FW/LSE for backward. An explicit robust
statistics contract instead uses the owned forward and saves its actual BF16
output/FP32 LSE for owned streamed dQ/dKV. Per-head padding
is word transport, never a substitute query rescale or implicit physical-D scale.
An explicit observed contract may separately require BF16 query mul/div phases;
these are replayed in order and differentiated in reverse order, not collapsed
into score scaling. Their ordering relative to RoPE is currently unrepresented.
The existing aligned-head/Qwen owners are not routed through this class.
"""
import torch

from .dense_head_geometry import DenseHeadGeometry,DenseHeadTransport
from .dense_head_position import DenseHeadPosition
from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan


class DenseLogicalHeadAttention:
    def __init__(self,*,query_heads,kv_heads,logical_dimension,tokens,scale,
                 cosine,sine,device,destinations,execution_contract=None,statistics_precision='sdk',
                 fp32_split_contract=None,aligned_partial_split_contract=None,batch_size=1,bf16_split_contract=None):
        if statistics_precision not in ('sdk','fp32-scratch-adjoint-v2'):
            raise ValueError('logical-head attention needs an owned statistics precision contract')
        self.statistics_precision=statistics_precision
        self.masked_frame=None
        self.requires_masked_frame=False
        self.execution_contract=execution_contract
        self.aligned_partial_split_contract=aligned_partial_split_contract
        if aligned_partial_split_contract is not None and cosine is None:
            raise ValueError('aligned partial position needs its actual frozen rotary tables')
        self.query_geometry=DenseHeadGeometry.tiled(heads=query_heads,logical_dimension=logical_dimension)
        self.kv_geometry=DenseHeadGeometry.tiled(heads=kv_heads,logical_dimension=logical_dimension)
        self.device,self.destinations=torch.device(device),destinations
        expected_scale=self.query_geometry.attention_scale
        self.query_scale_operations=()
        if execution_contract is not None:
            from .dense_attention_semantics import DenseAttentionExecutionContract
            if not isinstance(execution_contract,DenseAttentionExecutionContract):
                raise ValueError('logical-head attention needs an actual observed execution contract')
            execution_contract.requires_streamed_sdpa()
            self.requires_masked_frame=bool(dict(execution_contract.sdpa_source_call).get("original_boolean_mask_operand"))
            if self.requires_masked_frame:
                self.boundary_scratch_names=self._masked_boundary_scratch_names
            expected_scale=execution_contract.score_scale
            self.query_scale_operations=execution_contract.query_scale_operations
        if (self.device.type not in ('cpu','xla') or self.device!=destinations.device
                or scale!=expected_scale
                or (cosine is None)!=(sine is None)):
            raise ValueError('logical-head attention needs its observed scale and shared execution device/tables')
        if self.query_scale_operations and cosine is not None:
            raise ValueError('query scaling relative to rotary needs an observed ordering contract')
        if bf16_split_contract is not None and (cosine is None or execution_contract is None
                or dict(execution_contract.position_provenance) != bf16_split_contract.provenance()):
            raise ValueError('shared BF16 tables must bind the observed SDPA position contract')
        if batch_size!=1 and (cosine is not None or fp32_split_contract is not None
                or aligned_partial_split_contract is not None or execution_contract is None):
            raise ValueError('batched logical-head attention needs its actual unrotated SDPA contract')
        self.plan=ExplicitScaleSDPAPlan(batch_size,query_heads,kv_heads,tokens,
                                      self.query_geometry.physical_dimension,float(scale))
        self.tokens,self.scale=tokens,float(scale)
        rows=batch_size*tokens
        self.query_transport=DenseHeadTransport(self.query_geometry,tokens=rows,
                                                device=device,destinations=destinations)
        self.kv_transport=DenseHeadTransport(self.kv_geometry,tokens=rows,
                                             device=device,destinations=destinations)
        self.query_position=self.key_position=None
        if cosine is not None:
            self.query_position=DenseHeadPosition(self.query_geometry,tokens=tokens,cosine=cosine,
                sine=sine,device=device,destinations=destinations,fp32_split_contract=fp32_split_contract,
                aligned_partial_split_contract=aligned_partial_split_contract,
                bf16_split_contract=bf16_split_contract,prefix='logical_head.position.q')
            self.key_position=DenseHeadPosition(self.kv_geometry,tokens=tokens,cosine=cosine,
                sine=sine,device=device,destinations=destinations,fp32_split_contract=fp32_split_contract,
                aligned_partial_split_contract=aligned_partial_split_contract,
                bf16_split_contract=bf16_split_contract,prefix='logical_head.position.k')

    def bind_original_masked_frame(self, frame):
        from .dense_masked_module_sdpa import MaskedModuleFrame
        if not self.requires_masked_frame or not isinstance(frame,MaskedModuleFrame):
            raise ValueError('This attention owner requires its observed explicit-mask contract')
        geo=frame.geometry
        q,k=self.query_geometry,self.kv_geometry
        if ((geo.batch,geo.heads,geo.kv,geo.tokens,geo.dimension)!=
                (self.plan.batch,q.heads,k.heads,self.tokens,q.logical_dimension)
                or q.logical_dimension!=q.physical_dimension or frame.scale!=self.scale
                or frame.require_current().device!=self.device or
                geo.gqa_mode!=dict(self.execution_contract.sdpa_source_call).get('observed_kv_mode')):
            raise ValueError('Frame mask, compact KV lineage, geometry or scale changed')
        if self.masked_frame is not None and self.masked_frame.producer_sha256!=frame.producer_sha256:
            raise ValueError('A later frame changed the authoritative mask producer')
        self.masked_frame=frame

    def _masked_boundary_scratch_names(self):
        if self.masked_frame is None:
            return ()
        return tuple('logical_head.masked.'+role for role,_,_ in self.masked_frame.geometry.destination_specs())

    @property
    def tensors(self):
        return () if self.query_position is None else (*self.query_position.tensors,*self.key_position.tensors)

    def rebind(self,mapping):
        if self.query_position is not None:
            self.query_position.rebind(mapping)
            self.key_position.rebind(mapping)

    def _heads(self,matrix,transport,name):
        g=transport.geometry
        return transport.pad(matrix,name=name).reshape(
            self.plan.batch,self.tokens,g.heads,g.physical_dimension).transpose(1,2)

    def _matrix(self,heads,transport,name):
        g=transport.geometry
        expected=(self.plan.batch,g.heads,self.tokens,g.physical_dimension)
        if heads.shape!=expected or heads.device!=self.device or heads.dtype!=torch.bfloat16:
            raise ValueError('logical-head attention result differs from its physical BF16 geometry')
        return transport.unpad(
            heads.transpose(1,2).reshape(self.plan.batch*self.tokens,g.physical_columns),name=name)

    def query_scale(self,value,*,backward=False):
        """FP32 scalar arithmetic -> BF16 at EACH observed operation boundary.

        Explicit promotion avoids TT scalar BF16 pre-rounding. Division remains
        division; do not replace it with a multiplied reciprocal or coalesce
        phases that are algebraically unity. These are native compiler ops on XLA.
        """
        from .dense_query_scaling import apply_bf16_query_phases
        return apply_bf16_query_phases(value,self.query_scale_operations,device=self.device,
            destinations=self.destinations,backward=backward)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        qg,kg=self.query_geometry,self.kv_geometry
        batch=self.plan.batch
        rows=batch*self.tokens
        if (query.shape!=(batch,self.tokens,qg.heads,qg.logical_dimension)
                or key.shape!=(batch,self.tokens,kg.heads,kg.logical_dimension)
                or value.shape!=(batch,kg.heads,self.tokens,kg.logical_dimension) or scale!=self.scale
                or any(t.device!=self.device or t.dtype!=torch.bfloat16 for t in (query,key,value))):
            raise ValueError('logical-head attention inputs differ from its observed projection ABI')
        qm=self.query_scale(query.reshape(rows,qg.logical_columns))
        km=key.reshape(rows,kg.logical_columns)
        q=(self._heads(qm,self.query_transport,'q') if self.query_position is None else
           self.query_position.forward(qm,name='q'))
        k=(self._heads(km,self.kv_transport,'k') if self.key_position is None else
           self.key_position.forward(km,name='k'))
        v=self._heads(value.transpose(1,2).reshape(rows,kg.logical_columns),self.kv_transport,'v')
        if self.requires_masked_frame:
            from .dense_masked_module_sdpa import module_masked_sdpa_forward
            if self.masked_frame is None:
                raise ValueError('The explicit SDPA caller needs its actual prepared input frame')
            frame=self.masked_frame
            mask=frame.require_current()
            result=module_masked_sdpa_forward(q,k,v,mask,scale=self.scale,gqa_mode=frame.geometry.gqa_mode)
            context.masked_module_frame=frame
            context.save_for_backward(q,k,v,mask)
        elif self.device.type=='xla' and self.statistics_precision!='sdk':
            from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import build_tt_lang_explicit_scale_sdpa
            fw=build_tt_lang_explicit_scale_sdpa(self.plan,statistics_precision=self.statistics_precision)
            out,stats=fw(q.reshape(self.plan.q_shape),k.reshape(self.plan.kv_shape),v.reshape(self.plan.kv_shape),
                self.destinations.buffer('logical_head.forward_output',self.plan.q_shape),
                self.destinations.buffer('logical_head.forward_lse',self.plan.stats_shape,torch.float32))
            result=out.reshape_as(q)
            context.save_for_backward(q,k,v,out,stats)
        elif self.device.type=='xla':
            import tt_torch.custom_ops  # noqa: F401
            result=torch.ops.tt.scaled_dot_product_attention(q,k,v,None,True,self.scale)
            context.save_for_backward(q,k,v)
        else:
            result=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,
                scale=self.scale,enable_gqa=qg.heads!=kg.heads)
            context.save_for_backward(q,k,v)
        logical=self._matrix(result,self.query_transport,'output')
        return logical.reshape(batch,self.tokens,qg.heads,qg.logical_dimension).transpose(1,2)

    @torch.no_grad()
    def backward(self,context,gradient):
        qg,kg=self.query_geometry,self.kv_geometry
        batch=self.plan.batch
        stable=self.device.type=='xla' and self.statistics_precision!='sdk' and not self.requires_masked_frame
        if (gradient.shape!=(batch,qg.heads,self.tokens,qg.logical_dimension)
                or gradient.device!=self.device or gradient.dtype!=torch.bfloat16
                or len(context.saved_tensors)!=(4 if self.requires_masked_frame else 5 if stable else 3)):
            raise ValueError('logical-head backward needs its saved physical forward and logical gradient')
        q,k,v=context.saved_tensors[:3]
        do=self._heads(gradient.transpose(1,2).reshape(batch*self.tokens,qg.logical_columns),self.query_transport,'do')
        if self.requires_masked_frame:
            from .dense_masked_module_sdpa import module_masked_sdpa_backward
            frame=context.masked_module_frame
            frame.require_current()
            # The standard layer boundary may rebind checkpoint leaves. This
            # fourth tensor is the generation saved with q/k/v by this forward.
            mask=context.saved_tensors[3]
            dq,dk,dv=module_masked_sdpa_backward(q,k,v,do,mask,scale=self.scale,
                gqa_mode=frame.geometry.gqa_mode,destinations=self.destinations,prefix='logical_head.masked')
        elif self.device.type=='xla':
            from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import build_tt_lang_explicit_scale_sdpa
            qm,km,vm=q.reshape(self.plan.q_shape),k.reshape(self.plan.kv_shape),v.reshape(self.plan.kv_shape)
            if stable:
                out,stats=context.saved_tensors[3:]
                bw=build_tt_lang_explicit_scale_sdpa(self.plan,backward=True,
                    statistics_precision=self.statistics_precision)
            else:
                fw=build_tt_lang_explicit_scale_sdpa(self.plan)
                out,stats=fw(qm,km,vm,
                    self.destinations.buffer('logical_head.recomputed_output',self.plan.q_shape),
                    self.destinations.buffer('logical_head.lse',self.plan.stats_shape,torch.float32))
                bw=build_tt_lang_explicit_scale_sdpa(self.plan,backward=True)
            dq,dk,dv=bw(do.reshape(self.plan.q_shape),qm,km,vm,out,stats,
                self.destinations.buffer('logical_head.dq',self.plan.q_shape),
                self.destinations.buffer('logical_head.dk',self.plan.kv_shape),
                self.destinations.buffer('logical_head.dv',self.plan.kv_shape))
            dq,dk,dv=dq.reshape_as(q),dk.reshape_as(k),dv.reshape_as(v)
        else:
            from tt_finetune.kernels.streamed_causal_attention import streamed_causal_attention_backward_reference
            dq,dk,dv=streamed_causal_attention_backward_reference(q,k,v,do,scale=self.scale)
        qm=(self._matrix(dq,self.query_transport,'dq') if self.query_position is None else
            self.query_position.backward(dq,name='dq'))
        km=(self._matrix(dk,self.kv_transport,'dk') if self.key_position is None else
            self.key_position.backward(dk,name='dk'))
        vm=self._matrix(dv,self.kv_transport,'dv')
        return (self.query_scale(qm,backward=True).reshape(batch,self.tokens,qg.heads,qg.logical_dimension),
                km.reshape(batch,self.tokens,kg.heads,kg.logical_dimension),
                vm.reshape(batch,self.tokens,kg.heads,kg.logical_dimension).transpose(1,2))


def observed_streamed_statistics_precision(execution_contract):
    """Generic ordinary-dense SDPA policy, never model/checkpoint dispatch.

    Eager probability boundaries must retain their separate execution owner.
    Qualified gated/resident Qwen owners do not call this ordinary-dense seam.
    Construction/resource/source checks still precede runtime execution.
    """
    if execution_contract is None:return 'sdk'
    from .dense_attention_semantics import DenseAttentionExecutionContract
    if not isinstance(execution_contract,DenseAttentionExecutionContract):
        raise ValueError('streamed precision requires an actual observed SDPA contract')
    if execution_contract.algorithm!='sdpa':return 'sdk'
    execution_contract.requires_streamed_sdpa()
    return 'fp32-scratch-adjoint-v2'
