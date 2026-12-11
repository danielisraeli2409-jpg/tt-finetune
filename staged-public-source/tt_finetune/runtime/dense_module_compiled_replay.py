"""Explicit joint-TT checkpoints for sequential RMS/fused module-QK blocks.

Reported forward remains SDK attention / fused SiLU. Joint-training checkpoint
forward still uses SDK attention (NOT P@V), but the observed FP32 sigmoid SiLU
grammar. The adjoint uses the existing original-TT FP32 probability/core. This
is an experimental numerical profile, not automatic accuracy acceptance.
"""
import math
import torch

from .dense_compiled_replay import DenseCompiledReplay


def module_compiled_checkpoint(owner, context, q, k, v):
    from tt_finetune.kernels.native_composed_attention_autograd import _head_chunks
    from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability
    from .segmented_resident_engine import _device_data_leaves
    qh,kh,tokens,dim=owner.query_geometry.heads,owner.kv_geometry.heads,owner.tokens,owner.query_geometry.logical_dimension
    root=math.sqrt(owner.scale)
    qs,ks=_device_data_leaves((q.float()*root,k.float()*root),allow_materialized_aliases=True)
    expanded=ks.reshape(1,kh,tokens,dim).repeat_interleave(qh//kh,dim=1)
    p=build_compiled_probability(heads=qh,tokens=tokens,head_dimension=dim)(
        qs.reshape(1,qh,tokens,dim),expanded,owner.sdk_mask.float(),
        owner.destinations.buffer('module.compiled.probability',(1,qh,tokens,tokens),torch.float32))
    qs,ks,v,p=_device_data_leaves((qs,ks,v,p),allow_materialized_aliases=True)
    chunks=_head_chunks(sequence=tokens,query_heads=qh,kv_heads=kh)
    arenas=tuple(owner.destinations.buffer(f'module.compiled.adjoint.{i}',
        ((q1-q0+2*(k1-k0))*tokens,dim),torch.float32) for i,(q0,q1,k0,k1) in enumerate(chunks))
    context.module_compiled_adjoint=True
    context.module_chunks,context.module_root=chunks,root
    context.save_for_backward(qs,ks,v,p,*arenas)


def module_compiled_backward(owner, context, dy):
    from tt_finetune.kernels.tt_lang_attention_resident_backward import build_tt_lang_attention_resident_backward
    qh,kh,tokens,dim=owner.query_geometry.heads,owner.kv_geometry.heads,owner.tokens,owner.query_geometry.logical_dimension
    qs,ks,value,p,*arenas=context.saved_tensors
    if len(arenas)!=len(context.module_chunks):
        raise ValueError('module compiled adjoint lost its complete group arenas')
    qs,ks,value,dy=(v.reshape(1,h,tokens,dim) for v,h in ((qs,qh),(ks,kh),(value,kh),(dy,qh)))
    parts=[[],[],[]]
    for (q0,q1,k0,k1),arena in zip(context.module_chunks,arenas,strict=True):
        hq,hk=q1-q0,k1-k0
        core=build_tt_lang_attention_resident_backward(sequence_length=tokens,query_heads=hq,kv_heads=hk,
            head_dim=dim,scale=1.,dtype_name='float32',compiled_tt_fp32_contract=True,
            prescaled_qk_root_scale=context.module_root,prescaled_query_fp32=True)
        packed=core(p[:,q0:q1].reshape(hq*tokens,tokens),dy[:,q0:q1].float().reshape(hq*tokens,dim),
            qs[:,q0:q1].reshape(hq*tokens,dim),ks[:,k0:k1].reshape(hk*tokens,dim),
            value[:,k0:k1].float().reshape(hk*tokens,dim),arena)
        qr,kr=hq*tokens,hk*tokens
        for category,(values,part,heads) in enumerate(zip(parts,
                (packed[:qr],packed[qr:qr+kr],packed[qr+kr:qr+2*kr]),(hq,hk,hk),strict=True)):
            # Query has no grouped BF16 reduction before inverse position in
            # the actual joint. K/V retain their per-head BF16/GQA boundaries.
            rounded_part=part if category==0 else part.bfloat16()
            values.append(rounded_part.reshape(1,heads,tokens,dim))
    return tuple(torch.cat(values,dim=1).reshape(heads*tokens,dim)
        for values,heads in zip(parts,(qh,kh,kh),strict=True))


class DenseModuleCompiledReplay(DenseCompiledReplay):
    """One optimizer/checkpoint generation; reuse the existing replay lifecycle."""
    def __init__(self,engine):
        from .dense_module_qk_rms_layer import DenseModuleQKRMSLayer
        from .dense_compiled_module_position import CompiledModuleChunkPositionContract
        from .dense_literal_norm import DenseLiteralNorm
        layers=engine.chain.layers
        if (engine.device.type!='xla' or engine.global_edges is not None or engine.dropout_controller is not None
                or not layers or engine._pending_shape is not None or engine._pending_gradients is not None
                or engine.chain._failed or engine.chain._pending):
            raise ValueError('module joint replay needs its healthy actual no-dropout native engine')
        sequence=engine.packed.shape.sequence_length
        if (type(sequence) is not int or sequence<=0 or sequence%32
                or engine.sequence_buckets!=(sequence,)):
            raise ValueError('module joint replay requires one actual tiled physical bucket')
        for layer in layers:
            if (not isinstance(layer,DenseModuleQKRMSLayer) or layer.contract.parallel or layer.post_norm
                    or layer.pending is not None or layer.gated_mlp.pending is not None
                    or not isinstance(layer.module_causal_bucket.observation.position,CompiledModuleChunkPositionContract)
                    or layer.gated_mlp.observation.product_order!=('activated_gate','up')
                    or not layer.logical_head_attention.sdk_loss_forward
                    or any(not isinstance(position.norm,DenseLiteralNorm)
                        or position.norm.adjoint_boundary!='caller'
                        for position in (layer.logical_head_attention.query_position,
                                         layer.logical_head_attention.key_position))
                    or any(not isinstance(norm,DenseLiteralNorm) or norm.adjoint_boundary!='consumer'
                        for norm in layer.native_norms.values())
                    or any(not p.logical_rank > 0 or p.lora_scale!=1. for p in layer.layer.projections)):
                raise ValueError('module joint replay differs from the actual compiled module/fused-SiLU checkpoint contract')
        self.engine=engine
        self.input_hidden=self.parameters=self.replay_hidden=self.float_top=None
        self.ready=False;self.replay_calls=0
        self.final_norm_matrix_boundaries=0
        self.adjacent_norm_handoffs,self.branch_arrivals=[],[]
        for layer in layers:
            layer.compiled_replay_owner=self
            layer.logical_head_attention.module_joint_bound=True

    def retire_final_norm_adjoint(self, norm, rounded, raw):
        """Own the joint's matrix root before the causal leading-one view.

        The existing literal caller arithmetic is unchanged. Retiring the 3D
        causal view instead selects scalar-power in TT lowering, whereas the
        actual joint's matrix consumer selects tensor-power. This boundary is
        explicit and limited to this typed experimental replay owner; other
        accepted replay/final-norm paths retain their existing roots.
        """
        from .dense_literal_norm import DenseLiteralNorm
        self.require_head_replay(self.replay_hidden)
        shape=(getattr(self.engine.packed.shape,'batch_size',1)*self.engine.packed.shape.sequence_length,
               self.engine.packed.shape.hidden_features)
        if (not isinstance(norm,DenseLiteralNorm) or norm.prefix!='final_native_norm'
                or norm.adjoint_boundary!='consumer' or (norm.rows,norm.width)!=shape
                or rounded.shape!=shape or raw.shape!=shape
                or rounded.dtype!=torch.bfloat16 or raw.dtype!=torch.float32
                or rounded.device!=self.engine.device or raw.device!=self.engine.device):
            raise ValueError('module final norm needs its actual BF16/F32 matrix adjoint roots')
        values=norm._boundary((rounded,raw))
        if (len(values)!=2 or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip((rounded,raw),values,strict=True))):
            raise ValueError('module final norm matrix retirement changed its adjoint ABI')
        self.final_norm_matrix_boundaries+=1
        return values

    @torch.no_grad()
    def backward_layer(self,owner,gradient):
        saved=owner.pending
        if (saved is None or saved['generation']!=owner.generation
                or gradient.shape!=(owner.tokens,owner.descriptor.hidden_size)
                or gradient.dtype!=torch.bfloat16 or gradient.device!=owner.device):
            raise RuntimeError('module joint adjoint lost its exact pending generation')
        if owner is self.engine.chain.layers[-1]:
            handoff=self.float_top
            if handoff is None or handoff[1] is not self.engine.optimizer_state:
                raise RuntimeError('module joint final norm lost the optimizer generation')
            self.float_top=None  # Sequential pre-norm consumes the rounded BF16 top, not a new adjacent norm.
            self.adjacent_norm_handoffs.append(dict(step=len(self.adjacent_norm_handoffs)+1,
                final_raw_NOT_an_adjacent_norm_input=True,residual_dtype='torch.bfloat16'))
        post,named=owner.gated_mlp.backward(gradient,adapter_gradient_first=True)
        mlp_dx=owner.native_norms[owner.contract.mlp_norm].backward(saved['norms'][owner.contract.mlp_norm],post)
        residual=owner._add(gradient,mlp_dx,'module_joint.backward_residual')
        head,values=owner.projections['o'].backward(residual,adapter_gradient_first=True);named.update(values)
        dq,dk,dv=owner.logical_head_attention.backward(saved['attention'],
            head.reshape(getattr(owner,'batch_size',1),getattr(owner,'sequence_length',owner.tokens),
                         owner.query_heads,owner.head_dimension).transpose(1,2))
        fused=owner.layout.join(dq,dk,dv.transpose(1,2)).reshape(owner.tokens,-1)
        attention,values=owner.projections['qkv'].backward(fused,adapter_gradient_first=True);named.update(values)
        dx=owner.native_norms[owner.contract.attention_norm].backward(saved['norms'][owner.contract.attention_norm],attention)
        dx=owner._add(residual,dx,'module_joint.backward_input')
        owner.pending=None
        self.branch_arrivals.append(dict(layer=owner.layer.index,fused_QKV_and_gate_up_kept_single_owners=True,
            residual_join_after_each_norm=True,adapter_gradient_first=True))
        return dx,named

    def provenance(self):
        report=super().provenance()
        report.update(actual_block_semantic='sequential_pre_norm_fused_module_QK',
            attention_checkpoint_primal='SDK explicit-mask output, NOT FP32 P@V',
            activation_checkpoint_primal='FP32 sigmoid/multiply -> BF16 -> BF16 up product',
            attention_adjoint='existing compiled FP32 probability/core with complete GQA groups',
            query_position_adjoint='scaled FP32 Query until literal inverse-position terminal BF16 cast',
            final_norm_adjoint_root='BF16/F32 matrices retired before causal leading-one view',
            final_norm_matrix_boundaries=getattr(self,'final_norm_matrix_boundaries',0),
            per_head_norm_adjoint_root='recorded shaped caller retired before fused-QKV word transport',
            adjacent_final_to_branch_norm_FP32_adjoint=False,numerical_accepted=False)
        return report
