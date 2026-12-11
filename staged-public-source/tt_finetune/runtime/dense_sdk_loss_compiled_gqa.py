"""Distinct SDK loss / compiled original-GQA adjoint checkpoint contract.

Expand BF16 positioned K BEFORE FP32 root scaling. Repeating an already
scaled FP32 key can select a rounded transport path. The probability and
resident backward kernels themselves are existing implementations. Old SDK,
module-QK, compiled-MHA and Qwen owners remain unchanged.
"""
import math
import torch

from .dense_sdk_loss_forward_attention import DenseSDKLossForwardAttention

CONTRACT = 'sdk_loss_compiled_gqa_BF16_expand_FP32_root_adjoint_v1'


def compiled_gqa_geometry_matches(*, query_heads, kv_heads, tokens, dimension):
    if (any(type(v) is not int for v in (query_heads,kv_heads,tokens,dimension))
            or tokens!=128 or dimension!=128 or kv_heads<=0
            or query_heads<=kv_heads or query_heads%kv_heads):
        return False
    from tt_finetune.kernels.native_composed_attention_autograd import _head_chunks
    try:
        return len(_head_chunks(sequence=tokens,query_heads=query_heads,kv_heads=kv_heads))==1
    except ValueError:
        return False


def compiled_gqa_checkpoint(owner,context,q,k,v):
    from .segmented_resident_engine import _device_data_leaves
    from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability
    from tt_finetune.kernels.native_composed_attention_autograd import _head_chunks
    hq,hk,t,d=owner.query_geometry.heads,owner.kv_geometry.heads,owner.tokens,owner.query_geometry.logical_dimension
    if (not compiled_gqa_geometry_matches(query_heads=hq,kv_heads=hk,tokens=t,dimension=d)
            or q.shape!=(1,hq,t,d) or k.shape!=(1,hk,t,d) or v.shape!=k.shape
            or any(x.dtype!=torch.bfloat16 or x.device!=owner.device for x in (q,k,v))):
        raise ValueError('compiled GQA checkpoint changed its actual BF16 positioned head ABI')
    def leaves(values):
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)
    root=math.sqrt(owner.scale)
    qs,ks=leaves((q.float()*root,k.float()*root))
    # This retirement is an intentional precision/transport boundary, not an
    # algebraically interchangeable expand of FP32 ks.
    expanded_bf16,=leaves((k.repeat_interleave(hq//hk,dim=1),))
    expanded,=leaves((expanded_bf16.float()*root,))
    p=build_compiled_probability(heads=hq,tokens=t,head_dimension=d)(qs,expanded,owner.sdk_mask,
        owner.destinations.buffer('raw_compiled_gqa.probability',(1,hq,t,t),torch.float32))
    qs,ks,v,p=leaves((qs,ks,v,p))
    chunks=_head_chunks(sequence=t,query_heads=hq,kv_heads=hk)
    arenas=tuple(owner.destinations.buffer(f'raw_compiled_gqa.adjoint.{i}',
        ((q1-q0+2*(k1-k0))*t,d),torch.float32) for i,(q0,q1,k0,k1) in enumerate(chunks))
    context.module_compiled_adjoint=True
    context.module_chunks,context.module_root=chunks,root
    context.compiled_gqa_owner,context.compiled_gqa_consumed=owner,False
    context.save_for_backward(qs,ks,v,p,*arenas)


class DenseSDKLossCompiledGQA(DenseSDKLossForwardAttention):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        if not compiled_gqa_geometry_matches(query_heads=self.query_geometry.heads,
                kv_heads=self.kv_geometry.heads,tokens=self.tokens,dimension=self.query_geometry.logical_dimension):
            raise ValueError('compiled GQA adjoint requires its explicit aligned single-wave B1/S128/D128 geometry')
        allowed=torch.arange(self.tokens)[:,None]>=torch.arange(self.tokens)[None,:]
        mask=torch.where(allowed,torch.tensor(0.,dtype=torch.float32),torch.tensor(float('-inf'),dtype=torch.float32))
        self.sdk_mask=mask.reshape(1,1,self.tokens,self.tokens).to(self.device)

    @property
    def tensors(self):
        return (*super().tensors,self.sdk_mask)

    def rebind(self,mapping):
        replacement=mapping.get(id(self.sdk_mask))
        if (not isinstance(replacement,torch.Tensor) or replacement.shape!=self.sdk_mask.shape
                or replacement.dtype!=torch.float32 or replacement.device!=self.device):
            raise ValueError('compiled GQA causal mask lost its frozen FP32 boundary')
        super().rebind(mapping)
        self.sdk_mask=replacement

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if self.device.type!='xla':
            raise NotImplementedError('compiled GQA execution requires TT; HOST structural tests are not an oracle')
        if hasattr(context,'compiled_gqa_owner'):
            raise RuntimeError('compiled GQA forward cannot replace a live or consumed checkpoint')
        result=super().forward(context,query,key,value,scale)
        q,k,v=context.saved_tensors[:3]
        compiled_gqa_checkpoint(self,context,q,k,v)
        return result

    @torch.no_grad()
    def backward(self,context,gradient):
        from .dense_module_compiled_replay import module_compiled_backward
        hq,hk,t,d=self.query_geometry.heads,self.kv_geometry.heads,self.tokens,self.query_geometry.logical_dimension
        if (getattr(context,'compiled_gqa_owner',None) is not self
                or getattr(context,'compiled_gqa_consumed',True)
                or not getattr(context,'module_compiled_adjoint',False)
                or len(context.saved_tensors)!=5 or gradient.shape!=(1,hq,t,d)
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('compiled GQA adjoint lost its same-owner unconsumed checkpoint or BF16 gradient')
        raw=module_compiled_backward(self,context,gradient)
        dq,dk,dv=(x.reshape(1,h,t,d).bfloat16() for x,h in zip(raw,(hq,hk,hk),strict=True))
        # The raw reference casts dQ BEFORE inverse partial position, unlike
        # the separately qualified module-QK FP32 query-adjoint contract.
        qm=self.query_position.backward(dq,name='raw_compiled_gqa.dq')
        km=self.key_position.backward(dk,name='raw_compiled_gqa.dk')
        vm=self._matrix(dv,self.kv_transport,'raw_compiled_gqa.dv')
        context.compiled_gqa_consumed=True
        return (qm.reshape(1,t,hq,d),km.reshape(1,t,hk,d),vm.reshape(1,t,hk,d).transpose(1,2))

    def provenance(self):
        return dict(contract=CONTRACT,loss_forward='unchanged existing TTNN SDK causal SDPA',
            adjoint_checkpoint='BF16 K expansion before FP32 root; existing FP32 probability/core',
            query_adjoint_boundary='BF16 before unchanged inverse partial position',
            complete_GQA_groups=True,single_complete_group_wave=True,
            existing_kernel_sources_unchanged=True,default_attention_owners_unchanged=True,
            whole_model_numerical_accepted=False,lifecycle_accepted=False)
