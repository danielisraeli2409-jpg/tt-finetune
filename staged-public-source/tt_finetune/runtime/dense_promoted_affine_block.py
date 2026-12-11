"""Experimental typed FP32 sequential affine/ordinary decoder block.

No decoder autograd, model names, precision substitutions or legacy edits.
Explicit coefficient tensors are INPUTS from the qualified stochastic owner.
Projection callbacks own BF16 LoRA; batched matmul callbacks own FP32 attention.
The actual compiled-TT variance/mean adjoint and residual arrivals are retained.
This external component does not grant production/model/family admission.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AffineNormCheckpoint:
    centered: torch.Tensor
    reciprocal_std: torch.Tensor


@torch.no_grad()
def affine_forward(source, weight, bias, epsilon):
    if (source.ndim!=3 or source.shape[0]<=0 or source.dtype!=torch.float32
            or weight.shape!=(source.shape[-1],) or bias.shape!=weight.shape
            or weight.dtype!=torch.bfloat16 or bias.dtype!=weight.dtype
            or source.device!=weight.device or bias.device!=weight.device
            or not math.isfinite(epsilon) or epsilon<=0):
        raise ValueError('promoted affine norm needs actual B FP32 source/frozen BF16 affine')
    centered=source-source.mean(-1,keepdim=True)
    variance=(centered*centered).mean(-1,keepdim=True)
    reciprocal_std=torch.rsqrt(variance+epsilon)
    output=(centered*reciprocal_std)*weight.float()+bias.float()
    return output,AffineNormCheckpoint(centered,reciprocal_std)


@torch.no_grad()
def affine_adjoint_pieces(saved, gradient, weight):
    if (not isinstance(saved,AffineNormCheckpoint) or gradient.shape!=saved.centered.shape
            or gradient.dtype!=torch.float32 or gradient.device!=saved.centered.device):
        raise ValueError('promoted affine adjoint requires its actual FP32 checkpoint')
    weighted=gradient*weight.float()
    direct=weighted*saved.reciprocal_std
    variance_gradient=(weighted*saved.centered).sum(-1,keepdim=True)*-.5
    variance_gradient=variance_gradient*torch.pow(saved.reciprocal_std,3.)
    width=gradient.shape[-1]
    correction=(variance_gradient.repeat(1,1,width)/width)*saved.centered
    # Do not use 2*correction or the normalized-input analytic derivative.
    centered=(direct+correction)+correction
    mean=(-centered).sum(-1,keepdim=True).repeat(1,1,width)/width
    return centered,mean


@torch.no_grad()
def gelu_forward(source, *, retain_tangent=True):
    if source.dtype!=torch.float32:
        raise ValueError('promoted GELU requires actual FP32 projection output')
    tangent=_gelu_tangent(source) if retain_tangent else None
    # Established TT lowering fuses the actual GELU-new forward to TTNN GELU.
    # Its backward rematerializes the original FP32 tanh expression separately.
    return F.gelu(source,approximate='none'),(source,tangent)


def _gelu_tangent(source):
    return torch.tanh(math.sqrt(2./math.pi)*(source+.044715*torch.pow(source,3.)))


@torch.no_grad()
def gelu_backward(saved,gradient,*,checkpoint_boundary=None):
    source,tangent=saved
    if gradient.shape!=source.shape or gradient.dtype!=torch.float32:
        raise ValueError('promoted GELU adjoint differs from its FP32 checkpoint')
    if tangent is None:
        if checkpoint_boundary is None:
            raise ValueError('source-only GELU needs its actual completed checkpoint boundary')
        tangent,=checkpoint_boundary((_gelu_tangent(source),))
    half=source*.5
    dt=(gradient*half)*(1.-torch.pow(tangent,2.))
    direct_inner=dt*math.sqrt(2./math.pi)
    cubic=(direct_inner*.044715)*(torch.pow(source,2.)*3.)
    direct=(gradient*(tangent+1.))*.5
    return (direct_inner+cubic)+direct


class PromotedAffineBlock:
    def __init__(self,projections,norms,*,tokens,query_heads,head_dimension,epsilon,
                 matmul,boundary,allowed,additive_mask):
        if (set(projections)!={'qkv','o','up','down'} or set(norms)!={'input','post'}
                or tokens<=0 or tokens%32 or query_heads<=0 or head_dimension<=0 or head_dimension%32
                or allowed.shape!=(1,1,tokens,tokens) or allowed.dtype!=torch.bool
                or additive_mask.shape!=allowed.shape or additive_mask.dtype!=torch.bfloat16):
            raise ValueError('promoted block requires represented fused-QKV MHA/affine/GELU geometry')
        self.projections,self.norms=projections,norms
        self.tokens,self.heads,self.dimension=tokens,query_heads,head_dimension
        self.hidden=query_heads*head_dimension
        if projections['qkv'].inputs!=self.hidden or projections['qkv'].outputs!=3*self.hidden:
            raise ValueError('promoted fused QKV differs from actual contiguous Q/K/V geometry')
        if (projections['o'].inputs,projections['o'].outputs)!=(self.hidden,self.hidden):
            raise ValueError('promoted attention output geometry differs')
        if projections['up'].inputs!=self.hidden or projections['down'].outputs!=self.hidden or projections['up'].outputs!=projections['down'].inputs:
            raise ValueError('promoted ordinary MLP projection geometry differs')
        self.epsilon,self.matmul,self.boundary=epsilon,matmul,boundary
        self.allowed,self.additive_mask=allowed,additive_mask
        self.pending=None
        self.device=projections['qkv'].device

    def _check(self,value):
        if value.shape!=(1,self.tokens,self.hidden) or value.dtype!=torch.float32 or value.device!=self.device:
            raise ValueError('promoted block requires actual B1/T/H FP32 input or derivative')

    def _retire(self,*values):return tuple(self.boundary(tuple(values)))

    def _norm_forward(self,role,value):
        weight,bias=self.norms[role]
        output,saved=affine_forward(value,weight,bias,self.epsilon)
        output,centered,root=self._retire(output,saved.centered,saved.reciprocal_std)
        return output,AffineNormCheckpoint(centered,root)

    def _projection(self,role,value):
        result=self.projections[role].forward(value.reshape(self.tokens,-1))
        return result.reshape(1,self.tokens,-1)

    def _projection_backward(self,role,gradient,parameters):
        dx,*values=self.projections[role].backward(gradient.reshape(self.tokens,-1))
        parameters[role]=tuple(values)
        return dx.reshape(1,self.tokens,-1)

    @torch.no_grad()
    def forward(self,source,masks):
        self._check(source)
        if self.pending is not None:
            raise RuntimeError('promoted block has unconsumed backward state')
        if set(masks)!={'probability','attention_output','mlp_output'}:
            raise ValueError('promoted block needs all actual stochastic coefficient inputs')
        for role,mask in masks.items():
            expected=(1,self.heads,self.tokens,self.tokens) if role=='probability' else source.shape
            if mask.shape!=expected or mask.dtype!=torch.float32 or mask.device!=self.device:
                raise ValueError('promoted block stochastic coefficient dtype/physical shape differs')
        normalized,norm1=self._norm_forward('input',source)
        qkv=self._projection('qkv',normalized)
        query,key,value=qkv.split(self.hidden,dim=-1)
        q=query.reshape(1,self.tokens,self.heads,self.dimension).transpose(1,2)
        k=key.reshape(1,self.tokens,self.heads,self.dimension).transpose(1,2)
        v=value.reshape(1,self.tokens,self.heads,self.dimension).transpose(1,2)
        q,k,v=self._retire(q,k,v)
        scores=self.matmul(q,k,role='qk',transpose_b=True)/math.sqrt(self.dimension)
        scores=torch.where(self.allowed,scores,torch.finfo(torch.float32).min)
        scores=scores+self.additive_mask.float()
        probability=torch.softmax(scores,dim=-1)
        dropped=probability*masks['probability']
        probability,dropped=self._retire(probability,dropped)
        head=self.matmul(dropped,v,role='pv').transpose(1,2).reshape_as(source)
        attention=self._projection('o',head)
        residual,=self._retire(attention*masks['attention_output']+source)
        post,norm2=self._norm_forward('post',residual)
        up=self._projection('up',post)
        activated,gelu=gelu_forward(up)
        activated,gelu_source,tangent=self._retire(activated,*gelu)
        down=self._projection('down',activated)
        output,=self._retire(residual+down*masks['mlp_output'])
        self.pending=dict(norm1=norm1,norm2=norm2,q=q,k=k,v=v,probability=probability,
            dropped=dropped,gelu=(gelu_source,tangent),masks=dict(masks))
        return output

    @torch.no_grad()
    def backward(self,gradient):
        self._check(gradient)
        saved=self.pending
        if saved is None:
            raise RuntimeError('promoted block backward needs actual saved state')
        parameters={};masks=saved['masks']
        down=gradient*masks['mlp_output']
        activation=self._projection_backward('down',down,parameters)
        up=gelu_backward(saved['gelu'],activation)
        post=self._projection_backward('up',up,parameters)
        centered,mean=affine_adjoint_pieces(saved['norm2'],post,self.norms['post'][0])
        # Actual joint graph joins the residual BEFORE the mean correction.
        residual,=self._retire((gradient+centered)+mean)
        out=self._projection_backward('o',residual*masks['attention_output'],parameters)
        head=out.reshape(1,self.tokens,self.heads,self.dimension).transpose(1,2)
        head,=self._retire(head)
        dv=self.matmul(saved['dropped'],head,role='dv',transpose_a=True)
        dp=self.matmul(head,saved['v'],role='dp',transpose_b=True)*masks['probability']
        ds=torch.ops.aten._softmax_backward_data.default(dp,saved['probability'],-1,torch.float32)
        ds=torch.where(self.allowed,ds,0.)/math.sqrt(self.dimension)
        ds,=self._retire(ds)
        # Preserve original Q.T@dScore then transpose for dK, not dScore.T@Q.
        dk=self.matmul(saved['q'],ds,role='dk',transpose_a=True).transpose(-1,-2)
        dq=self.matmul(ds,saved['k'],role='dq')
        dq,dk,dv=self._retire(dq,dk,dv)
        q,k,v=(value.transpose(1,2).reshape(1,self.tokens,self.hidden) for value in (dq,dk,dv))
        # Original split/slice adjoint arrives V,K,Q with explicit +0 padding.
        # Concatenation alone is not the signed-zero/reduction contract.
        fused=(F.pad(v,(2*self.hidden,0))+F.pad(k,(self.hidden,self.hidden)))+F.pad(q,(0,2*self.hidden))
        normalized=self._projection_backward('qkv',fused,parameters)
        centered,mean=affine_adjoint_pieces(saved['norm1'],normalized,self.norms['input'][0])
        result,=self._retire((residual+centered)+mean)
        self.pending=None
        return result,parameters

