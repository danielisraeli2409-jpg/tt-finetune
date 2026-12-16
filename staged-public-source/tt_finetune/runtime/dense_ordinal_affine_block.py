"""Bounded original-ordinal fused-QKV block; preserve the affine/GELU adjoint.

Only attention storage/execution changes. Residual arrivals, the original
GELU-new forward/adjoint and the V,K,Q padded split adjoint stay literal.
"""
from dataclasses import replace
import math

import torch
import torch.nn.functional as F

from .dense_promoted_affine_block import (
    PromotedAffineBlock, affine_adjoint_pieces, gelu_forward, gelu_backward)
from .dense_ordinal_partial_block import OrdinalPartialAffineBlock
from .dense_ordinal_mha_attention import DenseOrdinalMHAAttention
from .dense_ordinal_probability_tiles import PreparedOrdinalProbability
from .dense_activation import ordinary_activation_forward,ordinary_activation_backward
from .dense_mlp_activation_observation import DenseMappedActivationObservation
from .dense_phased_dropout import PhasedDropoutFrame
from .dense_two_axis_phased_attention import DensePhasedTwoAxisAttention
from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
from .dense_qkv import FusedQKVLayout


from .dense_ordinal_source_norms import OriginalOrdinalSourceNorms


class OrdinalAffineBlock(OriginalOrdinalSourceNorms, PromotedAffineBlock):
    def __init__(self, projections, norms, *, tokens, query_heads, head_dimension,
                 epsilon, boundary, attention, fused_layout=None, observed_activation=None,
                 frozen_source_norms=None):
        phased=type(attention) is DensePhasedTwoAxisAttention and attention.plan.execution is not None
        if (set(projections)!={'qkv','o','up','down'} or set(norms)!={'input','post'}
                or any(type(n) is not int or n<=0 for n in (tokens,query_heads,head_dimension))
                or tokens%32 or head_dimension%32
                or not (type(attention) is DenseOrdinalMHAAttention or phased)
                or (attention.plan.heads,attention.plan.tokens,attention.plan.dimension)
                    !=(query_heads,tokens,head_dimension)
                or isinstance(epsilon,bool) or not math.isfinite(epsilon) or epsilon<=0):
            raise ValueError('ordinal affine block requires its bounded MHA/affine/GELU geometry')
        self.projections,self.norms=projections,norms
        self.tokens,self.heads,self.dimension=tokens,query_heads,head_dimension
        self.hidden=query_heads*head_dimension
        self.batch_size=attention.plan.batch_size;self.rows=self.batch_size*tokens
        self.fused_layout=fused_layout
        self.activation_kind=None
        if phased:
            if (type(fused_layout) is not FusedQKVLayout or fused_layout.ordering!='concat_qkv'
                    or (fused_layout.query_heads,fused_layout.kv_heads,fused_layout.head_dimension)
                       !=(query_heads,attention.plan.kv_heads,head_dimension)
                    or type(observed_activation) is not DenseMappedActivationObservation
                    or not isinstance(frozen_source_norms,dict) or set(frozen_source_norms)!={'input','post'}
                    or any(type(owner) is not SourceTTTrainableLayerNormBinding
                        or not owner.allow_frozen or owner.parameter_names or owner.input_dtype!=torch.float32
                        or owner.input_shape!=(self.batch_size,tokens,self.hidden)
                        for owner in frozen_source_norms.values())):
                raise ValueError('promoted functional block requires its actual fused split, activation and frozen norm VJP')
            self.activation_kind=observed_activation.direct_gelu_kind()
        elif any(v is not None for v in (fused_layout,observed_activation,frozen_source_norms)):
            raise ValueError('ordinal MHA cannot replace its qualified existing callers')
        width=fused_layout.output_width if phased else 3*self.hidden
        if (projections['qkv'].inputs,projections['qkv'].outputs)!=(self.hidden,width):
            raise ValueError('ordinal fused QKV differs from actual contiguous Q/K/V geometry')
        if (projections['o'].inputs,projections['o'].outputs)!=(self.hidden,self.hidden):
            raise ValueError('ordinal attention output geometry differs')
        if (projections['up'].inputs!=self.hidden or projections['down'].outputs!=self.hidden
                or projections['up'].outputs!=projections['down'].inputs):
            raise ValueError('ordinal ordinary MLP projection geometry differs')
        self.device=projections['qkv'].device
        if any(p.device!=self.device for p in projections.values()) or attention.device!=self.device:
            raise ValueError('ordinal MHA projections and attention require one device')
        self.epsilon,self.boundary,self.attention=epsilon,boundary,attention
        self.allowed=self.additive_mask=None;self.pending=None
        self._initialize_source_norm_ports()
        if phased:
            if (any(owner.device!=self.device for owner in frozen_source_norms.values())
                    or any(values!=(None,None) for values in self.norms.values())):
                raise ValueError('promoted frozen norms require their exclusive actual affine authority')
            self.norms={}
            self.native_norms=dict(frozen_source_norms)

    _check=OrdinalPartialAffineBlock._check
    _projection=OrdinalPartialAffineBlock._projection
    _projection_backward=OrdinalPartialAffineBlock._projection_backward

    @torch.no_grad()
    def forward(self, source, masks, *, save_backward=True):
        self._check(source)
        if self.pending is not None:
            raise RuntimeError('ordinal affine block has unconsumed backward state')
        frame=PhasedDropoutFrame if self.fused_layout is not None else PreparedOrdinalProbability
        if (set(masks)!={'probability','attention_output','mlp_output'}
                or type(masks['probability']) is not frame
                or type(save_backward) is not bool):
            raise ValueError('ordinal affine block needs its actual bounded probability input')
        for role in ('attention_output','mlp_output'):
            mask=masks[role]
            if mask.shape!=source.shape or mask.dtype!=torch.float32 or mask.device!=self.device:
                raise ValueError('ordinal affine linear stochastic input geometry differs')
        normalized,norm1=self._norm_forward('input',source,save_backward=save_backward)
        fused=self._projection('qkv',normalized)
        if self.fused_layout is None:
            query,key,value=fused.split(self.hidden,dim=-1)
            q,k,v=self._retire(*(part.reshape(self.batch_size,self.tokens,self.heads,self.dimension)
                .transpose(1,2) for part in (query,key,value)))
        else:
            q,k,v=self._retire(*(part.transpose(1,2) for part in self.fused_layout.split(fused)))
        head=self.attention.forward(q,k,v,masks['probability'],save_backward=save_backward)
        head=head.transpose(1,2).reshape_as(source)
        attention=self._projection('o',head)
        residual,=self._retire(attention*masks['attention_output']+source)
        post,norm2=self._norm_forward('post',residual,save_backward=save_backward)
        up=self._projection('up',post)
        if self.activation_kind is None:
            activated,gelu=gelu_forward(up)
            activated,gelu_source,tangent=self._retire(activated,*gelu)
            activation_checkpoint=(gelu_source,tangent)
        else:
            activated,checkpoint=ordinary_activation_forward(up,kind=self.activation_kind)
            if checkpoint.tanh is None:
                activated,saved=self._retire(activated,checkpoint.source)
                activation_checkpoint=replace(checkpoint,source=saved)
            else:
                activated,saved,tanh=self._retire(activated,checkpoint.source,checkpoint.tanh)
                activation_checkpoint=replace(checkpoint,source=saved,tanh=tanh)
        down=self._projection('down',activated)
        output,=self._retire(residual+down*masks['mlp_output'])
        self.generation+=1
        if save_backward:
            self.pending=dict(norm1=norm1,norm2=norm2,gelu=activation_checkpoint,
                attention_generation=self.attention.generation,
                masks={role:masks[role] for role in ('attention_output','mlp_output')})
        return output

    @torch.no_grad()
    def backward(self, gradient):
        self._check(gradient);saved=self.pending
        if saved is None:
            raise RuntimeError('ordinal affine backward requires its saved forward')
        parameters={};masks=saved['masks']
        activation=self._projection_backward('down',gradient*masks['mlp_output'],parameters)
        up=(gelu_backward(saved['gelu'],activation) if self.activation_kind is None
            else ordinary_activation_backward(saved['gelu'],activation))
        post=self._projection_backward('up',up,parameters)
        residual=self._norm_backward_with_residual('post',saved['norm2'],post,gradient)
        out=self._projection_backward('o',residual*masks['attention_output'],parameters)
        head,=self._retire(out.reshape(self.batch_size,self.tokens,self.heads,self.dimension).transpose(1,2))
        dq,dk,dv=self.attention.backward(head,expected_generation=saved['attention_generation'])
        dq,dk,dv=self._retire(dq,dk,dv)
        if self.fused_layout is None:
            q,k,v=(part.transpose(1,2).reshape(self.batch_size,self.tokens,self.hidden) for part in (dq,dk,dv))
            fused=(F.pad(v,(2*self.hidden,0))+F.pad(k,(self.hidden,self.hidden)))+F.pad(q,(0,2*self.hidden))
        else:
            fused=self.fused_layout.join(*(part.transpose(1,2) for part in (dq,dk,dv)))
        normalized=self._projection_backward('qkv',fused,parameters)
        result=self._norm_backward_with_residual('input',saved['norm1'],normalized,residual)
        self.pending=None
        return result,parameters
