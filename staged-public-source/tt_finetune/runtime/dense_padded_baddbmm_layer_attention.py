"""Logical head / physical word storage around actual frozen-baddbmm math.

Explicit component only; not wired to public admission. Alpha/bias/softmax
semantics remain from the actual LOGICAL consumer. Per-head zero padding is
native word transport, never model channels or a physical-width scale.
"""
import torch

from .dense_baddbmm_layer_attention import DenseFrozenBaddbmmLayerAttention
from .dense_baddbmm_observation import DenseBaddbmmAttentionObservation
from .dense_head_geometry import DenseHeadGeometry,DenseHeadTransport


class DensePaddedFrozenBaddbmmLayerAttention(DenseFrozenBaddbmmLayerAttention):
    def __init__(self,*,observation,tokens,device,destinations,dropout_controller=None):
        if not isinstance(observation,DenseBaddbmmAttentionObservation) or observation.head_dimension%32==0:
            raise ValueError('padded frozen baddbmm requires an actual untiled logical head consumer')
        self.query_geometry=DenseHeadGeometry.tiled(heads=observation.query_heads,logical_dimension=observation.head_dimension)
        self.kv_geometry=DenseHeadGeometry.tiled(heads=observation.kv_heads,logical_dimension=observation.head_dimension)
        super().__init__(observation=observation,tokens=tokens,device=device,destinations=destinations,
            dropout_controller=dropout_controller,_physical_dimension=self.query_geometry.physical_dimension)
        self.query_transport=DenseHeadTransport(self.query_geometry,tokens=tokens,device=device,destinations=destinations)
        self.kv_transport=DenseHeadTransport(self.kv_geometry,tokens=tokens,device=device,destinations=destinations)

    def _physical(self,value,transport,name):
        g,p=transport.geometry,self.plan
        if (value.shape!=(1,p.tokens,g.heads,g.logical_dimension)
                or value.dtype!=torch.bfloat16 or value.device!=self.device):
            raise ValueError('padded frozen score source differs from its logical projection geometry')
        matrix=transport.pad(value.reshape(p.tokens,g.logical_columns),name=name)
        matrix,=self.owner._retire(matrix)
        return matrix.reshape(1,p.tokens,g.heads,g.physical_dimension).transpose(1,2)

    def _logical(self,value,transport,name,*,token_major):
        g,p=transport.geometry,self.plan
        if (value.shape!=(1,g.heads,p.tokens,g.physical_dimension)
                or value.dtype!=torch.bfloat16 or value.device!=self.device):
            raise ValueError('padded frozen score result differs from its physical word geometry')
        matrix=transport.unpad(value.transpose(1,2).reshape(p.tokens,g.physical_columns),name=name)
        matrix,=self.owner._retire(matrix)
        logical=matrix.reshape(1,p.tokens,g.heads,g.logical_dimension)
        return logical if token_major else logical.transpose(1,2)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if scale!=self.contract.score_scale:
            raise ValueError('padded frozen baddbmm must retain its actual post-score scale contract')
        q=self._physical(query,self.query_transport,'frozen.query')
        k=self._physical(key,self.kv_transport,'frozen.key')
        v=self._physical(value.transpose(1,2),self.kv_transport,'frozen.value')
        q,k,v=self.owner._retire(q,k,v)
        result=self.owner.forward(context,q,k,v,training=getattr(context,'training',True))
        return self._logical(result,self.query_transport,'frozen.output',token_major=False)

    @torch.no_grad()
    def backward(self,context,gradient):
        physical=self._physical(gradient.transpose(1,2),self.query_transport,'frozen.gradient')
        physical,=self.owner._retire(physical)
        dq,dk,dv=self.owner.backward(context,physical)
        return (self._logical(dq,self.query_transport,'frozen.dq',token_major=True),
            self._logical(dk,self.kv_transport,'frozen.dk',token_major=True),
            self._logical(dv,self.kv_transport,'frozen.dv',token_major=False))

    def provenance(self):
        return dict(contract='actual_frozen_baddbmm_logical_head_physical_word_padding_v1',
            logical_head_dimension=self.query_geometry.logical_dimension,
            physical_head_dimension=self.query_geometry.physical_dimension,
            actual_alpha=self.observation.alpha,actual_beta=self.observation.beta,
            observed_consumer=self.observation.provenance(),native_model_accepted=False,
            native_numerical_accepted=False)
