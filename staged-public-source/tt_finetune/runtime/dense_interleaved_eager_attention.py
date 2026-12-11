"""Observed BF16 projection -> FP32 interleaved position -> bounded eager bridge.

Experimental composition only, NOT planner/public permission. Native Q/K
derivatives stay FP32 until each rotary product crosses its actual BF16
boundary. This must never borrow the old eager bridge's early BF16 cast.
Untiled heads and query-scalar ordering relative to position still fail closed.
"""
import torch

from .dense_eager_layer_attention import DenseEagerLayerAttention
from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_interleaved_position_observation import InterleavedPositionObservation
from .dense_interleaved_rope import DenseInterleavedMixedRope


class DenseInterleavedEagerAttention(DenseEagerLayerAttention):
    def __init__(self,*,position,contract,mask_contract,tokens,device,destinations,
                 dropout_controller=None,batch_size=1):
        if (not isinstance(position,InterleavedPositionObservation) or position.observed_tokens!=tokens
                or not isinstance(contract,DenseAttentionExecutionContract)
                or contract.algorithm!='eager' or contract.query_scale_operations or contract.query_scale_phases
                or any(dtype!=torch.float32 for dtype in (contract.score_operand_dtype,
                    contract.score_output_dtype,contract.softmax_input_dtype,contract.softmax_output_dtype))
                or contract.probability_dtype!=torch.bfloat16):
            raise ValueError('interleaved eager bridge needs actual per-bucket caller and FP32 score/softmax contract without unowned query ordering')
        super().__init__(query_heads=position.query_heads,kv_heads=position.kv_heads,
            dimension=position.head_dimension,tokens=tokens,contract=contract,
            mask_contract=mask_contract,device=device,destinations=destinations,
            dropout_controller=dropout_controller,**(dict(batch_size=batch_size) if batch_size!=1 else {}))
        sine,cosine=position.tables(tokens)
        self.position_contract=position
        self.position=DenseInterleavedMixedRope(sine,cosine,
            head_dimension=position.head_dimension,split_prefix_tail=position.split_prefix_tail,
            device=device,destinations=destinations,**(dict(batch_size=batch_size) if batch_size!=1 else {}))

    @property
    def tensors(self):
        return self.position.tensors

    def rebind(self,mapping):
        self.position.rebind(mapping)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        p=self.plan
        batch=getattr(self,'batch_size',1)
        if (query.shape!=(batch,p.tokens,p.query_heads,p.dimension)
                or key.shape!=(batch,p.tokens,p.kv_heads,p.dimension)
                or value.shape!=(batch,p.kv_heads,p.tokens,p.dimension) or scale!=self.contract.score_scale
                or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('interleaved eager bridge inputs differ from actual BF16 projection geometry')
        q=self.position.forward(query.transpose(1,2),name='query')
        k=self.position.forward(key.transpose(1,2),name='key')
        if self.device.type=='xla':
            q,k,value=self.owner._retire(q,k,value)
        return self.owner.forward(context,q,k,value,training=getattr(context,'training',True))

    @torch.no_grad()
    def backward(self,context,gradient):
        if self.device.type=='xla':
            gradient,=self.owner._retire(gradient)
        dq,dk,dv=self.owner.backward(context,gradient)
        # Unlike the unrotated BF16 projection bridge, preserve FP32 dQ/dK
        # through BOTH table products before their individual BF16 casts.
        return (self.position.backward(dq,name='query').transpose(1,2),
            self.position.backward(dk,name='key').transpose(1,2),dv)
