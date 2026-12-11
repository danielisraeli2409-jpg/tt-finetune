"""Explicit logical/physical transport around observed interleaved eager math.

Separate experimental component, NOT public admission. Frozen tables and the
score divisor describe the logical model head. Per-head physical zeros are
word transport only; they never become model channels or a physical-D scale.
The bundled interleaved matmul selector uses padded shapes for K grouping.
The existing aligned interleaved owner is deliberately unchanged.
"""
import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_eager_layer_attention import DenseEagerLayerAttention
from .dense_head_geometry import DenseHeadGeometry,DenseHeadTransport
from .dense_interleaved_position_observation import InterleavedPositionObservation
from .dense_interleaved_rope import DenseInterleavedMixedRope


def _pad_matrix(owner,value,transport,name):
    g,p=transport.geometry,owner.plan
    batch=getattr(owner,'batch_size',1)
    if (value.shape!=(batch,p.tokens,g.heads,g.logical_dimension)
            or value.dtype!=torch.bfloat16 or value.device!=owner.device):
        raise ValueError('padded eager source differs from its logical BF16 head geometry')
    return transport.pad(value.reshape(batch*p.tokens,g.logical_columns),name=name)


def _physical_heads(owner,matrix,transport):
    g,p=transport.geometry,owner.plan
    batch=getattr(owner,'batch_size',1)
    return matrix.reshape(batch,p.tokens,g.heads,g.physical_dimension).transpose(1,2)


def _unpad_matrix(owner,value,transport,name):
    g,p=transport.geometry,owner.plan
    batch=getattr(owner,'batch_size',1)
    if (value.shape!=(batch,g.heads,p.tokens,g.physical_dimension)
            or value.dtype!=torch.bfloat16 or value.device!=owner.device):
        raise ValueError('padded eager result differs from its physical BF16 head geometry')
    return transport.unpad(value.transpose(1,2).reshape(batch*p.tokens,g.physical_columns),name=name)


def _logical_heads(owner,matrix,transport,*,token_major):
    g,p=transport.geometry,owner.plan
    batch=getattr(owner,'batch_size',1)
    logical=matrix.reshape(batch,p.tokens,g.heads,g.logical_dimension)
    return logical if token_major else logical.transpose(1,2)


def _complete_flat(owner,values):
    # Keep every original flat DPS root live until its synchronous completion.
    # Reshaping/transposing a root first changes its compiler/ownership seam.
    if owner.device.type=='xla':
        return owner.owner._retire(*values)
    return tuple(values)


class DensePaddedInterleavedEagerAttention(DenseEagerLayerAttention):
    def __init__(self,*,position,contract,mask_contract,tokens,device,destinations,
                 dropout_controller=None,batch_size=1):
        if (not isinstance(position,InterleavedPositionObservation) or position.observed_tokens!=tokens
                or not isinstance(contract,DenseAttentionExecutionContract)
                or contract.algorithm!='eager' or contract.query_scale_operations or contract.query_scale_phases
                or any(dtype!=torch.float32 for dtype in (contract.score_operand_dtype,
                    contract.score_output_dtype,contract.softmax_input_dtype,contract.softmax_output_dtype))
                or contract.probability_dtype!=torch.bfloat16 or position.head_dimension%32==0
                or not position.split_prefix_tail):
            # A logical unsplit full-width helper cannot borrow a physical
            # prefix/tail SliceBackward boundary just because padding exists.
            raise ValueError('padded interleaved eager needs an actual untiled per-bucket split/concat caller and FP32 score contract')
        self.query_geometry=DenseHeadGeometry.tiled(heads=position.query_heads,
            logical_dimension=position.head_dimension)
        self.kv_geometry=DenseHeadGeometry.tiled(heads=position.kv_heads,
            logical_dimension=position.head_dimension)
        super().__init__(query_heads=position.query_heads,kv_heads=position.kv_heads,
            dimension=self.query_geometry.physical_dimension,tokens=tokens,contract=contract,
            mask_contract=mask_contract,device=device,destinations=destinations,
            dropout_controller=dropout_controller,**(dict(batch_size=batch_size) if batch_size!=1 else {}))
        self.position_contract=position
        sine,cosine=position.tables(tokens)
        self.position=DenseInterleavedMixedRope(sine,cosine,
            head_dimension=self.plan.dimension,split_prefix_tail=position.split_prefix_tail,
            device=device,destinations=destinations,**(dict(batch_size=batch_size) if batch_size!=1 else {}))
        self.query_transport=DenseHeadTransport(self.query_geometry,tokens=batch_size*tokens,
            device=device,destinations=destinations)
        self.kv_transport=DenseHeadTransport(self.kv_geometry,tokens=batch_size*tokens,
            device=device,destinations=destinations)

    @property
    def tensors(self):
        return self.position.tensors

    def rebind(self,mapping):
        self.position.rebind(mapping)

    def _physical(self,value,transport,name):
        matrix=_pad_matrix(self,value,transport,name)
        if self.device.type=='xla':
            matrix,=self.owner._retire(matrix)
        return _physical_heads(self,matrix,transport)

    def _logical(self,value,transport,name,*,token_major):
        matrix=_unpad_matrix(self,value,transport,name)
        if self.device.type=='xla':
            matrix,=self.owner._retire(matrix)
        return _logical_heads(self,matrix,transport,token_major=token_major)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if scale!=self.contract.score_scale:
            raise ValueError('padded eager must retain its observed logical score scale')
        q,k,v=_complete_flat(self,(
            _pad_matrix(self,query,self.query_transport,'query'),
            _pad_matrix(self,key,self.kv_transport,'key'),
            _pad_matrix(self,value.transpose(1,2),self.kv_transport,'value')))
        q=self.position.forward(_physical_heads(self,q,self.query_transport),name='query')
        k=self.position.forward(_physical_heads(self,k,self.kv_transport),name='key')
        v=_physical_heads(self,v,self.kv_transport)
        if self.device.type=='xla':
            q,k,v=self.owner._retire(q,k,v)
        output=self.owner.forward(context,q,k,v,training=getattr(context,'training',True))
        return self._logical(output,self.query_transport,'output',token_major=False)

    @torch.no_grad()
    def backward(self,context,gradient):
        physical=self._physical(gradient.transpose(1,2),self.query_transport,'gradient')
        if self.device.type=='xla':
            physical,=self.owner._retire(physical)
        dq,dk,dv=self.owner.backward(context,physical)
        # Keep FP32 score derivatives through EACH product's BF16 crossing,
        # then remove physical channels with the existing exact word owner.
        dq=self.position.backward(dq,name='query')
        dk=self.position.backward(dk,name='key')
        dq,dk,dv=_complete_flat(self,(
            _unpad_matrix(self,dq,self.query_transport,'dq'),
            _unpad_matrix(self,dk,self.kv_transport,'dk'),
            _unpad_matrix(self,dv,self.kv_transport,'dv')))
        return (_logical_heads(self,dq,self.query_transport,token_major=True),
            _logical_heads(self,dk,self.kv_transport,token_major=True),
            _logical_heads(self,dv,self.kv_transport,token_major=False))

    def provenance(self):
        return dict(contract='observed_logical_interleaved_eager_with_physical_word_padding_v1',
            logical_head_dimension=self.query_geometry.logical_dimension,
            physical_head_dimension=self.query_geometry.physical_dimension,
            logical_score_scale=self.contract.score_scale,position=self.position_contract.provenance(),
            physical_padding='per_head_BF16_zero_word_transport',
            word_transport_completion_policy='independent_flat_pad_and_unpad_roots_v1',
            word_transport_completions_are_synchronous=self.device.type=='xla',native_model_accepted=False,
            native_numerical_accepted=False)
