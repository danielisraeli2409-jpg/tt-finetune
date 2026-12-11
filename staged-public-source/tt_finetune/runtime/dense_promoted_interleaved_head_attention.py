"""New interleaved/actual-NoPE boundary, same raw-row streamed SDPA math."""
import torch

from .dense_head_geometry import DenseHeadGeometry
from .dense_promoted_head_attention import DensePromotedHeadAttention
from .dense_promoted_interleaved_position import DensePromotedInterleavedRowPosition
from .dense_row_head_position import DenseRowHeadPosition
from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan


class _UnrotatedRows(DenseRowHeadPosition):
    @torch.no_grad()
    def forward(self, projection, *, name):
        return self.pack(projection, name=name)

    @torch.no_grad()
    def backward(self, gradient, *, name):
        return self.unpack(gradient, name=name)


class DensePromotedInterleavedHeadAttention(DensePromotedHeadAttention):
    """Inherit ONLY already-owned raw-row SDPA forward/backward handoff."""
    def __init__(self, *, query_heads, kv_heads, dimension, tokens, device, destinations,
                 cosine, sine, bucket_contract, execution_contract,centered_position_factory=None,
                 canonical=None,layer_index=None,batch_size=1):
        from .dense_centered_parallel_layer import DenseCausalBucketContract
        if (not isinstance(bucket_contract, DenseCausalBucketContract) or bucket_contract.tokens != tokens
                or bucket_contract.batch_size!=batch_size or dimension % 32 or execution_contract.query_scale_operations
                or execution_contract.score_scale != dimension ** -.5):
            raise ValueError('interleaved head owner needs actual full causal bucket and unchanged SDPA phases')
        execution_contract.requires_streamed_sdpa()
        position = bucket_contract.position
        expected = (dict(contract='actually_absent_position_v1', consumer_sha256=bucket_contract.consumer_sha256)
            if position is None else position.provenance())
        if dict(execution_contract.position_provenance) != expected:
            raise ValueError('interleaved/NoPE handoff lacks its actual consumer identity')
        self.bucket_contract = bucket_contract
        self.device, self.destinations = torch.device(device), destinations
        self.batch_size,self.sequence_length=batch_size,tokens
        self.tokens, self.scale = batch_size*tokens, execution_contract.score_scale
        self.statistics_precision = 'fp32-scratch-adjoint-v2' if self.device.type == 'xla' else 'sdk'
        self.query_geometry = DenseHeadGeometry.tiled(heads=query_heads, logical_dimension=dimension)
        self.kv_geometry = DenseHeadGeometry.tiled(heads=kv_heads, logical_dimension=dimension)
        self.plan = ExplicitScaleSDPAPlan(batch_size, query_heads, kv_heads, tokens, dimension, self.scale)
        common = dict(tokens=tokens, dimension=dimension, device=device, destinations=destinations)
        if batch_size!=1:common['batch_size']=batch_size
        if position is None:
            if cosine is not None or sine is not None:
                raise ValueError('actual NoPE owner must not manufacture or consume identity position tables')
            self.query_position = _UnrotatedRows(heads=query_heads, prefix='promoted.head.q', **common)
            self.key_position = _UnrotatedRows(heads=kv_heads, prefix='promoted.head.k', **common)
        else:
            factory=(DensePromotedInterleavedRowPosition if centered_position_factory is None else
                lambda **kwargs:centered_position_factory.build(canonical=canonical,index=layer_index,
                    bucket=bucket_contract,role='q' if kwargs['prefix']=='promoted.head.q' else 'k',**kwargs))
            self.query_position = factory(heads=query_heads, cosine=cosine, sine=sine,
                contract=position, prefix='promoted.head.q', **common)
            self.key_position = factory(heads=kv_heads, cosine=cosine, sine=sine,
                contract=position, prefix='promoted.head.k', **common)
        self.value_transport = DenseRowHeadPosition(heads=kv_heads, prefix='promoted.head.v', **common)
