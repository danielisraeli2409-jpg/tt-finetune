"""Logical projection -> physical head/RoPE boundary, and its inverse.

All live XLA transport is native word gather, and rotary arithmetic stays on
device. This component does not widen public admission or silently route padded
heads to the implicit-physical-scale attention backward.
"""
import torch

from .dense_head_geometry import DenseHeadTransport
from .dense_position import FullWidthPartialRope


class DenseHeadPosition:
    def __init__(self,geometry,*,tokens,cosine,sine,device,destinations,fp32_split_contract=None,
                 aligned_partial_split_contract=None,bf16_split_contract=None,prefix='head_position'):
        self.transport = DenseHeadTransport(geometry,tokens=tokens,device=device,destinations=destinations)
        self.geometry,self.tokens,self.device = geometry,tokens,self.transport.device
        if sum(contract is not None for contract in (
                fp32_split_contract, aligned_partial_split_contract, bf16_split_contract)) > 1:
            raise ValueError('distinct position contracts cannot be combined')
        self.row_position = None
        if bf16_split_contract is not None:
            from .dense_row_head_position import DenseRowHeadPosition

            if geometry.physical_dimension != geometry.logical_dimension:
                raise ValueError('observed shared BF16 helper requires its unpadded logical head width')
            self.row_position = DenseRowHeadPosition(heads=geometry.heads, tokens=tokens,
                dimension=geometry.logical_dimension, device=device, destinations=destinations,
                cosine=cosine, sine=sine, position_contract=bf16_split_contract, prefix=prefix)
            self.rope = self.row_position
        elif aligned_partial_split_contract is not None:
            from .dense_aligned_partial_position import DenseAlignedPartialSplitRope
            self.rope = DenseAlignedPartialSplitRope(cosine, sine, contract=aligned_partial_split_contract,
                head_dimension=geometry.physical_dimension, logical_head_dimension=geometry.logical_dimension,
                device=device, destinations=destinations)
        elif fp32_split_contract is not None:
            from .dense_fp32_split_position import DenseFP32SplitRope
            if geometry.physical_dimension!=geometry.logical_dimension:
                raise NotImplementedError('FP32 split position does not own padded/partial head semantics')
            self.rope=DenseFP32SplitRope(cosine,sine,contract=fp32_split_contract,
                device=device,destinations=destinations)
        else:
            self.rope = FullWidthPartialRope(cosine,sine,head_dimension=geometry.physical_dimension,
                logical_head_dimension=geometry.logical_dimension,device=device,destinations=destinations)
        if self.row_position is None and self.rope.sequence != tokens:
            raise ValueError('dense head position tables must match the physical sequence bucket')

    def bind_dynamic_tables(self,cosine,sine):
        self.rope.bind_dynamic_tables(cosine,sine)

    @property
    def tensors(self):
        return self.rope.tensors

    def rebind(self,mapping):
        self.rope.rebind(mapping)

    @torch.no_grad()
    def forward(self,projection,*,name):
        if self.row_position is not None:
            rows = self.row_position.forward(projection, name=name)
            return rows.reshape(1, self.geometry.heads, self.tokens, self.geometry.logical_dimension)
        padded = self.transport.pad(projection,name=name)
        heads = padded.reshape(1,self.tokens,self.geometry.heads,self.geometry.physical_dimension).transpose(1,2)
        return self.rope.forward(heads,name='head_position.'+name)

    @torch.no_grad()
    def backward(self,gradient,*,name):
        expected = (1,self.geometry.heads,self.tokens,self.geometry.physical_dimension)
        if (gradient.shape != expected or gradient.device != self.device or gradient.dtype != torch.bfloat16):
            raise ValueError('dense head position gradient differs from physical attention geometry')
        if self.row_position is not None:
            rows = gradient.reshape(self.row_position.forward_plan.head_shape)
            return self.row_position.backward(rows, name=name)
        gradient = self.rope.backward(gradient,name='head_position.'+name)
        projection = gradient.transpose(1,2).reshape(self.tokens,self.geometry.physical_columns)
        return self.transport.unpad(projection,name=name)
