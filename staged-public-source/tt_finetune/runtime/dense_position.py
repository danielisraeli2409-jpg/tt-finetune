"""Partial split-half RoPE component; leaves unrotated channels bit-identical.

This adds a new explicit semantic boundary without changing the qualified
full-head streamed attention owner. Full-width lowering is connected in the
experimental ordinary engine; model-level native qualification is pending.
Interleaved rotary pairings are a different contract and are not inferred.
"""
from dataclasses import dataclass
import inspect

import torch

from tt_finetune.kernels.full_attention_exact_math import rotate_half, inverse_rope_gradient_exact


def observes_split_half_pairing(attention, *, rotary_dimension):
    """Probe the actual attention helper, not its model/type/checkpoint name.

    Only the conventional callable exposing (q,k,cos,sin) is represented.
    Missing/custom interfaces remain UNKNOWN and cannot widen admission.
    Deterministic channel tags do not consume the training RNG.
    """
    method = getattr(attention,"forward",None)
    function = getattr(method,"__func__",method)
    # Transformers decorates forwards (e.g. keyword deprecation); the wrapper
    # globals belong to the decorator, not to the observed attention helper.
    if callable(function):
        function = inspect.unwrap(function)
    helper = getattr(function,"__globals__",{}).get("apply_rotary_pos_emb")
    if not callable(helper) or rotary_dimension <= 0 or rotary_dimension % 2:
        return False
    tag = torch.arange(1,rotary_dimension+1,dtype=torch.float32).reshape(1,1,1,-1)
    cosine = torch.zeros(1,1,rotary_dimension,dtype=torch.float32)
    sine = torch.ones_like(cosine)
    try:
        query,key = helper(tag,tag.clone(),cosine,sine)
    except (TypeError,ValueError,RuntimeError,AttributeError):
        return False
    expected = rotate_half(tag)
    return (query.shape == expected.shape and key.shape == expected.shape
            and torch.equal(query,expected) and torch.equal(key,expected))


@dataclass(frozen=True)
class PartialRopeCheckpoint:
    cosine: torch.Tensor
    sine: torch.Tensor
    rotary_dimension: int
    input_shape: tuple[int, ...]


@torch.no_grad()
def partial_rope_forward(heads_major, cosine, sine):
    if heads_major.ndim != 4 or cosine.ndim != 3 or sine.shape != cosine.shape:
        raise ValueError('Partial RoPE requires [B,H,S,D] and [B,S,rotary_D] tables')
    rotary = cosine.shape[-1]
    if (rotary <= 0 or rotary % 2 or rotary > heads_major.shape[-1]
            or cosine.shape[0] not in (1, heads_major.shape[0])
            or cosine.shape[-2] != heads_major.shape[-2]):
        raise ValueError('Partial RoPE tables do not match the logical rotary geometry')
    if (cosine.device != heads_major.device or sine.device != heads_major.device
            or cosine.dtype != heads_major.dtype or sine.dtype != heads_major.dtype):
        raise ValueError('Partial RoPE operands must have the same dtype and device')
    leading = heads_major[..., :rotary]
    rotated = leading * cosine.unsqueeze(1) + rotate_half(leading) * sine.unsqueeze(1)
    result = torch.cat((rotated, heads_major[..., rotary:]), dim=-1)
    return result, PartialRopeCheckpoint(cosine, sine, rotary, tuple(heads_major.shape))


@torch.no_grad()
def partial_rope_backward(checkpoint, output_gradient):
    if (tuple(output_gradient.shape) != checkpoint.input_shape
            or output_gradient.device != checkpoint.cosine.device
            or output_gradient.dtype != checkpoint.cosine.dtype):
        raise ValueError('Partial RoPE gradient does not match the saved contract')
    leading = inverse_rope_gradient_exact(output_gradient[..., :checkpoint.rotary_dimension],
                                        checkpoint.cosine.unsqueeze(1), checkpoint.sine.unsqueeze(1))
    result = torch.cat((leading, output_gradient[..., checkpoint.rotary_dimension:]), dim=-1)
    if checkpoint.rotary_dimension < output_gradient.shape[-1]:
        # HF's two disjoint SliceBackward paths are zero-expanded and added
        # back into the original head. That final addition is observable for
        # negative zero. Do not replace it with a bit-preserving tail copy in
        # backward merely because the mathematical derivative is identity.
        result = result + torch.zeros_like(result)
    return result


class FullWidthPartialRope:
    """Experimental native bit-transport boundary, without subtile concat.

    Tables are expanded once on the HOST before upload. Every evolving Q/K
    value and derivative stays on its original device. The unrotated forward
    tail is selected bitwise, not computed as x*1 + x*0 (signed zero matters).
    """
    def __init__(self,cosine,sine,*,head_dimension,device,destinations,logical_head_dimension=None):
        from tt_finetune.kernels.tt_lang_dense_column_permutation import partial_rotary_channel_order
        from .segmented_resident_engine import stream_initialized_input
        if (cosine.device.type != 'cpu' or sine.device != cosine.device
                or cosine.ndim != 3 or sine.shape != cosine.shape or cosine.shape[0] != 1
                or cosine.dtype != torch.bfloat16 or sine.dtype != cosine.dtype):
            raise ValueError('partial rotary owner requires frozen CPU BF16 tables before upload')
        self.device,self.destinations = torch.device(device),destinations
        if self.device != destinations.device or self.device.type not in ('cpu','xla'):
            raise ValueError('partial rotary destinations must share the execution device')
        self.rotary_dimension,self.head_dimension = cosine.shape[-1],head_dimension
        self.logical_head_dimension = head_dimension if logical_head_dimension is None else logical_head_dimension
        if (type(self.logical_head_dimension) is not int
                or not self.rotary_dimension <= self.logical_head_dimension <= head_dimension):
            raise ValueError('partial rotary logical head dimension must contain its rotary prefix within physical width')
        self.sequence = cosine.shape[1]
        self.order = partial_rotary_channel_order(head_dimension,self.rotary_dimension)
        padding = head_dimension-self.rotary_dimension
        self.cosine = stream_initialized_input("dense.partial_rotary.cosine",
            torch.nn.functional.pad(cosine, (0, padding), value=1).unsqueeze(1), device)
        self.sine = stream_initialized_input("dense.partial_rotary.sine",
            torch.nn.functional.pad(sine, (0, padding), value=0).unsqueeze(1), device)
        sign = torch.ones(head_dimension,dtype=torch.bfloat16)
        sign[:self.rotary_dimension//2] = -1
        self.sign = stream_initialized_input("dense.partial_rotary.sign", sign.reshape(1, 1, 1, -1), device)
        mask = (torch.arange(head_dimension) < self.rotary_dimension).reshape(1, 1, 1, -1)
        self.mask = stream_initialized_input("dense.partial_rotary.mask", mask, device)

    def bind_dynamic_tables(self,cosine,sine):
        if (cosine.device!=self.device or sine.device!=self.device
                or cosine.dtype!=torch.bfloat16 or sine.dtype!=cosine.dtype
                or tuple(cosine.shape)!=(1,self.sequence,self.rotary_dimension)
                or sine.shape!=cosine.shape):
            raise ValueError('Dynamic partial position tables differ from actual B1/S/rotary precision')
        padding=self.head_dimension-self.rotary_dimension
        self.cosine=torch.nn.functional.pad(cosine,(0,padding),value=1).unsqueeze(1)
        self.sine=torch.nn.functional.pad(sine,(0,padding),value=0).unsqueeze(1)

    @property
    def tensors(self):
        return (self.cosine,self.sine,self.sign,self.mask)

    def rebind(self,mapping):
        self.cosine,self.sine,self.sign,self.mask = (mapping[id(v)] for v in self.tensors)

    def _permuted(self,value,name):
        if (value.ndim != 4 or value.shape[0] != 1 or value.shape[2:] != (self.sequence,self.head_dimension)
                or value.device != self.device or value.dtype != torch.bfloat16):
            raise ValueError('partial rotary value differs from the owned physical BF16 geometry')
        if self.device.type == 'cpu':
            return value[...,self.order]
        from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
        rows = value.shape[1]*self.sequence
        operation = build_tt_lang_dense_column_permutation(rows=rows,columns=self.head_dimension,order=self.order)
        matrix = value.reshape(rows,self.head_dimension)
        output = operation(matrix,self.destinations.buffer('partial_rope.'+name,matrix.shape))
        return output.reshape_as(value)

    @torch.no_grad()
    def forward(self,value,*,name):
        rotated = self._permuted(value,name)*self.sign
        prefix = value*self.cosine+rotated*self.sine
        return torch.where(self.mask,prefix,value)

    @torch.no_grad()
    def backward(self,gradient,*,name):
        sine_term = gradient*self.sine
        rotated_sine = self._permuted(sine_term,name)*self.sign
        prefix = gradient*self.cosine-rotated_sine
        result = torch.where(self.mask,prefix,gradient)
        # SliceBackward's final zero-expanded add depends on MODEL geometry,
        # not physical padding. Full logical rotary80 padded to96 is still a
        # full rotary consumer: adding zero would erase observable -0 words.
        return result+torch.zeros_like(result) if self.rotary_dimension < self.logical_head_dimension else result
