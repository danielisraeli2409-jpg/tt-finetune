"""Actual BF16 shared split-half helper/adjoint, not a new RoPE algorithm.

This typed observer is additive for eager score consumers whose Q/K lineage
crosses the helper. Existing SDPA/FP32/cached/interleaved discovery is untouched.
Tiny random CPU word checks do not qualify the native position owner/model.
"""
from dataclasses import dataclass
import hashlib
import inspect

import torch
import torch.nn.functional as F

from .dense_fp32_split_position import _PositionOps, _words
from tt_finetune.kernels.full_attention_exact_math import rotate_half


def bf16_split_helper_adjoint(gradient, cosine, sine):
    """Actual SliceBackward additions BEFORE the direct multiplication edge.

    This is a distinct observed helper contract, not a replacement of the
    historically qualified inverse_rope_gradient_exact schedule. Even full
    heads have two zero-expanded slice adjoints inside rotate_half itself.
    """
    half = gradient.shape[-1] // 2
    sine_term = gradient * sine
    rotated = F.pad(sine_term[..., half:], (0, half)) + F.pad(-sine_term[..., :half], (half, 0))
    direct = gradient * cosine
    return direct + rotated


@dataclass(frozen=True)
class BF16SplitPositionObservation:
    head_dimension: int
    helper_sha256: str
    operators: tuple

    def provenance(self):
        return dict(contract='actual_shared_full_split_half_bf16_helper_and_slice_adjoint_v2',
            head_dimension=self.head_dimension, helper_sha256=self.helper_sha256,
            operators=self.operators, table_dtype='torch.bfloat16', output_dtype='torch.bfloat16',
            derivative='BF16_products_then_rotated_zero_expanded_slice_add_then_direct_add',
            cpu_actual_helper_adjoint_checked=True, native_numerical_accepted=False)


def actual_split_helper(attention):
    function=inspect.unwrap(getattr(attention.forward,'__func__',attention.forward))
    helper=getattr(function,'__globals__',{}).get('apply_rotary_pos_emb')
    if not callable(helper) or not hasattr(helper,'__code__'):
        raise ValueError('actual shared split-half position helper is not observable')
    return helper


def observe_bf16_split_position(attention, *, head_dimension, rotary_dimension):
    if (type(head_dimension) is not int or head_dimension <= 0 or head_dimension % 32
            or rotary_dimension != head_dimension):
        raise NotImplementedError('BF16 split helper observation requires full tiled logical heads')
    helper=actual_split_helper(attention)
    records=[]
    with torch.random.fork_rng(devices=[]):
        for sequence in (2,3):
            generator=torch.Generator().manual_seed(977+sequence)
            q=torch.randn(1,2,sequence,head_dimension,dtype=torch.bfloat16,generator=generator).requires_grad_()
            k=torch.randn(1,1,sequence,head_dimension,dtype=torch.bfloat16,generator=generator).requires_grad_()
            q.data[...,0]=-0.
            cosine=torch.randn(1,sequence,head_dimension,dtype=torch.bfloat16,generator=generator)
            sine=torch.randn(cosine.shape,dtype=torch.bfloat16,generator=generator)
            # Force the formerly under-sampled signed-zero slice boundary.
            cosine[:,0] = 1.
            sine[:,0] = 0.
            originals=[value.detach().clone() for value in (q,k,cosine,sine)]
            trace=_PositionOps()
            with torch.enable_grad(),trace:
                actual=helper(q,k,cosine,sine)
            if not isinstance(actual,tuple) or len(actual)!=2:
                raise ValueError('actual BF16 split helper must return a Q/K pair')
            for source,output in zip((q,k),actual,strict=True):
                expected=source*cosine.unsqueeze(1)+rotate_half(source)*sine.unsqueeze(1)
                if not _words(output,expected):
                    raise ValueError('actual helper differs from BF16 split forward boundaries')
                gradient=torch.randn(source.shape,dtype=source.dtype,generator=generator)
                gradient[...,1]=-0.
                gradient[:,:,0] = -0.
                derivative,=torch.autograd.grad(output,source,gradient)
                if not _words(derivative,bf16_split_helper_adjoint(gradient,cosine.unsqueeze(1),sine.unsqueeze(1))):
                    raise ValueError('actual helper differs from the owned BF16 split input adjoint')
            if (not all(_words(value,original) for value,original in zip((q,k,cosine,sine),originals,strict=True))
                    or any(dtype!='torch.bfloat16' for _,dtype in trace.ops)):
                raise ValueError('actual BF16 position helper mutates input or introduces an unowned dtype')
            records.append(tuple(trace.ops))
    if records[0]!=records[1]:
        raise ValueError('actual BF16 split helper changes its operation graph across probes')
    return BF16SplitPositionObservation(head_dimension,
        hashlib.sha256(inspect.getsource(helper).encode()).hexdigest(),records[0])
