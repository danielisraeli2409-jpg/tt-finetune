"""Actual BF16 shared split-half helper/adjoint, not a new RoPE algorithm.

This typed observer is additive for eager score consumers whose Q/K lineage
crosses the helper. Existing SDPA/FP32/cached/interleaved discovery is untouched.
Tiny random CPU word checks do not qualify the native position owner/model.
"""
from dataclasses import dataclass, replace
import hashlib
import inspect
import sys

import torch
import torch.nn.functional as F

from .dense_attention_semantics import _ExecutionObservation, observe_attention_execution_contract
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


class BF16SplitExecutionObservation(_ExecutionObservation):
    """Tag the pre-existing exact split-half position helper at its actual call."""

    def __init__(self, helper, position, *, batch=1):
        super().__init__()
        self.helper,self.position,self.batch=helper,position,batch
        self.position_frame,self.position_calls=None,0

    def profile(self,frame,event,result):
        if self.helper is None or frame.f_code is not self.helper.__code__:
            return
        if event=='call':
            values=tuple(frame.f_locals.get(name) for name in frame.f_code.co_varnames[:4])
            if (self.position_frame is not None or len(values)!=4 or not all(isinstance(v,torch.Tensor) for v in values)
                    or self.tags.get(id(values[0]))!='q' or self.tags.get(id(values[1]))!='k'
                    or values[0].ndim!=4 or values[1].ndim!=4
                    or values[0].shape[0]!=self.batch or values[1].shape[0]!=self.batch
                    or any(value.dtype!=torch.bfloat16 for value in values)
                    or values[2].shape!=values[3].shape or tuple(values[2].shape)!=(self.batch,2,self.position.head_dimension)):
                raise ValueError('split-half position must consume actual direct Q/K and the observed shared BF16 tables')
            self.position_frame=(frame,values)
        elif event=='return':
            if self.position_frame is None or self.position_frame[0] is not frame:
                raise ValueError('split-half position helper call/return lineage is not represented')
            _,(q,k,cosine,sine)=self.position_frame
            if (not isinstance(result,tuple) or len(result)!=2 or not all(_words(value,
                    source*cosine.unsqueeze(1)+rotate_half(source)*sine.unsqueeze(1))
                    for source,value in zip((q,k),result,strict=True))):
                raise ValueError('actual position return differs from its observed BF16 helper contract')
            self.tag(result[0],'q')
            self.tag(result[1],'k')
            self.position_calls+=1
            self.position_frame=None


def observe_bf16_split_functional_attention(attention, *, batch_size, **geometry):
    """Observe the native candidate's explicit rank-four functional probability site."""
    position=observe_bf16_split_position(attention,head_dimension=geometry['head_dimension'],
        rotary_dimension=geometry['rotary_dimension'])
    observer=BF16SplitExecutionObservation(actual_split_helper(attention),position,batch=batch_size)
    if sys.getprofile() is not None:
        raise ValueError('split-half observation needs an unoccupied Python profiler')
    try:
        sys.setprofile(observer.profile)
        contract=observe_attention_execution_contract(attention,_execution_observer=observer,
            _split_functional_dropout_batch=batch_size,**geometry)
    finally:
        sys.setprofile(None)
    if (observer.position_calls!=1 or contract.algorithm!='eager' or contract.probability_dropout is None
            or contract.softmax_input_dtype!=torch.float32 or contract.softmax_output_dtype!=torch.float32
            or contract.score_operand_dtype!=torch.bfloat16):
        raise ValueError('split-half functional probability consumer changed its actual arithmetic')
    return replace(contract,position_provenance=tuple(position.provenance().items()))


def functional_bf16_score_operations(contract):
    """Bind the observed original wrapped rank-zero BF16 multiply."""
    phases=contract.score_scale_operations
    if (dict(contract.position_provenance).get('contract')
            != 'actual_shared_full_split_half_bf16_helper_and_slice_adjoint_v2'
            or len(phases)!=1 or phases[0]!=('mul',contract.score_scale,torch.bfloat16)
            or contract.score_operand_dtype!=torch.bfloat16
            or contract.probability_dropout is None or contract.probability_dtype!=torch.bfloat16):
        raise ValueError('functional split-half score needs its original wrapped BF16 scalar multiply')
    # The original XLA graph binds the Python scalar as a BF16 rank-zero
    # input before broadcasting it over the score. Preserve that operand word
    # while the layer ABI and observation retain the raw caller scalar.
    realized=float(torch.tensor(contract.score_scale,dtype=torch.bfloat16))
    if not 0.0<realized<float('inf'):
        raise ValueError('original BF16 score multiply scalar is non-finite or underflows')
    return (('mul',realized,torch.bfloat16),)
