"""Unrounded affine caller / shared BF16 biased linear / BF16 result.

The caller is elected from the actual compiled grammar, never a model name or
sequence threshold. Reuse the accepted affine statistics/adjoint and TTNN linear
epilogue. Only one generation may own the compact checkpoint; no FP32 head copy.
"""
import torch

from .dense_compiled_affine_caller import DenseCompiledAffineCallerNorm
from ..kernels.tt_lang_fp32_caller_frozen_linear import build_fp32_caller_frozen_linear

CONTRACT='compiler_elected_FP32_affine_shared_BF16_biased_head_v1'


class DenseCompiledBiasedHead:
    def __init__(self,normalizer,weight,bias,*,batch_size,records):
        if (not isinstance(normalizer,DenseCompiledAffineCallerNorm)
                or type(batch_size) is not int or batch_size<=0
                or normalizer.rows%batch_size or normalizer.rows//batch_size%32
                or not isinstance(weight,torch.Tensor) or not isinstance(bias,torch.Tensor)
                or weight.ndim!=2 or bias.shape!=(weight.shape[0],) or weight.shape[1]!=normalizer.width
                or weight.dtype!=torch.bfloat16 or bias.dtype!=torch.bfloat16
                or weight.requires_grad or bias.requires_grad
                or weight.device!=normalizer.device or bias.device!=weight.device
                or not isinstance(records,list)):
            raise ValueError('unrounded biased head requires its actual same-owner frozen affine geometry')
        self.normalizer,self.weight,self.bias=normalizer,weight,bias
        self.batch_size,self.sequence=batch_size,normalizer.rows//batch_size
        self.pending=None;self.failed=False;self.generation=0
        self.record=dict(contract=CONTRACT,physical_batch_size=batch_size,physical_sequence=self.sequence,
            physical_rows=normalizer.rows,hidden_width=normalizer.width,vocabulary=weight.shape[0],
            caller_dtype='torch.float32',frozen_dtype='torch.bfloat16',result_dtype='torch.bfloat16',
            frozen_weight_shared=True,frozen_bias_shared=True,FP32_frozen_weight_duplicate_bytes=0,
            forward_completed=0,backward_completed=0,forward_only_completed=0,pending=False,
            logits_destination='active_invocation_only_not_retained_across_buckets',
            numerical_or_lifecycle_accepted=False,physical_peak='UNKNOWN')
        records.append(self.record)

    def validate_idle(self):
        if self.failed or self.pending is not None or self.normalizer._linear_caller is not None:
            raise RuntimeError('unrounded biased head requires healthy idle same-generation ownership')

    def project(self,hidden,*,save_backward=True):
        self.validate_idle()
        if (type(save_backward) is not bool
                or hidden.shape!=(self.batch_size,self.sequence,self.normalizer.width)
                or hidden.dtype!=torch.bfloat16 or hidden.device!=self.weight.device):
            raise ValueError('unrounded biased head changed its actual hidden geometry or checkpoint selection')
        if hidden.device.type!='xla':
            raise NotImplementedError('unrounded biased head has no CPU training fallback')
        needs_backward=save_backward and hidden.requires_grad and torch.is_grad_enabled()
        return _BiasedHeadFunction.apply(hidden,self,needs_backward)


class _BiasedHeadFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,hidden,owner,save_backward):
        norm=owner.normalizer;owner.generation+=1;ctx.owner,ctx.generation=owner,owner.generation
        try:
            caller,saved=norm.forward_for_linear(hidden.reshape(norm.rows,norm.width))
            rounded,raw=norm.consume_linear_caller(caller)
            leaves=norm._boundary((rounded,raw,*saved.tensors))
            owner.pending=saved.rebind(lambda values:leaves[2:])
            owner.record['pending']=True
            matrix,=norm._boundary((leaves[1].reshape(norm.rows,norm.width),))
            operation=build_fp32_caller_frozen_linear(lhs_shape=tuple(matrix.shape),rhs_shape=tuple(owner.weight.shape))
            output=torch.empty(operation.output_shape,dtype=torch.bfloat16,device=hidden.device)
            # The existing native bias_rank1 ABI transports [1,N], then uses
            # the actual rank1 TTNN linear epilogue before BF16 output rounding.
            result,=norm._boundary((operation(matrix,owner.weight,owner.bias.reshape(1,-1),output),))
            owner.record['forward_completed']+=1
            if not save_backward:
                owner.pending=None;owner.record['pending']=False;owner.record['forward_only_completed']+=1
            return result.reshape(owner.batch_size,owner.sequence,-1)
        except BaseException:
            owner.failed=True;raise

    @staticmethod
    def backward(ctx,gradient):
        owner,norm=ctx.owner,ctx.owner.normalizer
        if (owner.failed or owner.pending is None or owner.generation!=ctx.generation
                or gradient.shape!=(owner.batch_size,owner.sequence,owner.weight.shape[0])
                or gradient.dtype!=torch.bfloat16 or gradient.device!=owner.weight.device):
            raise RuntimeError('unrounded biased head lost its exact pending gradient generation')
        try:
            upstream=gradient.reshape(norm.rows,owner.weight.shape[0])@owner.weight
            upstream,=norm._boundary((upstream,))
            result=norm.backward(owner.pending,upstream);owner.pending=None
            owner.record['pending']=False;owner.record['backward_completed']+=1
            return result.reshape(owner.batch_size,owner.sequence,norm.width),None,None
        except BaseException:
            owner.failed=True;raise
