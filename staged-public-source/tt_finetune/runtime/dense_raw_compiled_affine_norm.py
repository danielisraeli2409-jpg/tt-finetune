"""Explicit raw compiled-TT affine contract, not automatic numerical admission.

The actual unmodified raw module emits fused BF16 LayerNorm in forward but
recomputes FP32 variance/mean statistics for autograd. Its backward is the
variance/mean decomposition, not the BF16-stat native-layer-norm adjoint.
Keep this distinct from all accepted stable/analytic normalization owners.
"""
from dataclasses import dataclass,replace
import torch
from tt_finetune.runtime.dense_native_affine_layer_norm import DenseNativeAffineLayerNorm


@dataclass(frozen=True)
class DenseRawCompiledAffineCheckpoint:
    source_fp32: torch.Tensor
    centered_fp32: torch.Tensor
    rstd_fp32: torch.Tensor
    owner: object

    @property
    def tensors(self):
        return self.source_fp32,self.centered_fp32,self.rstd_fp32

    def rebind(self,boundary):
        values=tuple(boundary(self.tensors))
        if len(values)!=3 or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip(self.tensors,values,strict=True)):
            raise ValueError('raw compiled affine checkpoint changed shape/dtype/device')
        return replace(self,source_fp32=values[0],centered_fp32=values[1],rstd_fp32=values[2])


class DenseRawCompiledAffineNorm(DenseNativeAffineLayerNorm):
    # Checkpoints are explicit same-owner values, not an internal mutable
    # generation. Rematerializing forward does not consume/rewrite another norm.
    checkpoint_replay_stateless = True

    @torch.no_grad()
    def forward(self,source):
        self._check(source)
        fp32=self._widen(source,'source_fp32').reshape(1,self.rows,self.width)
        centered=fp32-fp32.mean(-1,keepdim=True)
        rstd=((centered*centered).mean(-1,keepdim=True)+self.caller.epsilon).rsqrt()
        if self.device.type=='xla':
            from tt_torch.composite_ops import composite_layer_norm
            output=composite_layer_norm(source.reshape(1,self.rows,self.width),[self.width],
                self.effective_weight,self.effective_bias,self.caller.epsilon)
        else:
            output=torch.nn.functional.layer_norm(source.reshape(1,self.rows,self.width),[self.width],
                self.effective_weight,self.effective_bias,self.caller.epsilon)
        return output.reshape(self.rows,self.width),DenseRawCompiledAffineCheckpoint(fp32,centered,rstd,self)

    @torch.no_grad()
    def backward(self,saved,gradient):
        self._check(gradient)
        if (not isinstance(saved,DenseRawCompiledAffineCheckpoint) or saved.owner is not self
                or saved.source_fp32.shape!=(1,self.rows,self.width)
                or saved.centered_fp32.shape!=saved.source_fp32.shape
                or saved.rstd_fp32.shape!=(1,self.rows,1)
                or any(v.dtype!=torch.float32 or v.device!=self.device for v in saved.tensors)):
            raise ValueError('raw compiled affine adjoint requires unchanged same-owner FP32 statistics')
        weighted=self._widen(gradient,'gradient_fp32').reshape(1,self.rows,self.width)*self.effective_weight.float()
        direct=weighted*saved.rstd_fp32
        variance_gradient=(weighted*saved.centered_fp32).sum(-1,keepdim=True)*-.5
        variance_gradient=variance_gradient*torch.pow(saved.rstd_fp32,3.)
        variance_gradient=variance_gradient*(2./self.width)
        centered_again=saved.source_fp32-saved.source_fp32.mean(-1,keepdim=True)
        variance_correction=variance_gradient*centered_again
        mean_correction=(-direct).sum(-1,keepdim=True)/self.width
        result=direct+(variance_correction+mean_correction.repeat(1,1,self.width))
        return result.reshape(self.rows,self.width).bfloat16()

    def provenance(self):
        return dict(contract='explicit_raw_compiled_BF16_affine_FP32_var_mean_adjoint_v1',
            physical_shape=[self.rows,self.width],caller=self.caller.provenance(),caller_sha256=self.caller.sha256,
            raw_model_affine_retained=True,native_owner_implemented=True,
            forward_owner='actual fused BF16 layer_norm with effective observed affine',
            statistics='recomputed FP32 B1/T/H source, centered, rstd',
            backward_owner='direct+(variance_correction+mean_correction), literal recorded variance/mean adjoint',
            numerical_accepted=False,lifecycle_accepted=False,public_numerical_family_NOT_automatically_selected=True)
