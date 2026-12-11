"""Actual unrounded affine consumer candidate; no default or model-name change."""
import torch
from tt_finetune.runtime.dense_compiled_affine_norm import DenseCompiledAffineNorm,DenseCompiledAffineCheckpoint

CONTRACT='explicit_original_TT_unrounded_FP32_adjacent_affine_consumer_v1'


class DenseCompiledUnroundedAffineNorm(DenseCompiledAffineNorm):
    @torch.no_grad()
    def forward(self,source):
        if (source.shape!=(self.rows,self.width) or source.dtype!=torch.float32 or source.device!=self.device):
            raise ValueError('adjacent norm needs its actual same-geometry FP32 producer, not BF16 widening')
        value=source.reshape(1,self.rows,self.width)
        centered=value-value.mean(-1,keepdim=True)
        rstd=((centered*centered).mean(-1,keepdim=True)+self.norm.epsilon).rsqrt()
        # The canonical full program has explicit FP32 variance/rsqrt/mul;
        # it does NOT use the BF16 centered RMS forward of an isolated norm.
        centered,rstd=self._boundary((centered,rstd))
        normalized,=self._boundary(((centered*rstd).reshape(self.rows,self.width),))
        weighted,=self._boundary((normalized*self.weight.float().reshape(1,self.width),))
        output=(weighted+self.bias.float().reshape(1,self.width)).bfloat16()
        return output,DenseCompiledAffineCheckpoint(centered,rstd,self)

    def provenance(self):
        result=super().provenance()
        result.update(contract=CONTRACT,forward_input='actual_unrounded_FP32_affine_producer',
            forward_owner='explicit_FP32_mean_centered_variance_rsqrt_flat_affine_then_BF16',
            no_BF16_centered_RMS_forward_substitution=True,native_accepted=False)
        return result
