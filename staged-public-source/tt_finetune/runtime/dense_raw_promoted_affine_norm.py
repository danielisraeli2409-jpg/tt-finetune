"""Distinct raw unit-offset norm: BF16 forward, FP32 frozen adjoint affine.

The qualified unfenced compiled-TT graph hoists widen(raw_weight)+1 in FP32
for backward. It does not reuse the BF16-rounded forward effective weight.
Only the observed unit-offset primitive is represented; no model-name dispatch.
Default/fenced raw-affine owners and the variance/mean scalar formula stay intact.
"""
import torch

from .dense_native_affine_layer_norm import require_bf16_affine_caller
from .dense_raw_compiled_affine_norm import DenseRawCompiledAffineNorm, DenseRawCompiledAffineCheckpoint


CONTRACT = 'explicit_raw_BF16_forward_FP32_unit_offset_adjoint_v2'


def unit_offset_affine_caller(caller):
    try:
        require_bf16_affine_caller(caller)
    except (ValueError, NotImplementedError):
        return False
    if caller.norm_node_index != 1:
        return False
    prefix, norm = caller.nodes
    return (prefix.operator == 'aten.add.Tensor' and not prefix.kwargs
            and len(prefix.args) == 2 and prefix.args[0] == ('tensor', 1)
            and prefix.args[1][0] == 'literal' and type(prefix.args[1][1]) in (int, float)
            and prefix.args[1][1] == 1 and len(prefix.outputs) == 1
            and norm.args[2] == ('tensor', prefix.outputs[0]))


class DenseRawPromotedAffineNorm(DenseRawCompiledAffineNorm):
    def __init__(self, caller, weight, bias, **kwargs):
        if not unit_offset_affine_caller(caller):
            raise NotImplementedError('promoted raw affine adjoint requires the actual frozen unit-offset caller')
        super().__init__(caller, weight, bias, **kwargs)
        # Immutable preprocessing only. No evolving operand/gradient or
        # optimizer state visits the host. Forward keeps its parent BF16 gamma.
        from .segmented_resident_engine import stream_initialized_input

        adjoint_weight = stream_initialized_input(
            'dense.native_affine.adjoint_weight_fp32', weight.float() + 1., self.device)
        self.adjoint_weight_fp32, = self._boundary((adjoint_weight,))

    @torch.no_grad()
    def backward(self, saved, gradient):
        self._check(gradient)
        if (not isinstance(saved,DenseRawCompiledAffineCheckpoint) or saved.owner is not self
                or saved.source_fp32.shape!=(1,self.rows,self.width)
                or saved.centered_fp32.shape!=saved.source_fp32.shape
                or saved.rstd_fp32.shape!=(1,self.rows,1)
                or any(v.dtype!=torch.float32 or v.device!=self.device for v in saved.tensors)):
            raise ValueError('raw compiled affine adjoint requires unchanged same-owner FP32 statistics')
        weighted=self._widen(gradient,'gradient_fp32').reshape(1,self.rows,self.width)*self.adjoint_weight_fp32
        direct=weighted*saved.rstd_fp32
        variance_gradient=(weighted*saved.centered_fp32).sum(-1,keepdim=True)*-.5
        variance_gradient=variance_gradient*torch.pow(saved.rstd_fp32,3.)
        variance_gradient=variance_gradient*(2./self.width)
        centered_again=saved.source_fp32-saved.source_fp32.mean(-1,keepdim=True)
        variance_correction=variance_gradient*centered_again
        mean_correction=(-direct).sum(-1,keepdim=True)/self.width
        result=direct+(variance_correction+mean_correction.repeat(1,1,self.width))
        return result.reshape(self.rows,self.width).bfloat16()

    def boundary_tensors(self):
        return (*super().boundary_tensors(), self.adjoint_weight_fp32)

    def rebind_leaves(self, mapping):
        replacement = mapping.get(id(self.adjoint_weight_fp32))
        if (not isinstance(replacement, torch.Tensor) or replacement.shape != self.adjoint_weight_fp32.shape
                or replacement.dtype != torch.float32 or replacement.device != self.device):
            raise ValueError('promoted affine frozen weight changed its FP32 shape/device boundary')
        super().rebind_leaves(mapping)
        self.adjoint_weight_fp32 = replacement

    def provenance(self):
        result = super().provenance()
        result.update(contract=CONTRACT, forward_affine_dtype='torch.bfloat16',
            adjoint_affine_dtype='torch.float32', adjoint_affine_prefix='widen_raw_BF16_weight_then_add_FP32_unit',
            frozen_prefix_prepared_once_on_host=True, no_evolving_host_arithmetic=True,
            default_fenced_raw_affine_owner_unchanged=True,
            scope='explicit unfenced original-TT raw affine contract; whole-training qualification separate')
        if self.prepared_frozen_affine is not None:
            result.update(frozen_prefix_prepared_once_on_host=False,
                frozen_forward_prefix_prepared_once_on_TT=True,
                frozen_forward_affine=self.prepared_frozen_affine.provenance(),
                FP32_adjoint_prefix_UNCHANGED=True)
        return result
