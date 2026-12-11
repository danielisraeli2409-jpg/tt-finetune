"""Distinct raw norm contract when frozen prefixes execute on the device.

With CPU constant evaluation disabled, the actual original compiled adjoint
widens the already rounded BF16 affine prefix. This is NOT the historical
CPU-folded widen(raw_weight)+1 contract. Keep both explicit; reuse the exact
same FP32 variance/mean adjoint formula and saved-state/boundary ownership.
"""
import torch

from .dense_raw_compiled_affine_norm import DenseRawCompiledAffineNorm
from .dense_raw_promoted_affine_norm import DenseRawPromotedAffineNorm, unit_offset_affine_caller
from .dense_raw_frozen_affine import PreparedFrozenAffine

CONTRACT = 'explicit_raw_TT_BF16_prefix_then_FP32_affine_adjoint_v3'


class DenseRawDeviceAffineNorm(DenseRawPromotedAffineNorm):
    def __init__(self, caller, weight, bias, *, prepared_frozen_affine, **kwargs):
        if not isinstance(prepared_frozen_affine, PreparedFrozenAffine) or not unit_offset_affine_caller(caller):
            raise ValueError('device affine adjoint needs typed actual frozen TT unit-offset prefix words')
        prepared_frozen_affine.validate(caller, weight, bias)
        # Do not instantiate/retain the other contract's FP32 raw+1 tensor.
        # Forward, statistics and scalar backward formula remain inherited.
        DenseRawCompiledAffineNorm.__init__(self, caller, weight, bias,
            prepared_frozen_affine=prepared_frozen_affine, **kwargs)
        self.adjoint_weight_fp32, = self._boundary((self.effective_weight.float(),))

    def provenance(self):
        result = super().provenance()
        result.update(contract=CONTRACT,
            adjoint_affine_prefix='widen_actual_TT_BF16_forward_prefix_after_device_rounding',
            FP32_adjoint_prefix_UNCHANGED=False,
            actual_CPU_constant_evaluation=False,
            historical_CPU_folded_FP32_unit_offset_owner_PRESERVED=True,
            variance_mean_adjoint_scalar_formula_UNCHANGED=True)
        return result
