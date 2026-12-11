"""Explicit compiled-TT non-affine LayerNorm checkpoint/adjoint contract.

The established compiled graph recomputes centered FP32 statistics and uses
the variance/mean adjoint, including tensor-power and 3D output roots. It does
NOT use the algebraically equivalent normalized-input ATen adjoint. Preserve
the actual non-affine TTNN LayerNorm forward, not the legacy batch-normalization
substitute. This optional owner is not default
admission, a CPU-byte reference, or whole-model numerical acceptance.
"""
from dataclasses import dataclass, replace

import torch

from .dense_native_layer_norm import DenseNativeLayerNorm


@dataclass(frozen=True)
class DenseCompiledNonAffineCheckpoint:
    source_fp32: torch.Tensor
    centered_fp32: torch.Tensor
    rstd_fp32: torch.Tensor
    caller_sha256: str

    @property
    def tensors(self):
        return self.source_fp32, self.centered_fp32, self.rstd_fp32

    def rebind(self, boundary):
        values = tuple(boundary(self.tensors))
        if len(values) != 3 or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(self.tensors, values, strict=True)):
            raise ValueError('compiled non-affine checkpoint rebind changed its FP32 contract')
        return replace(self, source_fp32=values[0], centered_fp32=values[1], rstd_fp32=values[2])


class DenseCompiledNonAffineNorm(DenseNativeLayerNorm):
    def __init__(self, *args, adjoint_boundary='consumer', caller_batch_size=1, **kwargs):
        if adjoint_boundary not in ('consumer', 'caller'):
            raise ValueError('compiled non-affine norm needs an explicit adjoint boundary')
        super().__init__(*args, **kwargs)
        if type(caller_batch_size) is not int or caller_batch_size <= 0 or self.rows % caller_batch_size:
            raise ValueError('compiled non-affine norm requires its divisible source batch')
        self.source_shape = (caller_batch_size, self.rows // caller_batch_size, self.width)
        self.adjoint_boundary = adjoint_boundary

    @torch.no_grad()
    def forward(self, source):
        self._check(source)
        fp32 = self._widen(source, 'source_fp32').reshape(self.source_shape)
        if self.device.type == 'xla':
            # The retained reference has ttir.layer_norm -> ttnn.layer_norm,
            # with NO weight/bias operands. The SDK composite preserves that
            # primitive; native_layer_norm eager lowering instead selects
            # batch_norm_training, whose reduction is a different contract.
            from tt_torch.composite_ops import composite_layer_norm
            output = composite_layer_norm(fp32, [self.width], None, None, self.caller.epsilon)
        else:
            output = torch.nn.functional.layer_norm(fp32, [self.width], None, None, self.caller.epsilon)
        mean = fp32.mean(-1, keepdim=True)
        centered = fp32 - mean
        variance = (centered * centered).mean(-1, keepdim=True)
        rstd = (variance + self.caller.epsilon).rsqrt()
        saved = DenseCompiledNonAffineCheckpoint(fp32, centered, rstd, self.caller.sha256)
        return output.reshape(self.rows, self.width).bfloat16(), saved

    def _raw_adjoint(self, saved, gradient):
        self._check(gradient)
        shape = self.source_shape
        if (not isinstance(saved, DenseCompiledNonAffineCheckpoint)
                or saved.caller_sha256 != self.caller.sha256
                or saved.source_fp32.shape != shape or saved.centered_fp32.shape != shape
                or saved.rstd_fp32.shape != (*shape[:-1], 1)
                or any(v.dtype != torch.float32 or v.device != self.device for v in saved.tensors)):
            raise ValueError('compiled non-affine adjoint needs its unchanged actual checkpoint')
        weighted = self._widen(gradient, 'compiled_gradient_fp32').reshape(shape)
        direct = weighted * saved.rstd_fp32
        variance_gradient = (weighted * saved.centered_fp32).sum(-1, keepdim=True) * -.5
        # The reference contains a same-shape F32 tensor exponent. Do not elect
        # scalar-power, xhat, rstd/H, or a reassociated reduction as equivalent.
        exponent = torch.full_like(saved.rstd_fp32, 3.)
        variance_gradient = variance_gradient * torch.pow(saved.rstd_fp32, exponent)
        variance_gradient = variance_gradient * (2. / self.width)
        centered_gradient = variance_gradient * saved.centered_fp32
        mean_gradient = (-direct).sum(-1, keepdim=True).expand_as(direct) / self.width
        return direct + (centered_gradient + mean_gradient)

    @torch.no_grad()
    def backward(self, saved, gradient):
        rounded = self._raw_adjoint(saved, gradient).bfloat16()
        if self.adjoint_boundary == 'caller':
            rounded, = self._boundary((rounded,))
        return rounded.reshape_as(gradient)

    @torch.no_grad()
    def backward_edges(self, saved, gradient):
        raw = self._raw_adjoint(saved, gradient)
        return raw.bfloat16().reshape_as(gradient), raw.reshape_as(gradient)

    def provenance(self):
        report = super().provenance()
        report.update(contract='explicit_original_compiled_TT_nonaffine_norm_v1',
            forward_owner='original_FP32_nonaffine_ttnn_layer_norm_SDK_composite',
            internal_identity='legacy private allocation retained, NOT an operand of the compiled LayerNorm contract',
            backward_owner='original_FP32_variance_mean_decomposition_then_BF16',
            compiled_checkpoint_contract='original_TT_centered_FP32_statistics_variance_mean_adjoint_v1',
            saved_statistics='actual_3D_source_centered_mean_square_rsqrt_not_SDK_private_statistics',
            adjoint_power='same_shape_FP32_tensor_exponent3',
            backward_root=self.adjoint_boundary,
            compiled_adjoint='direct_plus_centered_correction_plus_negative_direct_reduction',
            default_public_selected=False, whole_model_numerical_accepted=False)
        return report
