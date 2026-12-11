"""Explicit compiled-TT affine LayerNorm owner, not the analytic CPU oracle.

The architecture-safe frontend installs StableLayerNorm, but the retained TT
program differentiates its FP32 forward expression. That emitted variance/mean
adjoint is NOT the normalized-input analytic adjoint in dense_layer_norm.py.
The emitted FORWARD additionally rounds centered values to BF16 and fuses an
RMSNorm/gamma before adding FP32 bias; backward statistics stay unrounded FP32.
This separate owner preserves both contracts, scalar power, two arrivals from
centered*centered, and BF16 caller root. Existing numerical owners are unchanged.
Construction alone does not constitute native or whole-model qualification.
"""
from dataclasses import dataclass, replace
import math

import torch

from .dense_projection import DenseDestinations
from .dense_state import DenseNormState
from .compiled_rms_norm_composite import CompiledRMSNormComposite


@dataclass(frozen=True)
class DenseCompiledAffineCheckpoint:
    centered_fp32: torch.Tensor
    rstd_fp32: torch.Tensor
    owner: object

    @property
    def tensors(self):
        return self.centered_fp32, self.rstd_fp32

    def rebind(self, boundary):
        values = tuple(boundary(self.tensors))
        if len(values) != 2 or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(self.tensors, values, strict=True)):
            raise ValueError('compiled affine checkpoint changed its FP32 statistics')
        return replace(self, centered_fp32=values[0], rstd_fp32=values[1])


class DenseCompiledAffineNorm:
    """One frozen affine pair and bucket-private, same-owner checkpoints."""
    checkpoint_replay_stateless = True  # Immutable same-owner centered/rstd checkpoint.

    def __init__(self, norm, *, rows, device, destinations, prefix, adjoint_boundary='caller',
                 shared_frozen_from=None, join_gradient_source_retirement=False):
        if (not isinstance(norm, DenseNormState) or norm.kind != 'layer_norm'
                or norm.native_caller is not None or norm.weight is None or norm.bias is None
                or norm.weight.ndim != 1 or norm.bias.shape != norm.weight.shape
                or norm.weight.dtype != torch.bfloat16 or norm.bias.dtype != norm.weight.dtype
                or norm.weight.requires_grad or norm.bias.requires_grad
                or not math.isfinite(norm.epsilon) or norm.epsilon <= 0
                or type(rows) is not int or rows <= 0 or rows % 32
                or norm.weight.numel() % 32 or not isinstance(prefix, str) or not prefix
                or adjoint_boundary not in ('caller', 'consumer')):
            raise ValueError('compiled affine norm needs actual frozen BF16 weight/bias and tiled geometry')
        if type(join_gradient_source_retirement) is not bool:
            raise ValueError('affine gradient retirement policy must be boolean')
        self.join_gradient_source_retirement = join_gradient_source_retirement
        self.device = torch.device(device)
        if (self.device.type not in ('cpu', 'xla') or not isinstance(destinations, DenseDestinations)
                or destinations.device != self.device):
            raise ValueError('compiled affine norm needs its caller-owned device destinations')
        self.norm, self.rows, self.width = norm, rows, norm.weight.numel()
        self.destinations, self.prefix, self.adjoint_boundary = destinations, prefix, adjoint_boundary
        self._compiled_rms_norm = CompiledRMSNormComposite([self.width], norm.epsilon)
        if shared_frozen_from is None:
            from .segmented_resident_engine import stream_initialized_input
            self.weight = stream_initialized_input('dense.affine.weight', norm.weight, self.device)
            self.bias = stream_initialized_input('dense.affine.bias', norm.bias, self.device)
        else:
            if (not isinstance(shared_frozen_from, DenseCompiledAffineNorm)
                    or shared_frozen_from.norm is not norm or shared_frozen_from.device != self.device):
                raise ValueError('compiled affine sharing must preserve the canonical frozen pair')
            self.weight, self.bias = shared_frozen_from.weight, shared_frozen_from.bias

    def _check(self, value):
        if (value.shape != (self.rows, self.width) or value.dtype != torch.bfloat16
                or value.device != self.device):
            raise ValueError('compiled affine norm input differs from its physical BF16 matrix')

    def _widen(self, value, name, *, retire=True):
        if self.device.type == 'cpu':
            return value.float()
        from tt_finetune.kernels.tt_lang_bf16_widen import build_bf16_widen
        key = self.prefix + '.' + name
        widened = build_bf16_widen(rows=self.rows, columns=self.width)(value,
            self.destinations.buffer(key, value.shape, torch.float32))
        return self._retire_widened(value, widened) if retire else widened

    def _retire_widened(self, value, widened):
        # Preserve the existing live-word widening owner's retirement seam:
        # its DPS output is a device leaf before generic FP32 reductions.
        keys = [n for n in self.destinations.values if n.startswith(self.prefix + '.')]
        unique = tuple({id(v):v for v in (value, widened,
            *(self.destinations.values[n] for n in keys))}.values())
        leaves = self._boundary(unique)
        mapping = dict(zip(map(id, unique), leaves, strict=True))
        self.destinations.values.update({n:mapping[id(self.destinations.values[n])] for n in keys})
        return mapping[id(widened)]

    @staticmethod
    def _boundary(values):
        if values and values[0].device.type == 'xla':
            from .segmented_resident_engine import _device_data_leaves
            return _device_data_leaves(tuple(values), allow_materialized_aliases=True)
        return tuple(values)

    @torch.no_grad()
    def forward(self, source, *, completed_sources=None, defer_source_retirement=False):
        self._check(source)
        if (type(defer_source_retirement) is not bool
                or (defer_source_retirement and completed_sources is not None)):
            raise ValueError('deferred affine source cannot borrow a completed source')
        if defer_source_retirement:
            # The enclosing layer retires this original DPS cache and both
            # checkpoint statistics together. No operand is completed here.
            widened = self._widen(source, 'source_fp32', retire=False)
        else:
            widened = (self._widen(source, 'source_fp32') if completed_sources is None
                else completed_sources.source(self, source))
        value = widened.reshape(1, self.rows, self.width)
        centered = value - value.mean(-1, keepdim=True)
        variance = (centered * centered).mean(-1, keepdim=True)
        rstd = (variance + self.norm.epsilon).rsqrt()
        # The established executable fuses the forward to centered BF16 RMSNorm
        # with BF16 gamma, not a literal FP32 normalization/affine expression.
        # Retaining FP32 rstd for backward must NOT disable or replace this fuse.
        rounded_centered = centered.reshape_as(source).bfloat16()
        if self.device.type == 'xla':
            normalized = self._compiled_rms_norm(rounded_centered, self.weight)
        else:
            normalized = torch.nn.functional.rms_norm(rounded_centered, [self.width], self.weight, self.norm.epsilon)
        output = (normalized.float() + self.bias.float()).bfloat16()
        return output.reshape_as(source), DenseCompiledAffineCheckpoint(centered, rstd, self)

    def _joined_weighted_source(self, gradient):
        # Retire the original widening DPS/cache roots together with the
        # original FLAT weighted output. The subsequent 3D adjoint seams stay.
        widened = self._widen(gradient, 'gradient_fp32', retire=False)
        weighted = widened * self.weight.float()
        keys = [n for n in self.destinations.values if n.startswith(self.prefix + '.')]
        roots = tuple({id(v):v for v in (gradient, widened, weighted,
            *(self.destinations.values[n] for n in keys))}.values())
        leaves = self._boundary(roots)
        mapping = dict(zip(map(id, roots), leaves, strict=True))
        self.destinations.values.update({n:mapping[id(self.destinations.values[n])] for n in keys})
        return mapping[id(weighted)]

    def _raw_adjoint(self, saved, gradient):
        self._check(gradient)
        if (not isinstance(saved, DenseCompiledAffineCheckpoint) or saved.owner is not self
                or saved.centered_fp32.shape != (1, self.rows, self.width)
                or saved.rstd_fp32.shape != (1, self.rows, 1)
                or any(v.dtype != torch.float32 or v.device != self.device for v in saved.tensors)):
            raise ValueError('compiled affine adjoint needs its exact same-owner 3D checkpoint')
        # The actual graph weights the flat incoming derivative, THEN reshapes
        # it to the original B1/T/H moment geometry. Do not flatten reductions.
        if self.join_gradient_source_retirement:
            weighted = self._joined_weighted_source(gradient)
        else:
            weighted = self._widen(gradient, 'gradient_fp32') * self.weight.float()
            # Original weights the FLAT matrix before its B1/T/H reshape.
            # Both policies retain that output before the 3D reductions.
            weighted, = self._boundary((weighted,))
        weighted = weighted.reshape(1, self.rows, self.width)
        direct = weighted * saved.rstd_fp32
        variance_gradient = (weighted * saved.centered_fp32).sum(-1, keepdim=True) * -.5
        variance_gradient = variance_gradient * torch.pow(saved.rstd_fp32, 3.)
        variance_gradient = variance_gradient / self.width
        # Original ExpandBackward lowers to a MATERIALIZED repeat, not the
        # direct broadcast multiply produced by expand_as in this new graph.
        correction = variance_gradient.repeat(1, 1, self.width) * saved.centered_fp32
        # Two DISTINCT input arrivals from centered*centered. A factor2 or an
        # xhat/mean_projected rewrite would change the established TT bytes.
        centered_gradient = (direct + correction) + correction
        mean_sum = (-centered_gradient).sum(-1, keepdim=True)
        # Preserve the recorded 3D reduction root before flattening. Publishing
        # only the final 2D matrix let the compiler select keep_dim=false and
        # commute the flat division/join into a different 3D broadcast.
        centered_gradient, mean_sum = self._boundary((centered_gradient, mean_sum))
        mean_gradient = mean_sum.reshape(self.rows, 1) / self.width
        return centered_gradient.reshape(self.rows, self.width) + mean_gradient.repeat(1, self.width)

    @torch.no_grad()
    def backward(self, saved, gradient):
        rounded = self._raw_adjoint(saved, gradient).bfloat16()
        if self.adjoint_boundary == 'caller':
            rounded, = self._boundary((rounded,))
        return rounded

    @torch.no_grad()
    def backward_edges(self, saved, gradient):
        raw = self._raw_adjoint(saved, gradient)
        return raw.bfloat16(), raw

    def boundary_tensors(self):
        return self.weight, self.bias

    def rebind(self, boundary):
        values = tuple(boundary(self.boundary_tensors()))
        if len(values) != 2 or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(self.boundary_tensors(), values, strict=True)):
            raise ValueError('compiled affine frozen operands changed during retirement')
        self.weight, self.bias = values

    def rebind_leaves(self, mapping):
        """Join the enclosing layer's ONE retirement, not a second boundary."""
        self.rebind(lambda values: tuple(mapping[id(value)] for value in values))

    def provenance(self):
        return dict(contract='explicit_architecture_safe_compiled_TT_affine_norm_v1',
            compiler_composite_identity=self._compiled_rms_norm.provenance(),
            rows=self.rows, width=self.width, epsilon=self.norm.epsilon,
            forward_owner='original_FP32_center_BF16_RMSNorm_gamma_FP32_bias_BF16',
            saved_statistics='actual_B1_T_H_centered_and_rstd_FP32',
            gradient_source_retirement=('original_flat_weighted_root_join' if self.join_gradient_source_retirement else 'literal_separate_source_completion'),
            backward_owner='emitted_variance_mean_adjoint_NOT_normalized_input_analytic',
            backward_arrivals='(direct+variance_correction)+variance_correction_then_mean',
            adjoint_geometry='flat_weighted_then_3D_sum_keepdim_then_flat_repeat_join',
            adjoint_power='FP32_scalar_exponent3', backward_root=self.adjoint_boundary,
            native_accepted=False, whole_model_numerical_accepted=False)
