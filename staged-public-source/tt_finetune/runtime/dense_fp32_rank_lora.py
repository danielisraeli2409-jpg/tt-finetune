"""Distinct FP32 source/rank/adjoint, BF16 parameter native LoRA projection.

Never silently substitutes for the accepted BF16-rank owner. Native matrix
programs preserve mixed operand storage and exact logical rank. No evolving
host work, whole-decoder autograd, default/public selection or acceptance.
"""
from dataclasses import dataclass
import math
import torch
from .dense_projection import DenseDestinations

CONTRACT = 'FP32_source_rank_delta_dX_BF16_parameters_RHS_transpose_adjoint_v2'


@dataclass(frozen=True)
class FP32RankCheckpoint:
    source: torch.Tensor
    rank: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    generation: int


class FP32RankLoRAProjection:
    def __init__(self, weight_out_in, bias, *, tokens, rank, scale, device, destinations,
                 allow_cpu_diagnostic=False):
        self.device = torch.device(device)
        if (type(allow_cpu_diagnostic) is not bool
                or self.device.type not in ('cpu', 'xla')
                or (self.device.type == 'cpu') != allow_cpu_diagnostic
                or not isinstance(destinations, DenseDestinations) or destinations.device != self.device):
            raise ValueError('FP32-rank owner requires XLA destinations; CPU is explicit diagnostic only')
        if (weight_out_in.ndim != 2 or weight_out_in.dtype != torch.bfloat16 or weight_out_in.requires_grad
                or any(n <= 0 or n % 32 for n in weight_out_in.shape)
                or type(tokens) is not int or tokens <= 0 or tokens % 32
                or type(rank) is not int or rank <= 0
                or isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0):
            raise ValueError('FP32-rank owner needs frozen BF16 matrix/tiled tokens/explicit logical rank and scale')
        self.outputs, self.inputs = weight_out_in.shape
        if bias is not None and (bias.shape != (self.outputs,) or bias.dtype != torch.bfloat16
                or bias.device != weight_out_in.device or bias.requires_grad):
            raise ValueError('FP32-rank frozen bias differs from the actual BF16 base matrix')
        from .segmented_resident_engine import stream_initialized_input

        self.weight = stream_initialized_input('dense.fp32_rank.weight', weight_out_in, self.device)
        self.bias = None if bias is None else stream_initialized_input(
            'dense.fp32_rank.bias', bias.float(), self.device).reshape(1, -1)
        self.tokens, self.logical_rank, self.scale = tokens, rank, float(scale)
        self.destinations, self.a, self.b, self.pending = destinations, None, None, None
        self.generation, self.failed, self.operation_ids = 0, False, set()

    def _retire(self, *values):
        if self.device.type == 'cpu':
            return values
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values), allow_materialized_aliases=True)

    def _matrix(self, lhs, rhs, *, name, transpose_a=False, transpose_b=False):
        if self.device.type == 'cpu':
            return (lhs.T if transpose_a else lhs) @ (rhs.T if transpose_b else rhs).float()
        from tt_finetune.kernels.tt_lang_mixed_matrix import build_mixed_matrix_matmul, mixed_matrix_shape
        shape = mixed_matrix_shape(tuple(lhs.shape), tuple(rhs.shape), transpose_a=transpose_a,
            transpose_b=transpose_b, allow_partial_tiles=True)
        output = self.destinations.buffer(name, shape, dtype=torch.float32)
        lhs, rhs, output = self._retire(lhs, rhs, output)
        operation = build_mixed_matrix_matmul(lhs_shape=tuple(lhs.shape), rhs_shape=tuple(rhs.shape),
            rhs_dtype=rhs.dtype, transpose_a=transpose_a, transpose_b=transpose_b, allow_partial_tiles=True)
        self.operation_ids.add(operation._tt_lang_operation_entry.operation_id)
        result, = self._retire(operation(lhs, rhs, output))
        return result

    def _base(self, source):
        if self.bias is None:
            return self._matrix(source, self.weight, name='base', transpose_b=True)
        if self.device.type == 'cpu':
            return torch.nn.functional.linear(source, self.weight.float(), self.bias.reshape(-1))
        from tt_finetune.kernels.tt_lang_mixed_matrix import build_mixed_matrix_linear
        output = self.destinations.buffer('base', (self.tokens, self.outputs), dtype=torch.float32)
        source, weight, bias, output = self._retire(source, self.weight, self.bias, output)
        operation = build_mixed_matrix_linear(lhs_shape=tuple(source.shape), rhs_shape=tuple(weight.shape), rhs_dtype=weight.dtype)
        self.operation_ids.add(operation._tt_lang_operation_entry.operation_id)
        result, = self._retire(operation(source, weight, bias, output))
        return result

    def refresh(self, a, b):
        if self.failed or self.pending is not None:
            raise RuntimeError('FP32-rank owner has failed or unconsumed projection state')
        if (a.shape != (self.logical_rank, self.inputs) or b.shape != (self.outputs, self.logical_rank)
                or any(v.dtype != torch.bfloat16 or v.device != self.device or v.requires_grad for v in (a, b))):
            raise ValueError('FP32-rank owner requires its actual logical BF16 adapter parameters')
        self.a, self.b, self.generation = a, b, self.generation + 1

    @torch.no_grad()
    def forward(self, source, *, save_backward=True):
        if self.failed or self.pending is not None or self.a is None:
            raise RuntimeError('FP32-rank forward requires healthy idle current parameters')
        if (type(save_backward) is not bool or source.shape != (self.tokens, self.inputs)
                or source.dtype != torch.float32 or source.device != self.device):
            raise ValueError('FP32-rank source must preserve the actual FP32 caller')
        try:
            source, = self._retire(source)
            base = self._base(source)
            rank = self._matrix(source, self.a, name='rank', transpose_b=True)
            delta = self._matrix(rank, self.b, name='delta', transpose_b=True)
            output, = self._retire(base + delta * self.scale)
            if save_backward:
                self.pending = FP32RankCheckpoint(source, rank, self.a, self.b, self.generation)
            return output
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient, *, accumulated_input=None):
        saved = self.pending
        if (self.failed or saved is None or saved.generation != self.generation
                or saved.a is not self.a or saved.b is not self.b):
            raise RuntimeError('FP32-rank backward requires its exact healthy saved generation')
        if (gradient.shape != (self.tokens, self.outputs) or gradient.dtype != torch.float32
                or gradient.device != self.device or accumulated_input is not None and
                (accumulated_input.shape != (self.tokens, self.inputs)
                 or accumulated_input.dtype != torch.float32 or accumulated_input.device != self.device)):
            raise ValueError('FP32-rank output/accumulated adjoint differs from its actual FP32 boundary')
        try:
            scaled, = self._retire(gradient * self.scale)
            dr = self._matrix(scaled, saved.b, name='d_rank')
            # The actual rank3 Original TT RHS adjoint contracts the original
            # lhs.T @ gradient, packs BF16, THEN transposes back to parameter
            # storage. Reversing the matrices is algebraically equivalent but
            # selects different native reduction geometry and changes bytes.
            db = self._matrix(saved.rank, scaled, name='d_b_rhs_transpose', transpose_a=True).bfloat16().T
            da = self._matrix(saved.source, dr, name='d_a_rhs_transpose', transpose_a=True).bfloat16().T
            dx_adapter = self._matrix(dr, saved.a, name='dx_adapter')
            dx_base = self._matrix(gradient, self.weight, name='dx_base')
            dx = dx_adapter + dx_base if accumulated_input is None else (accumulated_input + dx_adapter) + dx_base
            dx, da, db = self._retire(dx, da, db)
            self.pending = None
            return dx, da, db
        except Exception:
            self.failed = True
            raise

    def provenance(self):
        return dict(contract=CONTRACT, tokens=self.tokens, logical_rank=self.logical_rank,
            hidden_dtype='torch.float32', rank_dtype='torch.float32', parameter_dtype='torch.bfloat16',
            frozen_matrix_storage='BF16_not_widened', parameter_gradient_dtype='torch.bfloat16',
            input_adjoint_dtype='torch.float32', accumulation='(prior+adapter_dX)+base_dX',
            parameter_gradient_geometry='original_lhs_transpose_matmul_then_BF16_pack_then_parameter_transpose',
            native_operation_ids=sorted(self.operation_ids), CPU_diagnostic_NOT_native=self.device.type == 'cpu',
            checkpoint_live=self.pending is not None, generation=self.generation,
            model_accuracy_and_lifecycle_NOT_accepted=True)
