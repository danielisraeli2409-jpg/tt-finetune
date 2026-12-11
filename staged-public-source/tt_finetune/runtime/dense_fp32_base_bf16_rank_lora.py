"""FP32 frozen-base/output/adjoint, BF16 LoRA source/rank/parameters.

Distinct from FP32-rank first-caller projection. Frozen matrices remain BF16.
Uses existing BF16 LoRA forward/backward and mixed native matrices, no decoder
autograd/CPU fallback or model selection. Construction is not qualification.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from .dense_fp32_rank_lora import FP32RankLoRAProjection
from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase


@dataclass(frozen=True)
class BF16RankCheckpoint:
    source: torch.Tensor
    rank: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    generation: int


class FP32BaseBF16RankProjection(FP32RankLoRAProjection):
    def __init__(self, weight_out_in, bias, *, reference_base_width=None, reference_rank_width=None, **kwargs):
        super().__init__(weight_out_in, bias, **kwargs)
        self.reference_base_width = self.outputs if reference_base_width is None else reference_base_width
        self.reference_rank_width = self.logical_rank if reference_rank_width is None else reference_rank_width
        if (any(type(v) is not int or v <= 0 for v in (self.reference_base_width, self.reference_rank_width))
                or self.reference_base_width < self.outputs or self.reference_base_width % 32
                or self.reference_base_width > 262144 or self.reference_rank_width < self.logical_rank
                or self.reference_rank_width > 262144):
            raise ValueError('FP32 base/BF16 rank requires its actual bounded shared projection widths')
        if bias is None and self._base_phase(self.reference_base_width) != self._base_phase(self.outputs):
            raise NotImplementedError('grouped mixed bias-free base phase is not represented by this biased-linear owner')
        self.physical_rank = (self.logical_rank + 31) // 32 * 32
        self.forward_lora = self.backward_lora = None
        if self.device.type == 'xla':
            from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
            from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
            self.forward_lora = build_tt_lang_native_lora_o_path(tokens=self.tokens, hidden_features=self.inputs,
                output_features=self.outputs, logical_rank=self.logical_rank, scale=self.scale,
                debug_stage='scaled', memory_mode='all_dram', rank_k_tiles_per_phase=interleaved_matmul_k_phase(
                    rows=self.tokens, reduction=self.inputs, columns=self.reference_rank_width))
            self.backward_lora = build_tt_lang_native_frozen_lora_backward(tokens=self.tokens, input_features=self.inputs,
                output_features=self.outputs, physical_rank=self.physical_rank, logical_rank=self.logical_rank,
                scale=self.scale, include_base_gradient=False, private_memory='clone')
            self.operation_ids.update(op._tt_lang_operation_entry.operation_id for op in (self.forward_lora, self.backward_lora))

    def _base_phase(self, width):
        return interleaved_matmul_k_phase(rows=self.tokens, reduction=self.inputs, columns=width)

    def _base(self, source):
        if self.device.type == 'cpu' or self.bias is None:
            return super()._base(source)
        from tt_finetune.kernels.tt_lang_grouped_mixed_linear import build_grouped_mixed_linear
        operation = build_grouped_mixed_linear(tokens=self.tokens, inputs=self.inputs, outputs=self.outputs,
            reference_outputs=self.reference_base_width)
        output = self.destinations.buffer('base', (self.tokens, self.outputs), dtype=torch.float32)
        source, weight, bias, output = self._retire(source, self.weight, self.bias, output)
        self.operation_ids.add(operation._tt_lang_operation_entry.operation_id)
        result, = self._retire(operation(source, weight, bias, output))
        return result

    @torch.no_grad()
    def forward(self, source, *, save_backward=True):
        if self.failed or self.pending is not None or self.a is None:
            raise RuntimeError('mixed BF16-rank forward needs its healthy idle current state')
        if (type(save_backward) is not bool or source.shape != (self.tokens, self.inputs)
                or source.dtype != torch.float32 or source.device != self.device):
            raise ValueError('mixed BF16-rank projection needs actual FP32 source')
        try:
            source, = self._retire(source)
            adapter_source, = self._retire(source.bfloat16())
            if self.device.type == 'cpu':
                rank = F.linear(adapter_source, self.a)
                delta = F.linear(rank, self.b) * self.scale
            else:
                delta, rank = self.forward_lora(adapter_source, self.weight,
                    F.pad(self.a, (0, 0, 0, self.physical_rank-self.logical_rank)),
                    F.pad(self.b, (0, self.physical_rank-self.logical_rank)),
                    self.destinations.buffer('delta', (self.tokens, self.outputs)),
                    self.destinations.buffer('rank', (self.tokens, self.physical_rank)))
                rank_destination = rank
                rank = rank_destination[:, :self.logical_rank]
            output = self._base(source) + delta.float()
            if self.device.type == 'xla':
                from .segmented_resident_engine import bind_symbolic_auxiliary_outputs

                # Finish the caller-owned buffers with their existing lossless
                # handoff. The logical rank slice alone leaves its producer live.
                bind_symbolic_auxiliary_outputs((delta, rank_destination))
            output, adapter_source, rank = self._retire(output, adapter_source, rank)
            if save_backward:
                self.pending = BF16RankCheckpoint(adapter_source, rank, self.a, self.b, self.generation)
            return output
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient, *, accumulated_input=None):
        saved = self.pending
        if (self.failed or not isinstance(saved, BF16RankCheckpoint) or saved.generation != self.generation
                or saved.a is not self.a or saved.b is not self.b):
            raise RuntimeError('mixed BF16-rank backward needs its exact saved generation')
        if (gradient.shape != (self.tokens, self.outputs) or gradient.dtype != torch.float32
                or gradient.device != self.device or accumulated_input is not None and
                (accumulated_input.shape != (self.tokens, self.inputs)
                 or accumulated_input.dtype != torch.float32 or accumulated_input.device != self.device)):
            raise ValueError('mixed BF16-rank adjoint differs from its actual FP32 boundary')
        try:
            adapter_gradient, = self._retire(gradient.bfloat16())
            if self.device.type == 'cpu':
                scaled = adapter_gradient * self.scale
                dr = scaled @ saved.b
                da, db = (saved.source.T @ dr).T, (saved.rank.T @ scaled).T
                adapter = dr @ saved.a
            else:
                adapter, da, db = self.backward_lora(saved.source, adapter_gradient, saved.rank, saved.a, saved.b,
                    self.destinations.buffer('dx_adapter', (self.tokens, self.inputs)),
                    self.destinations.buffer('da', saved.a.shape), self.destinations.buffer('db', saved.b.shape))
            base = self._matrix(gradient, self.weight, name='dx_base')
            dx = adapter.float() + base if accumulated_input is None else (accumulated_input + adapter.float()) + base
            if self.device.type == 'xla':
                from .segmented_resident_engine import bind_symbolic_auxiliary_outputs

                bind_symbolic_auxiliary_outputs((adapter,))
            dx, da, db = self._retire(dx, da, db)
            self.pending = None
            return dx, da, db
        except Exception:
            self.failed = True
            raise

    def provenance(self):
        value = super().provenance()
        value.update(contract='FP32_frozen_base_BF16_LoRA_source_rank_adjoint_parameter_v1',
            rank_dtype='torch.bfloat16', adapter_source_dtype='torch.bfloat16',
            reference_base_width=self.reference_base_width, reference_rank_width=self.reference_rank_width,
            reference_base_k_phase=self._base_phase(self.reference_base_width),
            parameter_gradient_geometry='existing_native_BF16_saved_rank_LoRA_adjoint',
            input_adjoint_order='(prior+BF16_adapter_dX.float)+FP32_base_dX',
            full_FP32_frozen_weight_copy_retained=False)
        return value
