"""Distinct compact FP32 stochastic flattened-MQA candidate, not public yet.

Preserve the literal QK/div/where/add/softmax/coefficient/PV grammar and ONE
joint head-major H*S dK/dV reduction. Source-scoped component and model gates
are separate. Existing grouped GQA, MHA and historical references are unedited.
"""
from dataclasses import dataclass

import torch

from .dense_two_axis_phased_attention import (
    PhasedTwoAxisPlan, DensePhasedTwoAxisAttention, PhasedAttentionCheckpoint)
from ..kernels.tt_lang_two_axis_flattened_mqa import (
    FlattenedMQAGeometry, FlattenedMQAForwardPlan, FlattenedMQABackwardPlan,
    build_forward, build_backward)


@dataclass(frozen=True)
class FlattenedMQATwoAxisPlan(PhasedTwoAxisPlan):
    divisor: float = 1.

    @property
    def geometry(self):
        return FlattenedMQAGeometry(1, self.heads, self.tokens, self.dimension,
            mask_fill=torch.finfo(torch.bfloat16).min)

    @property
    def forward_plan(self):
        return FlattenedMQAForwardPlan(self.geometry, self.qkv_dtype, self.site.probability, self.divisor)

    @property
    def kv_shape(self):
        return self.tokens, self.dimension

    @property
    def logical_kv_shape(self):
        return 1, self.tokens, self.dimension


class DenseFlattenedMQATwoAxisAttention(DensePhasedTwoAxisAttention):
    fixed_attention_tile_tokens = 32

    def __init__(self, plan, **kwargs):
        if type(plan) is not FlattenedMQATwoAxisPlan:
            raise ValueError('flattened attention requires its distinct joint-head reduction plan')
        super().__init__(plan, **kwargs)

    def destination_specs(self):
        p = self.plan
        return dict(forward=(p.vector_shape, torch.float32), rematerialized=(p.vector_shape, torch.float32),
            maximum=(p.statistics_shape, torch.float32), inverse=(p.statistics_shape, torch.float32),
            correction=(p.statistics_shape, torch.float32), dq=(p.vector_shape, torch.float32),
            dk=(p.kv_shape, torch.float32), dv=(p.kv_shape, torch.float32))

    def boundary_scratch_names(self):
        return tuple('flat_mqa_attention.'+role for role in self.destination_specs())

    def _buffer(self, role):
        if role not in self.destination_specs():
            raise ValueError('unrepresented flattened destination or quadratic scratch')
        shape, dtype = self.destination_specs()[role]
        return self.destinations.buffer('flat_mqa_attention.'+role, shape, dtype)

    def _check(self, q, k, v, frame):
        from .dense_phased_dropout import PhasedDropoutFrame
        p = self.plan
        if (not isinstance(frame, PhasedDropoutFrame) or p.site not in frame.plan.sites or not frame.training
                or any(tuple(t.shape) != shape or t.dtype != torch.float32 or t.device != self.device or t.requires_grad
                    for t, shape in zip((q, k, v), (p.logical_shape, p.logical_kv_shape, p.logical_kv_shape), strict=True))):
            raise ValueError('flattened attention changed FP32/compact-KV/actual stochastic-frame ABI')

    def _run_forward(self, q, k, v, frame, role):
        state = self._metadata(frame)
        out, mx, iv = self._retire(self._buffer(role), self._buffer('maximum'), self._buffer('inverse'))
        return self._retire(*self._call(build_forward(self.plan.forward_plan), q, k, v, state, out, mx, iv))

    @torch.no_grad()
    def forward(self, q, k, v, frame, *, save_backward=True):
        self._check(q, k, v, frame)
        if type(save_backward) is not bool or self.failed or self.pending is not None:
            raise RuntimeError('flattened attention needs its healthy idle checkpoint lifetime')
        try:
            q, k, v = self._retire(q.reshape(self.plan.vector_shape), k.reshape(self.plan.kv_shape), v.reshape(self.plan.kv_shape))
            out, mx, iv = self._run_forward(q, k, v, frame, 'forward')
            if save_backward:
                self.generation += 1
                self.pending = PhasedAttentionCheckpoint(q, k, v, mx, iv, frame, self.generation)
            self.forward_calls += 1
            return self._retire(out.reshape(self.plan.logical_shape))[0]
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient, *, expected_generation):
        p = self.pending
        if (self.failed or p is None or type(expected_generation) is not int or expected_generation != p.generation
                or p.generation != self.generation or tuple(gradient.shape) != self.plan.logical_shape
                or gradient.dtype != torch.float32 or gradient.device != self.device or gradient.requires_grad):
            raise ValueError('flattened backward needs the exact saved generation and FP32 top')
        try:
            q, k, v, mx, iv = self.tensors
            dy, state = self._retire(gradient.reshape(self.plan.vector_shape), self._metadata(p.frame))
            c, dq, dk, dv = self._retire(*(self._buffer(role) for role in ('correction', 'dq', 'dk', 'dv')))
            common = (q, k, v, dy, mx, iv, state)
            for role in ('row_correction', 'dq', 'dkdv'):
                op = build_backward(FlattenedMQABackwardPlan(self.plan.geometry, role,
                    torch.float32, self.plan.site.probability, self.plan.divisor))
                if role == 'row_correction':
                    c, = self._retire(self._call(op, *common, c))
                elif role == 'dq':
                    dq, = self._retire(self._call(op, *common, c, dq))
                else:
                    dk, dv = self._retire(*self._call(op, *common, c, dk, dv))
            result = self._retire(dq.reshape(self.plan.logical_shape),
                dk.reshape(self.plan.logical_kv_shape), dv.reshape(self.plan.logical_kv_shape))
            self.pending = None
            self.backward_calls += 1
            return result
        except Exception:
            self.failed = True
            raise

    def workspace_provenance(self):
        from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
        specs = self.destination_specs()
        sizes = {role: tiled_interleaved_dram_bytes(shape, dtype, bank_count=8, alignment_bytes=64)
            for role, (shape, dtype) in specs.items()}
        phases = dict(forward=sum(sizes[n] for n in ('forward', 'maximum', 'inverse')),
            rematerialization=sum(sizes[n] for n in ('rematerialized', 'maximum', 'inverse')),
            backward=sum(sizes[n] for n in ('correction', 'dq', 'dk', 'dv')))
        p = self.plan
        return dict(contract='flattened_MQA_two_axis_linear_vectors_and_compact_statistics_v1',
            destinations={role: dict(shape=list(specs[role][0]), dtype=str(specs[role][1]),
                physical_DRAM_bytes=size) for role, size in sizes.items()},
            attention_tile=[32, 32], score_probability_coefficient_matrix_DRAM_bytes=0,
            compact_KV_without_repeat=True, metadata_bytes=4096,
            phase_cache_bytes=phases, phase_MAX_not_sum_bytes=max(phases.values()),
            source_CB_bytes=dict(forward=p.forward_plan.cb_bytes,
                **{phase: FlattenedMQABackwardPlan(p.geometry, phase, torch.float32,
                    p.site.probability, p.divisor).cb_bytes for phase in ('row_correction', 'dq', 'dkdv')}),
            checkpoint_alias_credit_bytes=0, actual_complete_physical_peak='UNKNOWN')

    def provenance(self):
        value = super().provenance()
        value.update(contract='FP32_flattened_MQA_joint_HS_two_axis_candidate_v1', kv_heads=1,
            query_geometry=list(self.plan.logical_shape), compact_KV_geometry=list(self.plan.logical_kv_shape),
            key_value_gradient_reduction='one_complete_head_major_H_times_S_carry_then_terminal_FP32_pack',
            score_grammar='FP32_QK_DIV_WHERE_F32min_ADD_BF16mask_SOFTMAX_FP32_COEFFICIENT_PRODUCT_PV',
            score_divisor=self.plan.divisor, physical_core_workspace=self.workspace_provenance(),
            public_model_numerical_and_complete_peak_NOT_accepted=True)
        return value
