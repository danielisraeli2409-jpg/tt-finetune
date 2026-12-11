"""Bounded caller for the existing original-TT split-root streamed contract.

Keep the legacy reference owner unchanged. Reuse the already-typed FP32
probability kernels, separate compact-key dQ and one-pack BF16 GQA reducer.
No score, probability or mask matrix is a device operand/checkpoint here.
"""
import math
import os

import torch

from .streamed_compiled_replay import StreamedCompiledAttention, position_qk
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_fp32_probability import (
    FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan, PHASES,
    build_fp32_probability_forward, build_fp32_probability_backward,
)
from ..kernels.tt_lang_separate_key_adjoint import SeparateKeyDQPlan, build_separate_key_dq
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan, build_bounded_gqa_reduce
from ..kernels.tt_lang_two_axis_output_schedule import output_scheduled_plan
from ..kernels.tt_lang_streamed_attention_backward_sequence import build_streamed_fp32_backward_sequence

POLICY_ENV = 'TT_FINETUNE_STREAMED_COMPILED_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY = 'two_axis_native_loop_candidate'


def configured_streamed_compiled_memory_policy():
    value = os.environ.get(POLICY_ENV, 'legacy')
    if value not in ('legacy', CANDIDATE_POLICY):
        raise ValueError('unknown streamed compiled-attention memory policy')
    return value


def streamed_compiled_attention_owner_class(legacy):
    if configured_streamed_compiled_memory_policy() == 'legacy':
        return legacy
    if legacy is not StreamedCompiledAttention:
        raise ValueError('two-axis streamed replay requires its original split-root owner')
    return StreamedTwoAxisCompiledAttention


def streamed_compiled_linear_reservations(geometry):
    """Retained replay state plus one parent layer's conservative scratch.

    Every layer keeps FP32 qs/ks and its PV/maximum/inverse destinations until
    reverse backward consumes it. BF16 original K/V, positions and the full
    active forward bank are already in the ordinary operand ledger. Other
    expanded/conversion/adjoint operands retire at the synchronous completed
    parent-layer boundary. Batched delegates keep ALL examples' destinations
    until that boundary; the bound is not just one B1 delegate's scratch.

    No numerical program, cache lifetime, guard or unknown-owner reservation
    changes. These are physical bank-rounded source bounds, not peak proof.
    """
    g = geometry
    b, s = getattr(g,'batch_size',1), g.sequence_length
    q, k, d = g.query_features, g.kv_features, g.head_dimension
    from .streamed_memory import reported_replay_survivor_bytes, _destination_dram_bytes
    from .streamed_batch_attention import batch_attention_transport_bytes
    # The native delegate's FP32 vector/statistics destinations are 2D, with
    # examples in disjoint namespaces. Round EACH allocation before B/L sums.
    q_vector = _destination_dram_bytes((s*(q//d),d),'float32')
    k_vector = _destination_dram_bytes((s*(k//d),d),'float32')
    statistics = _destination_dram_bytes((s*(q//d),32),'float32')
    transport = 0
    if b > 1:
        gradient_set = (_destination_dram_bytes((s*(q//d),d),'bfloat16')
            + 2*_destination_dram_bytes((s*(k//d),d),'bfloat16'))
        transport = max(batch_attention_transport_bytes(g),2*b*gradient_set)
    return dict(
        reported_inputs_and_final_hidden=reported_replay_survivor_bytes(g),
        all_layer_FP32_qs_ks_checkpoints=g.layers*b*(q_vector+k_vector),
        all_layer_attention_forward_destinations=g.layers*b*(q_vector+2*statistics),
        active_parent_layer_private_conversion_and_adjoint=b*(10*q_vector+8*k_vector+4*statistics),
        batch_adjoint_transport=transport)


def streamed_compiled_linear_reservation(geometry):
    return sum(streamed_compiled_linear_reservations(geometry).values())


class StreamedTwoAxisCompiledAttention(StreamedCompiledAttention):
    fixed_attention_tile_tokens = 32
    accepts_prepositioned_qk = True

    def __init__(self, layer):
        super().__init__(layer)
        s = layer.shape
        if (layer.device.type != 'xla' or s.batch_size != 1
                or s.head_dim not in (64, 128) or s.sequence_length % 32
                or s.query_heads % s.kv_heads or s.attention_scale != s.head_dim ** -.5
                or layer.position_mode not in ('none', 'split_half_rope')):
            raise ValueError('unrepresented actual streamed split-root attention geometry')
        self.geometry = TwoAxisEagerPlan(1, s.query_heads, s.sequence_length, s.head_dim)
        self.forward_plan = output_scheduled_plan(FP32ProbabilityForwardPlan(self.geometry, 'additive'))
        self.backward_plans = {n: output_scheduled_plan(FP32ProbabilityBackwardPlan(self.geometry, n, 'additive')) for n in PHASES}
        self.key_plan = SeparateKeyDQPlan(self.backward_plans['dq'], s.kv_heads)
        self.group_plan = BoundedGQAReducePlan(1, s.query_heads, s.kv_heads, s.sequence_length, s.head_dim)
        self.root_scale = math.sqrt(s.attention_scale)
        self.pending = None
        self.generation = 0
        self.sequence_backward_calls = 0

    def _retire(self, *values):
        return self.boundary(values)

    def _buffer(self, name, shape, dtype=torch.float32):
        p = self.forward_plan
        allowed = dict(pv=(p.vector_shape, torch.float32),
            maximum=(p.statistics_shape, torch.float32), inverse=(p.statistics_shape, torch.float32),
            correction=(p.statistics_shape, torch.float32),
            dq=(p.vector_shape, torch.float32), dk=(p.vector_shape, torch.float32), dv=(p.vector_shape, torch.float32),
            dk_group=(self.group_plan.output_shape, torch.bfloat16),
            dv_group=(self.group_plan.output_shape, torch.bfloat16))
        if allowed.get(name) != (tuple(shape), dtype):
            raise ValueError('streamed split-root workspace must retain its represented linear shape')
        # Replay forward creates its compact checkpoint destinations here.
        # The chain may retire these only AFTER that layer consumes backward.
        return self.layer._buffer('backward.compiled_two_axis.' + name, shape, dtype)

    def _score_operands(self, qs, key, value):
        h = self.geometry.heads
        expanded, values = self._retire(self.repeat_bf16(key, h).float() * self.root_scale,
            self.repeat_bf16(value, h).float())
        p = self.forward_plan
        return self._retire(qs.reshape(p.vector_shape), expanded.reshape(p.vector_shape), values.reshape(p.vector_shape))

    @torch.no_grad()
    def forward(self, ctx, query, key, value, cosine, sine, arena, scale, *, positioned_qk=None):
        from ..kernels.native_composed_attention_autograd import _validate
        from .dense_compiled_attention import compiled_sdpa_loss_scale
        import tt_torch.custom_ops
        tokens, h, hk, d = _validate(query, key, value)
        layer = self.layer
        if (self.pending is not None or query.device != layer.device
                or (tokens, h, hk, d) != (self.geometry.tokens, self.geometry.heads, self.group_plan.kv_heads, self.geometry.dimension)
                or scale != layer.shape.attention_scale):
            raise ValueError('streamed split-root forward changed its current geometry/checkpoint lease')
        if layer.position_mode == 'none' and arena is not None:
            raise ValueError('NoPE replay must not allocate inverse-RoPE storage')
        q, k, cosine, sine = position_qk(query, key, cosine, sine,
            position_mode=layer.position_mode, positioned_qk=positioned_qk)
        ctx._position_mode = layer.position_mode
        ctx.sequence, ctx.query_heads, ctx.kv_heads, ctx.head_dim = tokens, h, hk, d
        ctx._compiled_replay = layer.compiled_replay_active
        position = () if layer.position_mode == 'none' else (cosine, sine, arena)
        if not ctx._compiled_replay:
            selected = compiled_sdpa_loss_scale(scale, contract='compiled_tt_split_root_scale')
            result = torch.ops.tt.scaled_dot_product_attention(q, k, value, None, True, selected)
            ctx.save_for_backward(q, k, value, *position)
            self.sdk_forward_calls += 1
            return result
        # Preserve literal BF16 positioning -> FP32 root and BF16 expansion
        # BEFORE root. The dQ key stays the distinct compact FP32 operand.
        qs, ks = self._retire(q.float() * self.root_scale, k.float() * self.root_scale)
        operands = self._score_operands(qs, k, value)
        p = self.forward_plan
        out, maximum, inverse = self._retire(*build_fp32_probability_forward(p)(*operands,
            self._buffer('pv', p.vector_shape), self._buffer('maximum', p.statistics_shape),
            self._buffer('inverse', p.statistics_shape)))
        ctx.save_for_backward(qs, ks, k, value, maximum, inverse, *position)
        self.generation += 1
        ctx.compact_streamed_generation = self.generation
        self.pending = ctx
        self.replay_forward_calls += 1
        return out.reshape(self.geometry.vector_shape).bfloat16()

    @torch.no_grad()
    def backward(self, ctx, gradient):
        if (self.pending is not ctx or getattr(ctx, 'compact_streamed_generation', None) != self.generation
                or not getattr(ctx, '_compiled_replay', False) or ctx._position_mode != self.layer.position_mode
                or gradient.shape != self.geometry.vector_shape or gradient.dtype != torch.bfloat16
                or gradient.device != self.layer.device):
            raise ValueError('streamed split-root backward needs its current compact checkpoint')
        qs, ks, key, value, maximum, inverse, *position = ctx.saved_tensors
        p, g = self.forward_plan, self.geometry
        shapes = (g.vector_shape, (1, self.group_plan.kv_heads, g.tokens, g.dimension),
            (1, self.group_plan.kv_heads, g.tokens, g.dimension),
            (1, self.group_plan.kv_heads, g.tokens, g.dimension), p.statistics_shape, p.statistics_shape)
        types = (torch.float32, torch.float32, torch.bfloat16, torch.bfloat16, torch.float32, torch.float32)
        if any(tuple(t.shape) != shape or t.dtype != dtype or t.device != self.layer.device
                for t, shape, dtype in zip((qs, ks, key, value, maximum, inverse), shapes, types, strict=True)):
            raise ValueError('streamed split-root checkpoint changed its actual precision/ownership')
        operands = self._score_operands(qs, key, value)
        dy, = self._retire(gradient.float().reshape(p.vector_shape))
        common = (*operands, dy, maximum, inverse)
        correction, dq, dk, dv = self._retire(*build_streamed_fp32_backward_sequence(
            self.backward_plans['row_correction'], self.key_plan, self.backward_plans['dkdv'])(
            *common, ks.reshape(self.key_plan.original_key_shape),
            self._buffer('correction', p.statistics_shape), self._buffer('dq', p.vector_shape),
            self._buffer('dk', p.vector_shape), self._buffer('dv', p.vector_shape)))
        self.sequence_backward_calls += 1
        dq, dk, dv = self._retire((dq * self.root_scale).bfloat16(), (dk * self.root_scale).bfloat16(), dv.bfloat16())
        if self.group_plan.group > 1:
            reduce = build_bounded_gqa_reduce(self.group_plan)
            dk, dv = self._retire(reduce(dk, self._buffer('dk_group', self.group_plan.output_shape, torch.bfloat16)),
                reduce(dv, self._buffer('dv_group', self.group_plan.output_shape, torch.bfloat16)))
        dq = dq.reshape(g.vector_shape)
        dk = dk.reshape(1, self.group_plan.kv_heads, g.tokens, g.dimension)
        dv = dv.reshape(1, self.group_plan.kv_heads, g.tokens, g.dimension)
        if ctx._position_mode != 'none':
            from ..kernels.tt_lang_inverse_rope_backward import build_tt_lang_inverse_rope_backward
            cosine, sine, arena = position
            packed = build_tt_lang_inverse_rope_backward(sequence_length=g.tokens, query_heads=g.heads,
                kv_heads=self.group_plan.kv_heads, head_dim=g.dimension)(
                dq.reshape(g.heads * g.tokens, g.dimension),
                dk.reshape(self.group_plan.kv_heads * g.tokens, g.dimension),
                cosine.reshape(g.tokens, g.dimension), sine.reshape(g.tokens, g.dimension), arena)
            stop = g.heads * g.tokens
            dq = packed[:stop].reshape(g.vector_shape)
            dk = packed[stop:].reshape(1, self.group_plan.kv_heads, g.tokens, g.dimension)
        self.pending = None
        ctx.saved_tensors = ()
        self.replay_backward_calls += 1
        return dq.transpose(1, 2).contiguous(), dk.transpose(1, 2).contiguous(), dv, None, None, None, None

    def _output_row_schedule_provenance(self):
        # Complete rows own their full original reduction. L1 CB storage is
        # replicated on the selected grid; these serial phases are not summed
        # or misreported as new DRAM state.
        plans = dict(forward=self.forward_plan, **self.backward_plans)
        grids = {name: getattr(plan, 'core_grid', (1, 1)) for name, plan in plans.items()}
        per_core = {name: plan.cb_bytes for name, plan in plans.items()}
        return dict(contract='independent_complete_output_rows_v1',
            core_grid_by_phase={name: list(grid) for name, grid in grids.items()},
            source_CB_bytes_per_core_by_phase=per_core,
            source_grid_CB_reserved_bytes_by_phase={name: math.prod(grids[name])*size
                for name, size in per_core.items()},
            grid_L1_reservations_replicated_NOT_DRAM=True,
            phase_reservations_are_NOT_simultaneously_live=True,
            original_ordered_reduction_per_output_row=True,
            no_split_reduction_atomics_or_new_DRAM_operands=True)

    def provenance(self):
        return dict(contract='original_streamed_split_root_two_axis_compact_replay_candidate_v1',
            owner_class=type(self).__module__ + '.' + type(self).__qualname__,
            attention_tile=[32, 32], full_probability_bytes=0, full_mask_bytes=0,
            output_row_scheduling=self._output_row_schedule_provenance(),
            backward_submission=dict(contract='unchanged_split_root_three_phase_backward_sequence_v1',
                physical_programs=3, public_custom_calls=1, calls=self.sequence_backward_calls,
                compact_program_local_tensor_tables=True, literal_CPP_CB_and_ordered_FP32_phases_unchanged=True,
                explicit_linear_correction_no_private_tensors=True),
            saved_replay='FP32_qs_ks_BF16_original_K_V_FP32_maximum_inverse_and_linear_position',
            BF16_expand_before_FP32_root=True, distinct_compact_FP32_dQ_key=True,
            BF16_per_head_root_terminal_before_one_pack_GQA=True,
            reported_primal='unchanged_SDK_compiled_split_root_scale',
            rematerialized_primal='FP32_probability_times_BF16_value_then_terminal_BF16',
            sdk_forward_calls=self.sdk_forward_calls, replay_forward_calls=self.replay_forward_calls,
            replay_backward_calls=self.replay_backward_calls, checkpoint_pending=self.pending is not None,
            backward_destinations_retired_by_existing_completed_layer_boundary=True,
            no_Cq_times_S_or_S_times_Ck_attention_workspace=True,
            numerical_model_or_whole_memory_acceptance=False)
