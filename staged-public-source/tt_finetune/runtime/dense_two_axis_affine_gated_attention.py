"""Bounded storage for the distinct affine/gated/subtile TT contract.

Both reported AND recomputed decoder outputs remain the actual SDK BF16
output. The separate FP32 probability adjoint is recomputed from compact
statistics by the existing fixed32x32 core. Do not substitute its FP32 P@V
output for the SDK output, or move the BF16 adjoint root past partial RoPE.
Legacy low-level owners and qualified Original TT numerical contracts remain
separate; construction is not a numerical or physical-allocation acceptance.
"""
import math
import os

import torch

from .dense_affine_gated_replay import DenseAffineGatedAttention
from .dense_head_attention import DenseLogicalHeadAttention
from .dense_position import FullWidthPartialRope
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_fp32_probability import (
    PHASES, build_fp32_probability_forward, build_fp32_probability_backward)
from ..kernels.tt_lang_two_axis_head_parallel_fp32 import (
    HeadParallelFP32ForwardPlan,HeadParallelFP32BackwardPlan)

POLICY_ENV = 'TT_FINETUNE_AFFINE_GATED_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY = 'two_axis_native_loop_candidate'


def configured_affine_gated_memory_policy():
    policy = os.environ.get(POLICY_ENV, 'legacy')
    if policy not in ('legacy', CANDIDATE_POLICY):
        raise ValueError('unknown affine gated attention memory policy')
    return policy


def affine_gated_sequence_matches(buckets, *, policy=None, batch_size=1):
    if type(batch_size) is not int or batch_size < 1:
        return False
    buckets = tuple(buckets)
    if policy is None:
        policy = configured_affine_gated_memory_policy()
    if policy == 'legacy':
        return batch_size == 1 and buckets == (128,)
    if policy != CANDIDATE_POLICY:
        raise ValueError('unknown affine gated attention memory policy')
    # One actual bucket first; switching/batching are separate capabilities.
    return (len(buckets) == 1 and type(buckets[0]) is int
        and 128 <= buckets[0] < 2**31 and buckets[0] % 32 == 0)


class DenseTwoAxisAffineGatedAttention(DenseAffineGatedAttention):
    fixed_attention_tile_tokens = 32

    def __init__(self, **kwargs):
        # The old constructor allocates full P/mask. Retain ONLY its unchanged
        # sequence-linear BF16 transport and actual partial-position owners.
        DenseLogicalHeadAttention.__init__(self, **kwargs)
        qg, kg = self.query_geometry, self.kv_geometry
        contract = kwargs.get('execution_contract')
        if (self.device.type != 'xla' or contract is None or contract.algorithm != 'sdpa'
                or qg.heads != kg.heads or qg.logical_dimension != kg.logical_dimension
                or qg.logical_dimension not in (64, 80) or self.query_scale_operations
                or self.scale != qg.attention_scale or self.query_position is None or self.key_position is None
                or any(type(p.rope) is not FullWidthPartialRope
                    or not 0 < p.rope.rotary_dimension < 32 or p.rope.rotary_dimension % 2
                    for p in (self.query_position, self.key_position))):
            raise ValueError('compact affine gated replay needs actual BF16 partial-position causal MHA semantics')
        contract.requires_streamed_sdpa()
        self.root_scale = math.sqrt(self.scale)
        self.loss_forward_scale = self.scale
        self.loss_forward_contract = 'distinct_sdk_BF16_subtile_causal_forward'
        self.replay_position_contract = 'distinct_BF16_subtile_heads_before_FP32_SDPA'
        self.geometry = TwoAxisEagerPlan(1, qg.heads, self.tokens, qg.physical_dimension)
        self.native_forward_plan = HeadParallelFP32ForwardPlan(self.geometry, 'additive')
        self.native_backward_plans = {phase: HeadParallelFP32BackwardPlan(self.geometry, phase, 'additive')
            for phase in PHASES}
        self.pending = None
        self.generation = self.forward_calls = self.backward_calls = 0
        self.reported_forward_calls = self.rematerialization_calls = 0

    @property
    def tensors(self):
        return DenseLogicalHeadAttention.tensors.fget(self)

    def rebind(self, mapping):
        # Enclosing layer rebinds context.saved_tensors ONCE, not here again.
        DenseLogicalHeadAttention.rebind(self, mapping)

    def boundary_scratch_names(self):
        from .dense_affine_gated_attention_memory import AffineGatedAttentionWorkspace
        return tuple(AffineGatedAttentionWorkspace(self.geometry, self.query_geometry.logical_dimension).destination_specs())

    def _retire(self, *values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values), allow_materialized_aliases=True)

    def _buffer(self, name):
        statistics = name in ('maximum', 'inverse', 'row_correction')
        if name not in ('forward', 'maximum', 'inverse', 'row_correction', 'dq', 'dk', 'dv'):
            raise ValueError('compact affine gated has no full probability/mask destination')
        shape = self.native_forward_plan.statistics_shape if statistics else self.native_forward_plan.vector_shape
        return self.destinations.buffer('two_axis_affine_gated.'+name, shape, torch.float32)

    def _validate_projection(self, query, key, value, scale):
        qg, kg = self.query_geometry, self.kv_geometry
        batch,sequence=getattr(self,'batch_size',1),getattr(self,'sequence_length',self.tokens)
        if (query.shape != (batch, sequence, qg.heads, qg.logical_dimension)
                or key.shape != (batch, sequence, kg.heads, kg.logical_dimension)
                or value.shape != (batch, kg.heads, sequence, kg.logical_dimension) or scale != self.scale
                or any(t.dtype != torch.bfloat16 or t.device != self.device for t in (query, key, value))):
            raise ValueError('compact affine gated changed the actual BF16 QKV ABI')

    def _positioned(self, query, key, value):
        qg, kg = self.query_geometry, self.kv_geometry
        q = self.query_position.forward(query.reshape(self.tokens, qg.logical_columns), name='q')
        k = self.key_position.forward(key.reshape(self.tokens, kg.logical_columns), name='k')
        v = self._heads(value.transpose(1, 2).reshape(self.tokens, kg.logical_columns), self.kv_transport, 'v')
        return q, k, v

    def _sdk_forward(self, q, k, v):
        import tt_torch.custom_ops
        return torch.ops.tt.scaled_dot_product_attention(q, k, v, None, True, self.loss_forward_scale)

    def _output(self, result, name):
        qg = self.query_geometry
        logical = self._matrix(result, self.query_transport, name)
        return logical.reshape(1, self.tokens, qg.heads, qg.logical_dimension).transpose(1, 2)

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        self._validate_projection(query, key, value, scale)
        training = getattr(context, 'training', None)
        replay = getattr(self, '_original_replay_phase', False)
        if type(training) is not bool or type(replay) is not bool:
            raise ValueError('compact affine gated requires explicit reported/recomputation context')
        if self.pending is not None:
            raise RuntimeError('consume current affine gated checkpoint before workspace reuse')
        if replay:
            return self.forward_replay(context, query, key, value, scale)
        if training:
            raise ValueError('compact affine gated training requires its qualified enclosing replay')
        q, k, v = self._positioned(query, key, value)
        result = self._sdk_forward(q, k, v)
        context.saved_tensors = ()
        self.forward_calls += 1
        self.reported_forward_calls += 1
        return self._output(result, 'output')

    @torch.no_grad()
    def forward_replay(self, context, query, key, value, scale):
        self._validate_projection(query, key, value, scale)
        if (getattr(self, '_original_replay_phase', False) is not True
                or getattr(context, 'training', None) is not True or self.pending is not None):
            raise RuntimeError('compact affine gated recomputation requires its idle replay lease')
        q, k, v = self._positioned(query, key, value)
        # Preserve the OLD BF16 position then FP32 root-scaled Q/K spelling.
        qs, ks = q.float()*self.root_scale, k.float()*self.root_scale
        result = self._sdk_forward(q, k, v)
        p = self.native_forward_plan
        unused_pv, mx, iv = build_fp32_probability_forward(p)(qs.reshape(p.vector_shape), ks.reshape(p.vector_shape),
            v.float().reshape(p.vector_shape), self._buffer('forward'), self._buffer('maximum'), self._buffer('inverse'))
        qs, ks, v, unused_pv, mx, iv, result = self._retire(qs, ks, v, unused_pv, mx, iv, result)
        self.generation += 1
        context.two_axis_affine_gated_generation = self.generation
        context.save_for_backward(qs, ks, v, mx, iv)
        self.pending = context
        self.forward_calls += 1
        self.rematerialization_calls += 1
        # The native P@V is deliberately NOT the decoder projection input.
        return self._output(result, 'replay_output')

    @torch.no_grad()
    def backward(self, context, gradient):
        g, p = self.geometry, self.native_forward_plan
        qg, kg = self.query_geometry, self.kv_geometry
        batch,sequence=getattr(self,'batch_size',1),getattr(self,'sequence_length',self.tokens)
        if (self.pending is not context or getattr(context, 'two_axis_affine_gated_generation', None) != self.generation
                or len(context.saved_tensors) != 5
                or gradient.shape != (batch, qg.heads, sequence, qg.logical_dimension)
                or gradient.dtype != torch.bfloat16 or gradient.device != self.device):
            raise ValueError('compact affine gated backward lost its current checkpoint/gradient')
        qs, ks, v, mx, iv = context.saved_tensors
        if (any(t.shape != g.vector_shape or t.dtype != dtype or t.device != self.device
                for t, dtype in zip((qs, ks, v), (torch.float32, torch.float32, torch.bfloat16), strict=True))
                or any(t.shape != p.statistics_shape or t.dtype != torch.float32 or t.device != self.device for t in (mx, iv))):
            raise ValueError('compact affine gated checkpoint changed actual precision/geometry')
        do = self._heads(gradient.transpose(1, 2).reshape(self.tokens, qg.logical_columns), self.query_transport, 'do')
        common = (qs.reshape(p.vector_shape), ks.reshape(p.vector_shape), v.float().reshape(p.vector_shape),
            do.float().reshape(p.vector_shape), mx, iv)
        correction, = self._retire(build_fp32_probability_backward(self.native_backward_plans['row_correction'])(
            *common, self._buffer('row_correction')))
        dq, = self._retire(build_fp32_probability_backward(self.native_backward_plans['dq'])(
            *common, correction, self._buffer('dq')))
        dk, dv = self._retire(*build_fp32_probability_backward(self.native_backward_plans['dkdv'])(
            *common, correction, self._buffer('dk'), self._buffer('dv')))
        # Original resident adjoint PACKS to BF16 before inverse partial RoPE.
        # Moving this cast after position would change the accepted contract.
        dq = (dq.reshape(g.vector_shape)*self.root_scale).bfloat16()
        dk = (dk.reshape(g.vector_shape)*self.root_scale).bfloat16()
        qm = self.query_position.backward(dq, name='dq')
        km = self.key_position.backward(dk, name='dk')
        vm = self._matrix(dv.reshape(g.vector_shape).bfloat16(), self.kv_transport, 'dv')
        result = (qm.reshape(batch, sequence, qg.heads, qg.logical_dimension),
            km.reshape(batch, sequence, kg.heads, kg.logical_dimension),
            vm.reshape(batch, sequence, kg.heads, kg.logical_dimension).transpose(1, 2))
        self.pending = None
        context.saved_tensors = ()
        self.backward_calls += 1
        return result

    def provenance(self):
        from .dense_affine_gated_attention_memory import AffineGatedAttentionWorkspace
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            configured_memory_policy=CANDIDATE_POLICY, attention_tile=[32, 32],
            physical_attention_core_grid=list(self.native_forward_plan.core_grid),
            whole_independent_heads_NOT_split_reductions=True,
            physical_sequence=self.tokens, query_heads=self.query_geometry.heads, kv_heads=self.kv_geometry.heads,
            logical_head_dimension=self.query_geometry.logical_dimension, physical_head_dimension=self.geometry.dimension,
            rotary_dimension=self.query_position.rope.rotary_dimension, score_scale=self.scale, root_scale=self.root_scale,
            reported_forward_contract=self.loss_forward_contract, replay_position_contract=self.replay_position_contract,
            replay_projection_input_contract='actual_SDK_BF16_output_NOT_reconstructed_PV',
            saved_forward_contract='FP32_root_scaled_QK_BF16_V_compact_FP32_max_inverse',
            backward_owner='existing_two_axis_FP32_probability_core_then_root_scale_BF16_before_partial_position',
            full_probability_bytes=0, full_mask_bytes=0, compiler_private_score_bytes=0,
            forward_calls=self.forward_calls, reported_forward_calls=self.reported_forward_calls,
            rematerialization_calls=self.rematerialization_calls, backward_calls=self.backward_calls,
            generation=self.generation, checkpoint_live=self.pending is not None,
            saved_tensor_count=0 if self.pending is None else len(self.pending.saved_tensors),
            native_descriptor_identity=dict(forward=self.native_forward_plan.identity(),
                **{phase: plan.identity() for phase, plan in self.native_backward_plans.items()}),
            source_CB_bytes=dict(forward=self.native_forward_plan.cb_bytes,
                **{phase: plan.cb_bytes for phase, plan in self.native_backward_plans.items()}),
            owned_workspace=AffineGatedAttentionWorkspace(self.geometry, self.query_geometry.logical_dimension).provenance(),
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            physical_complete_peak='UNKNOWN', numerical_or_lifecycle_accepted=False,
            construction_NOT_accuracy_or_executed_binary_proof=True)
