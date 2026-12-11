"""Explicit per-head transport for the compiled BF16-score/PV owner.

Logical D80 uses physical D96. True batches may also use identity transport
for aligned heads. The original aligned B1 constructor remains independent.
"""
import torch
from .dense_head_attention import DenseLogicalHeadAttention
from .dense_compiled_bf16_attention import DenseCompiledBF16Attention, _finite_causal_mask

CONTRACT = 'compiled_tt_logical80_physical96_BF16_score_FP32_softmax_BF16_PV_v1'


class DenseCompiledPaddedBF16Attention(DenseCompiledBF16Attention):
    def __init__(self, *, batch_size=1, rematerialize_probabilities=False, **kwargs):
        DenseLogicalHeadAttention.__init__(self, **kwargs)
        self._set_probability_checkpoint_policy(rematerialize_probabilities)
        qg, kg = self.query_geometry, self.kv_geometry
        padded = qg.logical_dimension == 80 and qg.physical_dimension == 96
        aligned_batch = batch_size != 1 and qg.logical_dimension == qg.physical_dimension
        if (type(batch_size) is not int or batch_size <= 0 or self.tokens % 32
                or (batch_size == 1 and self.tokens != 128)
                or self.device.type != 'xla' or self.scale != 1.
                or qg.heads != kg.heads or qg.logical_dimension != kg.logical_dimension
                or qg.physical_dimension != kg.physical_dimension or not (padded or aligned_batch)
                or self.query_position is not None or self.key_position is not None
                or self.statistics_precision != 'sdk' or kwargs.get('execution_contract') is None
                or self.aligned_partial_split_contract is not None):
            raise ValueError('compiled BF16 attention needs tiled true-batch or logical80/physical96 MHA with no position and scale one')
        if batch_size != 1:
            from .dense_head_geometry import DenseHeadTransport
            from tt_finetune.kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan

            self.plan = ExplicitScaleSDPAPlan(batch_size, qg.heads, kg.heads, self.tokens,
                qg.physical_dimension, self.scale)
            self.query_transport = DenseHeadTransport(qg, tokens=self.rows,
                device=self.device, destinations=self.destinations)
            self.kv_transport = DenseHeadTransport(kg, tokens=self.rows,
                device=self.device, destinations=self.destinations)
        from .segmented_resident_engine import stream_initialized_input

        self.causal_mask = stream_initialized_input(
            "compiled_bf16_attention.causal_mask", _finite_causal_mask(self.tokens), self.device)

    @property
    def batch_size(self):
        return self.plan.batch

    @property
    def rows(self):
        return self.batch_size * self.tokens

    def _heads(self, matrix, transport, name):
        geometry = transport.geometry
        return transport.pad(matrix, name=name).reshape(
            self.batch_size, self.tokens, geometry.heads, geometry.physical_dimension).transpose(1, 2)

    def _matrix(self, heads, transport, name):
        geometry = transport.geometry
        expected = (self.batch_size, geometry.heads, self.tokens, geometry.physical_dimension)
        if heads.shape != expected or heads.device != self.device or heads.dtype != torch.bfloat16:
            raise ValueError('padded BF16 attention result differs from its actual physical head geometry')
        return transport.unpad(heads.transpose(1, 2).reshape(self.rows, geometry.physical_columns), name=name)

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        qg = self.query_geometry
        if (query.shape != (self.batch_size, self.tokens, qg.heads, qg.logical_dimension) or key.shape != query.shape
                or value.shape != (self.batch_size, qg.heads, self.tokens, qg.logical_dimension) or scale != self.scale
                or any(t.device != self.device or t.dtype != torch.bfloat16 for t in (query, key, value))):
            raise ValueError('padded BF16 attention differs from its actual logical projection ABI')
        qm = self.query_scale(query.reshape(self.rows, qg.logical_columns))
        q = self._heads(qm, self.query_transport, 'compiled_q')
        k = self._heads(key.reshape(self.rows, qg.logical_columns), self.kv_transport, 'compiled_k')
        v = self._heads(value.transpose(1, 2).reshape(self.rows, qg.logical_columns), self.kv_transport, 'compiled_v')
        q, k, v = self._retire(q, k, v)
        probability, rounded = self._probabilities(q, k)
        output = self._matmul(rounded, v, role='pv')
        self._save_checkpoint(context, q, k, v, probability, rounded)
        logical = self._matrix(output, self.query_transport, 'compiled_output')
        return logical.reshape(self.batch_size, self.tokens, qg.heads, qg.logical_dimension).transpose(1, 2)

    @torch.no_grad()
    def backward(self, context, gradient):
        qg = self.query_geometry
        if (gradient.shape != (self.batch_size, qg.heads, self.tokens, qg.logical_dimension)
                or gradient.device != self.device or gradient.dtype != torch.bfloat16):
            raise ValueError('padded BF16 attention backward lost its physical checkpoint/logical adjoint')
        q, k, v, probability, rounded = self._restore_checkpoint(context)
        do = self._heads(gradient.transpose(1, 2).reshape(self.rows, qg.logical_columns), self.query_transport, 'compiled_do')
        do, = self._retire(do)
        dv = self._matmul(rounded, do, role='dv', transpose_a=True)
        dp = self._matmul(do, v, role='dp', transpose_b=True)
        ds = torch.ops.aten._softmax_backward_data.default(dp.float(), probability, -1, torch.float32).bfloat16()
        ds, = self._retire(ds*1.)
        dq = self._matmul(ds, k, role='dq')
        dk = self._matmul(q, ds, role='dk', transpose_a=True).transpose(-1, -2)
        dq, dk, dv = self._retire(dq, dk, dv)
        qm = self._matrix(dq, self.query_transport, 'compiled_dq')
        km = self._matrix(dk, self.kv_transport, 'compiled_dk')
        vm = self._matrix(dv, self.kv_transport, 'compiled_dv')
        shape = (self.batch_size, self.tokens, qg.heads, qg.logical_dimension)
        return (self.query_scale(qm, backward=True).reshape(shape),
            km.reshape(shape), vm.reshape(shape).transpose(1, 2))

    def provenance(self):
        value = super().provenance()
        geometry = self.query_geometry
        value["physical_head_dimension"] = geometry.physical_dimension
        if geometry.logical_dimension != geometry.physical_dimension:
            value.update(contract=CONTRACT, padding_is_word_transport_NOT_scale_or_mathematical_channels=True,
                aligned_and_SDK_split_root_contracts_NOT_replaced=True)
        value['probability_checkpoint_bytes'] *= self.batch_size
        return value
