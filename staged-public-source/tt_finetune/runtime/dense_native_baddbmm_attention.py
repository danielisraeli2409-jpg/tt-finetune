"""Separate bounded frozen-head-bias owner; NOT public/model acceptance.

The reference is the actual QUALIFIED COMPILED baddbmm (BF16 QK, BF16
alpha multiply, BF16 bias add), not CPU fused baddbmm. Score gradients cross
BF16 BEFORE dQ/dK matmul; stored alpha is applied AFTER that BF16 matmul.
Only actual observed unrotated raw-QK, beta=1 and additive-mask consumer is
represented. No guessed slopes, model/config-name dispatch or host gradients.
"""
import torch

from .dense_baddbmm_observation import DenseBaddbmmAttentionObservation
from .dense_frozen_block_inputs import _words_sha256
from .dense_eager_attention import DenseBoundedEagerAttention
from .dense_native_eager_attention import DenseNativeBoundedEagerAttention


class DenseNativeFrozenBaddbmmAttention(DenseNativeBoundedEagerAttention):
    actual_batch_owned=False

    def __init__(self, plan, observation, *, device, destinations,
            dropout_owner=None, dropout_controller=None,physical_dimension=None,_logical_head_tiles=False,batch_size=1):
        if not isinstance(observation,DenseBaddbmmAttentionObservation):
            raise ValueError('native baddbmm needs its actual observed logical score geometry')
        if (type(batch_size) is not int or batch_size<=0 or type(observation.batch_size) is not int
                or observation.batch_size!=batch_size
                or batch_size!=1 and not self.actual_batch_owned):
            raise ValueError('native baddbmm batch requires its actual observed explicitly owned geometry')
        if (type(_logical_head_tiles) is not bool or _logical_head_tiles and (
                not self.logical_head_matmul_owned or physical_dimension is not None
                or dropout_owner is not None or dropout_controller is not None)):
            raise ValueError('logical frozen-score tiles require their explicit no-dropout batched owner')
        physical = observation.head_dimension if physical_dimension is None else physical_dimension
        if physical_dimension is not None:
            from .dense_head_geometry import DenseHeadGeometry
            geometries=tuple(DenseHeadGeometry.tiled(heads=heads,logical_dimension=observation.head_dimension)
                for heads in (observation.query_heads,observation.kv_heads))
            if type(physical_dimension) is not int or any(g.physical_dimension!=physical for g in geometries):
                raise ValueError('native baddbmm physical head storage must match actual logical geometry')
        if (not isinstance(observation, DenseBaddbmmAttentionObservation)
                or (plan.tokens, plan.query_heads, plan.kv_heads, plan.dimension) != (
                    observation.physical_tokens, observation.query_heads,
                    observation.kv_heads, physical)
                or plan.window is not None or observation.beta != 1.0
                or observation.bias.shape != (batch_size*plan.query_heads, 1, plan.tokens)
                or observation.bias.dtype != torch.bfloat16
                or not torch.isfinite(observation.bias).all()
                or _words_sha256(observation.bias) != observation.bias_sha256
                or observation.mask_contract.score_mask_operation != 'additive'
                or observation.mask_contract.mask_dtype != torch.bfloat16
                or observation.mask_contract.mask_after_phase != 0
                or observation.arithmetic.query_scale_operations
                or observation.arithmetic.score_scale_operations
                or (observation.arithmetic.probability_dropout is None) != (dropout_owner is None)
                or dropout_owner is not None and dropout_owner.site != observation.arithmetic.probability_dropout):
            raise ValueError('native baddbmm needs actual immutable beta1 raw-QK geometry and additive consumer')
        super().__init__(plan, observation.arithmetic, device=device, destinations=destinations,
            dropout_owner=dropout_owner, dropout_controller=dropout_controller,
            mask_contract=observation.mask_contract,
            **(dict(_logical_head_tiles=True) if _logical_head_tiles else {}))
        self.observation = observation
        self.stored_alpha = float(torch.tensor(observation.alpha, dtype=torch.bfloat16))
        if not 0 < self.stored_alpha < float('inf'):
            raise ValueError('native baddbmm alpha must remain finite positive in actual BF16 scalar storage')
        # O(heads*S) actual frozen values, once. NEVER cache S*S scores/masks.
        from .segmented_resident_engine import stream_initialized_input
        self.bias, = self._retire(stream_initialized_input('dense.attention.bias', observation.bias.detach(), self.device))

    def _probabilities(self, q, k, start):
        raise ValueError('frozen baddbmm score requires its actual semantic head index')

    def _head_probabilities(self, q, k, start, *, head):
        if type(head) is not int or not 0 <= head < self.plan.query_heads:
            raise ValueError('frozen baddbmm score requires its actual semantic head index')
        raw = self._matmul(q, k, role='qk', transpose_b=True)
        # Bare BF16 compiler operations are deliberate. FP32-promoted add and
        # CPU fused epilogue differ from the original qualified operator.
        scaled, = self._retire(raw*self.observation.alpha)
        biased, = self._retire(scaled+self.bias[head])
        allowed = DenseBoundedEagerAttention._allowed(self, start, len(q))
        mask = torch.zeros(tuple(biased.shape), dtype=self.observation.mask_contract.mask_dtype).masked_fill(
            ~allowed, self.plan.mask_fill).to(self.device)
        scores, = self._retire(biased+mask)
        probability = scores.to(self.contract.softmax_input_dtype).softmax(-1)
        return self._retire(probability, probability.to(self.contract.probability_dtype))

    def _score_gradient(self, do, v, softmax, probability, start, *, head=None,
            frame=None, query=None, key=None):
        dp = self._matmul(do, v, role='dp', transpose_b=True)
        dp = self._drop_probability(dp, head, start, frame).to(self.contract.softmax_output_dtype)
        ds = torch.ops.aten._softmax_backward_data.default(dp, softmax, -1,
            self.contract.softmax_input_dtype).to(self.contract.score_output_dtype)
        # Additive mask/bias derivative is identity, NOT Boolean zero overwrite.
        # Consume dP/softmax before dropout scratch is reused in recomputation.
        ds, = self._retire(ds)
        return ds

    def _matmul(self, lhs, rhs, *, role, transpose_a=False, transpose_b=False):
        value = super()._matmul(lhs, rhs, role=role,
            transpose_a=transpose_a, transpose_b=transpose_b)
        if role in ('dq', 'dk'):
            from tt_finetune.kernels.tt_lang_bf16_scalar_boundary import build_bf16_scalar_boundary
            owner = build_bf16_scalar_boundary(rows=value.shape[0], columns=value.shape[1],
                operations=(('mul', self.stored_alpha),))
            value, = self._retire(owner(value, self.destinations.buffer(
                'baddbmm.post_matmul.'+role, tuple(value.shape), value.dtype)))
        return value

    def provenance(self):
        return dict(contract='bounded_native_frozen_baddbmm_v1',
            observed_consumer=self.observation.provenance(), block_tokens=self.plan.block_tokens,
            score_scratch_elements=self.plan.score_scratch_elements, stored_alpha=self.stored_alpha,
            logical_head_dimension=self.observation.head_dimension,physical_head_dimension=self.plan.dimension,
            arithmetic_reference='qualified_compiled_baddbmm_not_cpu_fused',
            native_qualified=self.native_qualified, public_accepted=False)
