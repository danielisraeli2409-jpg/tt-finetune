"""Explicit cached split-half + post-position key phases + bounded eager owner.

Experimental component only. Qualified split-half math and bounded eager
matmuls are reused unchanged; no query-for-key algebraic substitution.
The typed contract cannot silently enter the old unrotated/Flash bridge.
"""
from dataclasses import dataclass, replace
import math
import struct

import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_cached_split_position_observation import CachedSplitPositionObservation
from .dense_eager_layer_attention import DenseEagerLayerAttention
from .dense_position import FullWidthPartialRope
from .dense_query_scaling import apply_bf16_query_phases

COMPILED_BF16_KEY_LITERAL = 'compiled_tt_wrapped_bf16_key_multiply_literal_v1'
COMPILED_CACHED_ALIGNED_POSITION = 'compiled_tt_cached_bf16_key_literal_aligned_partial_position_v2'
COMPILED_CACHED_AFFINE_NORM = 'compiled_tt_cached_bf16_key_aligned_position_affine_norm_v3'
COMPILED_CACHED_AFFINE_REPLAY = 'compiled_tt_cached_affine_fp32_silu_checkpoint_replay_v4'
COMPILED_CACHED_AFFINE_ARRIVALS = 'compiled_tt_cached_affine_fp32_silu_shared_arrivals_v5'
COMPILED_CACHED_REPLAY_CONTRACTS = (COMPILED_CACHED_AFFINE_REPLAY, COMPILED_CACHED_AFFINE_ARRIVALS)
COMPILED_CACHED_PRECISION_CONTRACTS = (COMPILED_BF16_KEY_LITERAL, COMPILED_CACHED_ALIGNED_POSITION,
    COMPILED_CACHED_AFFINE_NORM, *COMPILED_CACHED_REPLAY_CONTRACTS)


@dataclass(frozen=True)
class CachedSplitAttentionContract(DenseAttentionExecutionContract):
    key_scale_operations: tuple[tuple[str, float], ...] = ()
    key_scalar_precision: str | None = None

    def requires_bounded_eager(self):
        super().requires_bounded_eager()
        if any(o not in ('mul','div') or isinstance(s,bool) or not isinstance(s,(int,float))
                or not math.isfinite(s) or s <= 0 for o,s in self.key_scale_operations):
            raise ValueError('cached key phases require observed typed positive scalar operations')
        # Preserve the exact same scalar encoding/validation as the existing
        # BF16 query primitive, while retaining the distinct operand identity.
        validator = DenseAttentionExecutionContract('sdpa', tuple(s if o == 'mul' else 1/s
            for o, s in self.key_scale_operations), 1., torch.bfloat16, None, None,
            query_scale_operations=self.key_scale_operations)
        validator._require_bf16_query_phases()
        if self.key_scalar_precision not in (None, *COMPILED_CACHED_PRECISION_CONTRACTS):
            raise ValueError('unknown cached key scalar precision contract')
        if self.key_scalar_precision is not None:
            if (self.query_scale_operations or not self.key_scale_operations
                    or any(op != 'mul' for op, _ in self.key_scale_operations)):
                raise ValueError('compiled BF16 key literals require observed multiply-only key phases')
            effective = self.effective_key_scale_operations()
            validator = replace(validator, query_scale_operations=effective,
                query_scale_phases=tuple(scale for _, scale in effective))
            validator._require_bf16_query_phases()
            if self.key_scalar_precision in (COMPILED_CACHED_ALIGNED_POSITION, COMPILED_CACHED_AFFINE_NORM,
                    *COMPILED_CACHED_REPLAY_CONTRACTS):
                self.position_forward_contract()
        if (not self.position_provenance or self.score_operand_dtype != torch.bfloat16
                or self.score_scale != 1. or self.score_scale_operations
                or self.softmax_input_dtype != torch.float32 or self.softmax_output_dtype != torch.float32):
            raise ValueError('cached attention requires actual post-position BF16 score and FP32 softmax boundaries')

    def requires_streamed_sdpa(self):
        raise ValueError('cached key/position contract requires its explicit eager owner, not Flash')

    def requires_default_flash(self, head_dimension):
        self.requires_streamed_sdpa()

    def uses_existing_implicit_owner(self, head_dimension):
        return False

    def effective_key_scale_operations(self):
        if self.key_scalar_precision is None:
            return self.key_scale_operations
        if self.key_scalar_precision not in COMPILED_CACHED_PRECISION_CONTRACTS:
            raise ValueError('unknown cached key scalar precision contract')
        # The compiled-TT wrapped BF16 tensor literal is rounded BEFORE mul.
        # This is scalar configuration only, never a host read of live tensors.
        return tuple((op, float(torch.tensor(scale, dtype=torch.float32).bfloat16().float()))
            for op, scale in self.key_scale_operations)

    def key_scalar_identity(self):
        if self.key_scalar_precision is None:
            return None
        effective = self.effective_key_scale_operations()
        identity = dict(contract=self.key_scalar_precision, literal_dtype='torch.bfloat16',
            output_dtype='torch.bfloat16', observed_operations=self.key_scale_operations,
            effective_operations=effective,
            effective_FP32_scalar_bits=tuple((op, struct.unpack('<I', struct.pack('<f', scale))[0])
                for op, scale in effective), selection_NOT_numerical_acceptance=True)
        if self.key_scalar_precision in (COMPILED_CACHED_ALIGNED_POSITION, COMPILED_CACHED_AFFINE_NORM,
                *COMPILED_CACHED_REPLAY_CONTRACTS):
            position = dict(self.position_provenance)
            identity['position_forward'] = dict(contract=self.position_forward_contract(),
                logical_head_dimension=position['head_dimension'],
                physical_head_dimension=position['head_dimension'],
                rotary_dimension=position['rotary_dimension'], physical_sequence=position['observed_tokens'],
                source='existing_aligned_partial_split_owner', backward='unchanged_partial_split_adjoint',
                numerical_accepted=False, lifecycle_accepted=False)
        if self.key_scalar_precision in (COMPILED_CACHED_AFFINE_NORM, *COMPILED_CACHED_REPLAY_CONTRACTS):
            identity['affine_normalization'] = dict(
                contract='existing_compiled_affine_variance_mean_adjoint_v1',
                decoder='caller_BF16_shared_affine_norm', final='caller_BF16_before_bias_free_BF16_head',
                projection_attention_activation_clip_optimizer='unchanged_existing_owners',
                numerical_accepted=False, lifecycle_accepted=False)
        if self.key_scalar_precision in COMPILED_CACHED_REPLAY_CONTRACTS:
            identity['backward_checkpoint_replay'] = dict(
                contract='cached_shared_affine_fused_up_first_fp32_silu_replay_v1',
                reported='unchanged_builtin_BF16_SiLU_with_distinct_residual_destinations',
                replay='FP32_sigmoid_multiply_BF16_cast_then_BF16_product',
                attention='unchanged_cached_eager', optimizer_authorities=1,
                numerical_accepted=False, lifecycle_accepted=False)
        if self.key_scalar_precision == COMPILED_CACHED_AFFINE_ARRIVALS:
            identity['shared_norm_input_arrivals'] = dict(
                contract='observed_PEFT_shared_fused_input_four_BF16_arrivals_v1',
                arrivals=(('gate_up', 'adapter'), ('gate_up', 'base'), ('qkv', 'adapter'), ('qkv', 'base')),
                no_pregrouped_two_projection_dX=True, existing_projection_accumulation_owners=True,
                numerical_accepted=False, lifecycle_accepted=False)
        return identity

    def position_forward_contract(self):
        if self.key_scalar_precision not in (COMPILED_CACHED_ALIGNED_POSITION, COMPILED_CACHED_AFFINE_NORM,
                *COMPILED_CACHED_REPLAY_CONTRACTS):
            return None
        selected = _observed_aligned_position_contract(self)
        if selected is None:
            raise ValueError('compiled cached aligned position requires actual tiled strict-partial unpadded geometry')
        return selected

    def provenance(self):
        return dict(super().provenance(), key_scale_operations=self.key_scale_operations,
            scalar_placement='after_observed_cached_split_position', native_cached_attention_accepted=False,
            **(dict(key_scalar_precision=self.key_scalar_identity()) if self.key_scalar_precision is not None else {}))


def select_cached_key_scalar_precision(contracts_by_bucket, *, requested_family, device):
    """Explicit compiled-TT literal policy from COMPLETE actual physical callers.

    Default/AUTO/legacy/CPU, other attention classes and unrepresented scalar
    operations retain their established FP32-phase owner and identity.
    """
    if requested_family != 'original_tt' or torch.device(device).type != 'xla' or not contracts_by_bucket:
        return None
    for tokens, contracts in contracts_by_bucket.items():
        if type(tokens) is not int or tokens <= 0 or tokens % 32 or not contracts:
            return None
        for contract in contracts:
            if (type(contract) is not CachedSplitAttentionContract
                    or contract.query_scale_operations or not contract.key_scale_operations
                    or any(op != 'mul' for op, _ in contract.key_scale_operations)
                    or dict(contract.position_provenance).get('observed_tokens') != tokens):
                return None
            replace(contract, key_scalar_precision=COMPILED_BF16_KEY_LITERAL).requires_bounded_eager()
    return COMPILED_BF16_KEY_LITERAL


def _observed_aligned_position_contract(contract):
    from .dense_aligned_partial_position import aligned_partial_split_contract
    position = dict(contract.position_provenance)
    if position.get('contract') != 'actual_cached_split_half_position_ids_token_major_einsum_v1':
        return None
    width = position.get('head_dimension')
    return aligned_partial_split_contract(logical_dimension=width, physical_dimension=width,
        rotary_dimension=position.get('rotary_dimension'))


def select_cached_attention_precision(contracts_by_bucket, *, requested_family, device):
    """Versioned numerical spelling, NOT model-family or accuracy admission.

    Preserve v1 exactly for subtile/full-prefix consumers. Only actual tiled,
    strict-partial, unpadded cached helpers reuse the previously qualified
    literal-prefix owner; no SDK loss-forward or attention-kernel substitution.
    """
    literal = select_cached_key_scalar_precision(contracts_by_bucket,
        requested_family=requested_family, device=device)
    if literal is None:
        return None
    if not all(_observed_aligned_position_contract(contract) is not None
            for contracts in contracts_by_bucket.values() for contract in contracts):
        return literal
    for contracts in contracts_by_bucket.values():
        for contract in contracts:
            replace(contract, key_scalar_precision=COMPILED_CACHED_ALIGNED_POSITION).requires_bounded_eager()
    return COMPILED_CACHED_ALIGNED_POSITION


def cached_key_scalar_identity(contracts_by_bucket, *, precision):
    if precision not in COMPILED_CACHED_PRECISION_CONTRACTS:
        raise ValueError('unknown cached key scalar precision contract')
    return dict(contract=precision, per_physical_bucket={tokens:[
        replace(contract, key_scalar_precision=precision).key_scalar_identity() for contract in contracts]
        for tokens, contracts in contracts_by_bucket.items()},
        source='actual_cached_BF16_multiply_key_consumer', numerical_accepted=False, lifecycle_accepted=False)


def observed_cached_split_attention_contract(attention, *, position, projection_attribute,
        hidden_dimension, probe_attention_mask=None):
    """Actual tiny BF16 score/mask/softmax/PV consumer, not native permission."""
    from .dense_cached_split_position_observation import _call, _validate, _score_contract_words
    if not isinstance(position, CachedSplitPositionObservation):
        raise ValueError('cached attention needs its actual typed position authority')
    width = (position.query_heads+2*position.kv_heads)*position.head_dimension
    values = torch.linspace(-2.25, 2.25, 2*width).reshape(1, 2, width).bfloat16()
    lineage, score = _call(attention, values, projection_attribute, {}, hidden_dimension,
        position.rotary_dimension, probe_attention_mask=probe_attention_mask)
    if (not _validate(position.fused_layout, values, lineage, score, position.rotary_dimension)
            or tuple(lineage.query_operations) != position.query_scale_operations
            or tuple(lineage.key_operations) != position.key_scale_operations
            or lineage.calls[0]['attributes'] != position.source_attributes
            or score.score_dtype != torch.bfloat16 or score.probability.dtype != torch.bfloat16
            or lineage.soft != [(torch.float32, torch.float32)]
            or not _score_contract_words(lineage, score, probe_attention_mask)):
        raise ValueError('actual cached attention score/phase/mask/PV boundary changed across probes')
    contract = CachedSplitAttentionContract('eager', tuple(s if o == 'mul' else 1/s
        for o, s in position.query_scale_operations), 1., torch.bfloat16, torch.bfloat16, torch.bfloat16,
        query_scale_operations=position.query_scale_operations,
        softmax_input_dtype=torch.float32, softmax_output_dtype=torch.float32,
        position_provenance=tuple(position.provenance().items()), key_scale_operations=position.key_scale_operations)
    contract.requires_bounded_eager()
    return contract


class DenseCachedSplitEagerAttention(DenseEagerLayerAttention):
    def __init__(self, *, position, contract, mask_contract, tokens, device, destinations,
            dropout_controller=None):
        if (not isinstance(position, CachedSplitPositionObservation) or position.observed_tokens != tokens
                or not isinstance(contract, CachedSplitAttentionContract)
                or dict(contract.position_provenance) != position.provenance()
                or contract.query_scale_operations != position.query_scale_operations
                or contract.key_scale_operations != position.key_scale_operations
                or position.head_dimension % 32):
            raise ValueError('cached eager owner needs actual per-bucket position/key authority and tiled geometry')
        super().__init__(query_heads=position.query_heads, kv_heads=position.kv_heads,
            dimension=position.head_dimension, tokens=tokens, contract=contract,
            mask_contract=mask_contract, device=device, destinations=destinations,
            dropout_controller=dropout_controller, owns_key_phases=True)
        self.position_contract = position
        cosine, sine = position.tables(tokens)
        if contract.position_forward_contract() is None:
            self.position = FullWidthPartialRope(cosine, sine, head_dimension=position.head_dimension,
                device=device, destinations=destinations)
        else:
            from .dense_aligned_partial_position import DenseAlignedPartialSplitRope
            self.position = DenseAlignedPartialSplitRope(cosine, sine,
                contract=contract.position_forward_contract(), head_dimension=position.head_dimension,
                logical_head_dimension=position.head_dimension, device=device, destinations=destinations)

    @property
    def tensors(self):
        return self.position.tensors

    def rebind(self, mapping):
        self.position.rebind(mapping)

    def _phases(self, value, role, backward=False):
        operations = (self.contract.query_scale_operations if role == 'query'
            else self.contract.effective_key_scale_operations())
        # The scalar owner tiles [S,H*D], not [H,S*D]. H may be2 or otherwise
        # untiled; actual physical S is the row authority in BOTH directions.
        return apply_bf16_query_phases(value.transpose(1,2), operations, device=self.device,
            destinations=self.destinations, backward=backward, operand_role=role).transpose(1,2)

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        p = self.plan
        if (query.shape != (1, p.tokens, p.query_heads, p.dimension)
                or key.shape != (1, p.tokens, p.kv_heads, p.dimension)
                or value.shape != (1, p.kv_heads, p.tokens, p.dimension) or scale != self.contract.score_scale
                or any(v.dtype != torch.bfloat16 or v.device != self.device for v in (query, key, value))):
            raise ValueError('cached eager inputs differ from actual BF16 projection geometry')
        q = self._phases(self.position.forward(query.transpose(1, 2), name='query'), 'query')
        k = self._phases(self.position.forward(key.transpose(1, 2), name='key'), 'key')
        if self.device.type == 'xla':
            q, k, value = self.owner._retire(q, k, value)
        return self.owner.forward(context, q, k, value, training=getattr(context, 'training', True))

    @torch.no_grad()
    def backward(self, context, gradient):
        if self.device.type == 'xla':
            gradient, = self.owner._retire(gradient)
        dq, dk, dv = self.owner.backward(context, gradient)
        dq, dk = self._phases(dq, 'query', True), self._phases(dk, 'key', True)
        return (self.position.backward(dq, name='query').transpose(1, 2),
            self.position.backward(dk, name='key').transpose(1, 2), dv)
