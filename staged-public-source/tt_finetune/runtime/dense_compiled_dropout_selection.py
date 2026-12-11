"""Explicit, fail-closed stochastic replay admission from actual semantics.

This is an opt-in numerical contract, not default dropout replacement or a
checkpoint allowlist. The environment selects an explicit qualified marker
schedule; architecture/consumer probes still determine whether it is owned.
"""
import json
import os

from .dense_compiled_dropout import (
    CompiledTTDropoutController, CompiledTTDropoutSchedule, POSTNORM_NUMERICAL_PROFILE)
from .dense_dropout import DenseDropoutController

ENVIRONMENT = 'TT_FINETUNE_DENSE_COMPILED_DROPOUT_SCHEDULE'


def requested_compiled_dropout_schedule():
    raw = os.environ.get(ENVIRONMENT)
    if raw is None:
        from native_engine.source_rng import requested_schedule
        selected = requested_schedule('single_phase')
        if selected is None:
            return None
        raw = json.dumps(selected)
    if os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY', 'auto') != 'original_tt':
        raise ValueError('compiled dropout replay requires the explicit original_tt numerical family')
    try:
        values = json.loads(raw)
    except (ValueError, TypeError) as error:
        raise ValueError('compiled dropout schedule must be an explicit JSON object') from error
    if (not isinstance(values, dict)
            or set(values) != {'root_seed','markers_before_forward','markers_per_microstep'}):
        raise ValueError('compiled dropout schedule must name exactly its root and marker geometry')
    return CompiledTTDropoutSchedule(**values)


def observe_compiled_dropout_controller(model, canonical, *, seed, schedule, sequence_buckets,
        batch_size, input_sites=(), observed_true_batch=False):
    from tt_finetune.kernels.tt_lang_threefry_uniform import validate_uniform_geometry
    from .dense_ordinary_layer import DenseOrdinaryLayer
    from .dense_post_norm_observation import DensePostNormBlockContract
    buckets = tuple(sequence_buckets)
    if (not isinstance(schedule, CompiledTTDropoutSchedule)
            or any(type(s) is not int for s in buckets)
            or type(batch_size) is not int or batch_size <= 0 or input_sites
            or not canonical.layers or not canonical.projections
            or any(type(p.logical_rank) is not int or p.logical_rank <= 0
                or p.lora_scale != 1.0 for p in canonical.projections)
            or len({p.logical_rank for p in canonical.projections}) != 1):
        raise ValueError('compiled dropout replay requires represented B1/uniform R1..128/unit-scale/S128 consumer geometry')
    if batch_size != 1:
        from .dense_batch_geometry import compiled_stochastic_prenorm_batch_candidate
        if (observed_true_batch is not True or len(buckets) != 1 or buckets[0] <= 0 or buckets[0] % 32
                or not compiled_stochastic_prenorm_batch_candidate(canonical, batch_size)):
            raise ValueError('compiled dropout true batch needs one observed tiled prenorm bucket')
    elif buckets != (128,):
        raise ValueError('compiled dropout replay requires represented B1/uniform R1..128/unit-scale/S128 consumer geometry')
    if canonical.architecture.block_norm_placement == 'sequential_pre_norm':
        from .dense_compiled_prenorm_profile import observe_compiled_prenorm_controller
        return observe_compiled_prenorm_controller(model, canonical, seed=seed, schedule=schedule,
                                                   batch_size=batch_size, sequence_length=buckets[0])
    sites,linear_bases = [],[]
    # Tiny real-consumer probes only. Drop each CPU owner before the next;
    # never retain a second host model, full reference or layer checkpoint set.
    probe_controller = DenseDropoutController(seed=seed)
    for index in range(len(canonical.layers)):
        descriptor = canonical.architecture.for_layer(index)
        if (descriptor.norm_kind != 'layer_norm' or descriptor.block_norm_placement != 'post_norm'
                or descriptor.attention_qk_norm is not None or descriptor.rope.uses_rope
                or descriptor.attention_heads != descriptor.kv_heads
                or descriptor.head_dimension % 32
                or descriptor.mlp_kind != 'ordinary' or descriptor.mlp_activation != 'relu'):
            raise ValueError('compiled dropout replay requires actual post-norm/affine/MHA/rectifier semantics')
        validate_uniform_geometry(rows=128,columns=descriptor.hidden_size,
            logical_shape=(1,128,descriptor.hidden_size))
        owner = DenseOrdinaryLayer.from_model(model,canonical,layer=index,tokens=32,device='cpu',
            cosine=None,sine=None,dropout_controller=probe_controller)
        if (not isinstance(owner.contract,DensePostNormBlockContract)
                or len(owner.contract.dropout_sites) != 2
                or owner.attention_execution_contract.algorithm != 'sdpa'
                or owner.attention_execution_contract.probability_dropout is not None
                or any(contract.sites for contract in owner.output_dropout_contracts)):
            raise ValueError('compiled dropout replay requires exactly the two observed residual consumers per layer')
        sites.extend(owner.contract.dropout_sites)
        from .dense_compiled_linear_base import observe_postnorm_linear_bases
        linear_bases.extend(observe_postnorm_linear_bases(model,canonical,layer=index,tokens=128))
        del owner
    return CompiledTTDropoutController(seed=seed,schedule=schedule,sites=tuple(sites),
        numerical_profile=POSTNORM_NUMERICAL_PROFILE,linear_bases=tuple(linear_bases))


def apply_owned_dropout(owner, value, frame, *, backward=False):
    from .dense_compiled_dropout import CompiledTTDropoutOwner
    if isinstance(owner,CompiledTTDropoutOwner):
        method = owner.apply_backward if backward else owner.apply
        return method(value,frame,logical_shape=owner.logical_shape or (1,*tuple(value.shape)))
    # Historical SplitMix/BF16-mask-div math and call order are unchanged.
    return owner.apply(value,frame)
