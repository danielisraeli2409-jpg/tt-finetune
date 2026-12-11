"""Scoped mandatory two-axis selection for public-native worker execution.

Select existing numerical owners, never a replacement numerical family. The
scope includes model admission and later lazy bucket construction. Original TT
framework execution and explicit low-level diagnostics retain their contracts.
Selection provenance is NOT numerical, capacity or whole-engine acceptance.
"""
from .physical_memory_policy import (allocator_driven_training_scope)
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import os
from types import MappingProxyType


TWO_AXIS_POLICY = 'two_axis_native_loop_candidate'
_EXISTING_OWNER_POLICY_ENVIRONMENTS = (
    'TT_FINETUNE_COMPILED_EAGER_MEMORY_POLICY',
    'TT_FINETUNE_COMPILED_BF16_MEMORY_POLICY',
    'TT_FINETUNE_COMPILED_PARALLEL_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_COMPILED_RESIDENT_REPLAY_MEMORY_POLICY',
    'TT_FINETUNE_SAFE_STREAMED_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_COMPILED_FROZEN_SCORE_MEMORY_POLICY',
    'TT_FINETUNE_COMPILED_MODULE_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_RAW_COMPILED_GQA_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_TYPED_LOGICAL_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_SOFTCAP_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_PHASED_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_STREAMED_COMPILED_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_AFFINE_GATED_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_SCALED_RMS_ATTENTION_MEMORY_POLICY',
    'TT_FINETUNE_CENTERED_REPLAY_ATTENTION_MEMORY_POLICY',
)
ORDINAL_POLICY_ENVIRONMENT = 'TT_FINETUNE_ORDINAL_ATTENTION_MEMORY_POLICY'
# Numerical input contracts remain distinct: the original ordinal MT input
# owner is NOT the phased ThreeFry owner despite sharing bounded32x32 scratch.
OWNER_POLICY_DEFAULTS = MappingProxyType({
    **dict.fromkeys(_EXISTING_OWNER_POLICY_ENVIRONMENTS, TWO_AXIS_POLICY),
    ORDINAL_POLICY_ENVIRONMENT: 'two_axis_ordinal_candidate',
})
OWNER_POLICY_ENVIRONMENTS = tuple(OWNER_POLICY_DEFAULTS)
_ACTIVE = ContextVar('tt_finetune_public_attention_memory_policy', default=None)
_NATIVE_STRATEGIES = frozenset((
    'native_grouped', 'native_resident_mlp', 'native_resident_mlp_attention',
    'native_scalable_projection',
))


def public_native_attention_requested(config, *, peft_execution_strategy='framework_safe'):
    return bool(getattr(config, 'use_tt', False)) and (
        getattr(config, 'lora_backend', 'auto') == 'native_experimental'
        or peft_execution_strategy in _NATIVE_STRATEGIES)


def public_attention_memory_report():
    return deepcopy(_ACTIVE.get())


@contextmanager
def public_native_attention_memory_scope(config, *, peft_execution_strategy='framework_safe'):
    if not public_native_attention_requested(config, peft_execution_strategy=peft_execution_strategy):
        yield None
        return
    previous = {name: os.environ.get(name) for name in OWNER_POLICY_ENVIRONMENTS}
    conflicts = [name for name, value in previous.items() if value not in (None, OWNER_POLICY_DEFAULTS[name])]
    if conflicts:
        raise ValueError('public native training requires two-axis attention; remove legacy/query-only '
            'memory-policy overrides for: ' + ', '.join(conflicts))
    defaulted = [name for name, value in previous.items() if value is None]
    report = dict(contract='public_native_two_axis_selection_v1',
        scope='whole_worker_including_admission_and_lazy_physical_buckets',
        owner_policies=dict(OWNER_POLICY_DEFAULTS),
        defaulted_owner_policies=defaulted,
        original_framework_reference_and_low_level_diagnostics_unchanged=True,
        numerical_family_or_precision_NOT_changed=True,
        selection_NOT_blanket_numerical_capacity_or_whole_engine_acceptance=True,
        unrepresented_legacy_eager_contract='EXPLICIT_CAPABILITY_GAP_NO_QUERY_ONLY_FALLBACK',
        actual_complete_physical_peak='UNKNOWN')
    token = _ACTIVE.set(report)
    try:
        for name in defaulted:
            os.environ[name] = OWNER_POLICY_DEFAULTS[name]
        from .public_training_memory_policy import public_training_memory_scope
        with public_training_memory_scope(checkpointing_requested=getattr(config,'gradient_checkpointing',False)),allocator_driven_training_scope():
            yield deepcopy(report)
    finally:
        for name in defaulted:
            os.environ.pop(name, None)
        _ACTIVE.reset(token)


def scoped_public_native_attention(function):
    @wraps(function)
    def invoke(config, *args, **kwargs):
        with public_native_attention_memory_scope(config,
                peft_execution_strategy=kwargs.get('peft_execution_strategy', 'framework_safe')):
            return function(config, *args, **kwargs)
    return invoke


def require_two_axis_attention_owner(owner):
    """Fail before constructing a legacy query-only native eager owner."""
    if _ACTIVE.get() is None:
        return
    tile = getattr(type(owner), 'fixed_attention_tile_tokens', None)
    if type(tile) is not int or tile <= 0 or tile % 32:
        raise NotImplementedError('public native two-axis attention capability gap: '
            + type(owner).__module__ + '.' + type(owner).__qualname__
            + ' still uses legacy query-only attention; no silent fallback is permitted')
