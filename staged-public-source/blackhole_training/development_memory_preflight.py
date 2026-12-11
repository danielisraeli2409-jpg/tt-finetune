"""Development-only preflight. Production tt-finetune MUST NOT import this.

Require actual allocator availability from the selected leased device. A
predicted excess is a development exclusion, never a model/support/device-OOM
classification. No hardware is accessed and no geometry/precision is changed.
"""
from decimal import Decimal,InvalidOperation
import os

DEFAULT_DEVELOPMENT_BUDGET_GIB=31
ENV='TT_FINETUNE_DEVELOPMENT_MEMORY_BUDGET_GIB'
GIB=1<<30


def _budget_bytes(value):
    if isinstance(value,bool):raise ValueError('development budget must be positive GiB')
    try:amount=Decimal(str(value))
    except InvalidOperation as error:raise ValueError('development budget must be positive GiB') from error
    if not amount.is_finite() or amount<=0:raise ValueError('development budget must be positive GiB')
    result=int(amount*GIB)
    if result<=0:raise ValueError('development budget must contain at least one byte')
    return result


def development_memory_preflight(estimated_peak_bytes,*,allocator_observation,budget_gib=None):
    if type(estimated_peak_bytes) is not int or estimated_peak_bytes<=0:
        raise ValueError('development estimate must be positive integer bytes')
    if not isinstance(allocator_observation,dict):
        raise ValueError('development preflight needs actual selected-device allocator telemetry')
    capacity=allocator_observation.get('total_bytes');available=allocator_observation.get('available_bytes')
    if (type(capacity) is not int or capacity<=0 or type(available) is not int
            or not 0<=available<=capacity or not allocator_observation.get('device_identity')):
        raise ValueError('development preflight requires actual capacity, availability and device identity')
    configured=os.environ.get(ENV) if budget_gib is None else budget_gib
    explicit=configured is not None
    requested=_budget_bytes(configured if explicit else DEFAULT_DEVELOPMENT_BUDGET_GIB)
    if explicit and requested>available:
        raise ValueError('configured development budget exceeds actual available allocator capacity')
    selected=min(requested,available)
    return dict(status='DEVELOPMENT_MEMORY_PREFLIGHT_PASS' if estimated_peak_bytes<=selected else 'DEVELOPMENT_MEMORY_EXCLUSION',
        applies_to='development_harness_only',estimated_peak_bytes=estimated_peak_bytes,
        configured_budget_bytes=requested,effective_budget_bytes=selected,
        observed_allocator_capacity_bytes=capacity,observed_available_bytes=available,
        selected_device_identity=allocator_observation['device_identity'],explicit_budget=explicit,
        unsupported_semantics=False,proven_hardware_OOM=False,
        numerical_or_physical_fit_acceptance=False,geometry_and_precision_unchanged=True)
