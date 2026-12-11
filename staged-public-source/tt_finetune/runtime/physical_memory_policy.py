"""Allocator-driven public training; estimates select storage, not acceptance.

Explicit low-level diagnostic contracts retain their own estimate checks
outside the public scope. Development preflight budgets belong to the test
harness: this module imports no harness and defines no development limit.
No scope permits a failed physical allocation or unrepresented semantics.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps

_PUBLIC = ContextVar('tt_finetune_allocator_driven_public_training',default=None)
_PHASE = ContextVar('tt_finetune_device_allocation_phase',default='UNKNOWN')
PARALLEL_AFFINE_STORAGE = 'parallel_affine_source_storage'


def _positive_bytes(value):
    return type(value) is int and value>0


def allocator_driven_public_training():
    return _PUBLIC.get() is not None


def public_physical_memory_report():
    state=_PUBLIC.get()
    if state is None:return None
    return dict(contract='public_allocator_driven_training_memory_v1',
        estimated_memory_is_hard_admission_gate=False,
        physical_capacity_authority='actual_device_allocator',
        development_memory_limit_applies=False,
        current_allocation_phase=_PHASE.get(),
        allocator_observation=deepcopy(state['allocator_observation']),
        **({'allocator_planning_domain': state['allocator_planning_domain']}
           if 'allocator_planning_domain' in state else {}),
        estimated_resource_scheduling_and_numerical_owners_still_required=True,
        automatic_R_B_S_dtype_or_model_reduction_allowed=False)


@contextmanager
def allocator_driven_training_scope():
    """One request scope across preflight, lazy buckets and actual execution."""
    existing=_PUBLIC.get()
    if existing is not None:
        yield public_physical_memory_report()
        return
    token=_PUBLIC.set(dict(allocator_observation=None))
    try:yield public_physical_memory_report()
    finally:_PUBLIC.reset(token)


def allocator_driven_training(function):
    """Public entry points must establish policy in each executing process."""
    @wraps(function)
    def invoke(*args,**kwargs):
        with allocator_driven_training_scope(),device_allocation_phase(function.__qualname__):
            return function(*args,**kwargs)
    return invoke


def set_device_allocation_phase(phase):
    if not isinstance(phase,str) or not phase:raise ValueError('allocation phase must be a nonempty string')
    _PHASE.set(phase)


def bind_allocator_observation(observation, *, planning_domain=None):
    """Attach actual runtime telemetry without turning it into an estimate cap.

    Unknown telemetry is allowed for public execution. Development preflight
    must obtain its own sufficient actual-capacity observation before skipping
    a run. Never substitute a guessed device capacity here.
    """
    state=_PUBLIC.get()
    if state is None:raise RuntimeError('allocator telemetry requires its public request scope')
    if not isinstance(observation,dict):raise ValueError('allocator telemetry must be an observed mapping')
    result=deepcopy(observation)
    for key in ('total_bytes','available_bytes','bank_count','largest_free_block_bytes'):
        if key in result and (type(result[key]) is not int or result[key]<0):
            raise ValueError('allocator telemetry has invalid physical metadata: '+key)
    if result.get('bank_count',1)<=0:raise ValueError('allocator bank count must be positive')
    if ('total_bytes' in result and 'available_bytes' in result
            and result['available_bytes']>result['total_bytes']):
        raise ValueError('allocator availability exceeds its observed capacity')
    state['allocator_observation']=result
    if planning_domain is None:
        state.pop('allocator_planning_domain', None)
    else:
        state['allocator_planning_domain'] = planning_domain


def memory_contract_valid(estimated_bytes,planning_target_bytes,*,legacy_upper_bound=None):
    """Preserve positive/type/identity checks; omit predicted public rejection.

    The target remains metadata for scheduling and provenance. A public estimate
    may exceed either that target or observed physical capacity; actual
    allocation is the acceptance authority. No actual allocator is overridden.
    """
    if not (_positive_bytes(estimated_bytes) and _positive_bytes(planning_target_bytes)):
        return False
    if legacy_upper_bound is not None and not _positive_bytes(legacy_upper_bound):
        return False
    if allocator_driven_public_training():return True
    return (estimated_bytes<=planning_target_bytes
        and (legacy_upper_bound is None or planning_target_bytes<=legacy_upper_bound))


def estimated_memory_rejected(estimated_bytes,planning_target_bytes):
    """For estimate-only rejection sites, never for storage-selection branches."""
    if not (_positive_bytes(estimated_bytes) and _positive_bytes(planning_target_bytes)):
        raise ValueError('physical memory estimate and planning target must be positive integer bytes')
    return not allocator_driven_public_training() and estimated_bytes>planning_target_bytes


def planning_capacity_bytes(fallback_bytes, *, planning_domain=None):
    """Use known actual availability for storage heuristics, never admission."""
    if not _positive_bytes(fallback_bytes):raise ValueError('planning fallback must be positive integer bytes')
    state=_PUBLIC.get()
    observation=None if state is None else state['allocator_observation']
    if (observation is not None and observation.get('available_bytes', 0) > 0
            and state.get('allocator_planning_domain') in (None, planning_domain)):
        return observation['available_bytes']
    return fallback_bytes


def device_oom_details(error,*,phase=None):
    """Require a real TT-Metal allocation-boundary signature, not an estimate.

    Generic MemoryError/INTERNAL13/compiler failure cannot establish device
    OOM. A parent may call this on this request's appended runtime log when
    PJRT omitted the allocator message from its exception.
    """
    from ..memory import parse_tt_oom_boundary
    boundary=parse_tt_oom_boundary(str(error))
    if boundary is None:return None
    return device_oom_details_from_boundary(boundary,phase=phase)


def device_oom_details_from_boundary(boundary,*,phase=None):
    if not isinstance(boundary,dict) or boundary.get('contract')!='tt_metal_failed_allocation_boundary_v1':
        raise ValueError('allocation details require a parsed actual TT-Metal boundary')
    execution_phase=_PHASE.get() if phase is None else phase
    if not isinstance(execution_phase,str) or not execution_phase:
        raise ValueError('allocation failure phase must be explicit or UNKNOWN')
    return dict(kind='DEVICE_ALLOCATION_OOM',execution_phase=execution_phase,
        requested_bytes_as_reported=boundary['request'],request_size_scope='as_reported_by_allocator',
        bank_size_bytes=boundary['bank_size'],allocated_bytes_per_bank=boundary['allocated'],
        available_bytes_per_bank=boundary['free'],largest_free_block_bytes_per_bank=boundary['largest'],
        allocator_boundary=boundary,public_training_policy=public_physical_memory_report(),
        genuine_allocation_failure_NOT_estimated_exclusion=True)


@contextmanager
def device_allocation_phase(phase):
    """Tag exceptions without retry, fallback, step publication or device reset."""
    if not isinstance(phase,str) or not phase:raise ValueError('allocation phase must be a nonempty string')
    token=_PHASE.set(phase)
    try:
        yield
    except Exception as error:
        from ..errors import TTOutOfMemoryError
        if isinstance(error,TTOutOfMemoryError) and hasattr(error,'allocation_details'):
            raise
        details=device_oom_details(error)
        if details is None:raise
        message=(f"Actual device allocation OOM during {details['execution_phase']}: requested "
            f"{details['requested_bytes_as_reported']} bytes as reported; per bank "
            f"available={details['available_bytes_per_bank']}, "
            f"largest_free_block={details['largest_free_block_bytes_per_bank']}. "
            "This step did not complete; preserve the previous valid checkpoint. "
            f"Allocator detail: {error}")
        failure=TTOutOfMemoryError(message);failure.allocation_details=details
        raise failure from error
    finally:_PHASE.reset(token)
