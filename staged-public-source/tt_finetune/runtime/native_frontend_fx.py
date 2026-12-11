"""Actual TT Python-frontend FX regions during discarded Source preparation.

The flag is never passed to raw XLA/PJRT. Existing literal kernel/numerical
owners are untouched. Eligible source-typed functional optimizer graphs can
enter the original TT backend and its original registered fusion passes; their
captured modules then execute in the same Native program, not on the HOST.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib

_ACTIVE=ContextVar('native_source_frontend_fx',default=None)
FRONTEND=dict(tt_legacy_compile=True,tt_use_aot_autograd=False,
    tt_enable_torch_fx_fusion_pass=True,enable_const_eval=False,tt_lazy_execution=True)


@contextmanager
def source_fx_scope(enabled):
    receipt=dict(requested=enabled,eligible_source_fx_graphs_observed=0,
        tt_frontend_backend_invocations=0,frontend_options=(dict(FRONTEND)if enabled else None),
        fusion_replacement_count=None,fusion_replacement_count_status='NOT_REPORTED_BY_SDK',
        raw_PJRT_frontend_flag_injection=False,
        immutable_literal_numerical_frontends_unchanged=True,graphs=[])
    token=_ACTIVE.set(receipt)
    try:yield receipt
    finally:
        receipt['status']=('DISABLED'if not enabled else'ACTUAL_TT_FRONTEND_FX_GRAPH_OBSERVED'
            if receipt['eligible_source_fx_graphs_observed']else'NO_ELIGIBLE_FRONTEND_GRAPH_USED_BY_SELECTED_OWNER')
        _ACTIVE.reset(token)


def receipt():return _ACTIVE.get()


def source_step(owner,values,gradient,step,learning_rate,*,compiler=None,backend_lookup=None):
    """The original scheduled expression; only explicit FX requests compile it."""
    from .scheduled_adamw_math import scheduled_adamw_parameter_step
    active=receipt()
    if active is None or not active['requested']:
        scheduled_adamw_parameter_step(values[0],gradient,values[1],values[2],step,learning_rate,**owner.hyperparameters)
        return values,step
    import torch
    if compiler is None and values[0].device.type!='xla':
        # CPU components can test the literal equation, but are never called
        # an observed TT frontend or treated as a Native numerical oracle.
        scheduled_adamw_parameter_step(values[0],gradient,values[1],values[2],step,learning_rate,**owner.hyperparameters)
        return values,step
    from .native_source_exact_fx_adamw import source_exact_fx_step
    return source_exact_fx_step(owner,values,gradient,step,learning_rate,compiler=compiler,backend_lookup=backend_lookup)
