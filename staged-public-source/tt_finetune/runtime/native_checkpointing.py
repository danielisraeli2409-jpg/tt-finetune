"""Bind the public checkpointing request to existing Native numerical owners.

This module selects no new arithmetic, replay owner, RNG or precision policy.
The numerical compiler remains responsible for the actual replay contract.
The public flag requests that its represented checkpoint/recompute capability
be used and reported instead of installing a second HF checkpoint wrapper.
"""

from __future__ import annotations


REQUEST_CONTRACT = "native_existing_checkpoint_recompute_policy_v1"


def configure_model_checkpointing(model, config):
    """Use HF checkpointing only when HF owns training execution.

Native admission is a planning decision. The actual selected native owner
must additionally be bound by ``bind_native_checkpointing`` before training.
The original config flag is retained in the request/source identity.
"""
    requested = getattr(config, "gradient_checkpointing", False)
    if type(requested) is not bool:
        raise ValueError("gradient_checkpointing must be boolean")
    if not requested:
        return None
    admission = getattr(model, "_tt_public_resident_admission", None)
    if bool(getattr(config, "use_tt", False)) and bool(getattr(admission, "admitted", False)):
        if bool(getattr(model, "is_gradient_checkpointing", False)):
            raise ValueError(
                "Native checkpointing cannot inherit an active HF checkpoint wrapper; "
                "prepare the unwrapped model before selecting Native execution"
            )
        request = {
            "contract": REQUEST_CONTRACT,
            "requested": True,
            "framework_checkpointing": False,
            "status": "awaiting_actual_native_owner",
        }
        model._tt_native_checkpointing_request = request
        return dict(request)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return {"requested": True, "framework_checkpointing": True}


def _native_checkpoint_owner(engine):
    # Import existing typed capabilities only when a real request is bound.
    # No Torch/XLA client is created by these imports or ownership checks.
    from .dense_compiled_replay import DenseCompiledReplay
    from .dense_forward_checkpoint_lifetime import DenseForwardCheckpointLifetime
    from .streamed_compiled_replay import StreamedCompiledReplay

    lifetime = getattr(engine, "forward_checkpoint_lifetime", None)
    if lifetime is not None:
        if (getattr(engine.chain,'forward_input_lifetime',None)is not None
                or not isinstance(lifetime, DenseForwardCheckpointLifetime)
                or lifetime.engine is not engine
                or getattr(engine.chain, "forward_checkpoint_lifetime", None) is not lifetime):
            raise ValueError("Native checkpoint lifetime lost its actual engine/chain ownership")
        lifetime.validate_idle()
        from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
        return lifetime, FORWARD_INPUT_CHECKPOINT_SCHEDULE

    # The source-ordinal owner already rematerializes from completed actual
    # input/coefficient leases. It is a distinct existing numerical capability,
    # not DenseForwardCheckpointLifetime or compiled-replay substitution.
    chain=getattr(engine,'chain',None)
    ordinal=getattr(chain,'forward_input_lifetime',None)
    if ordinal is not None:
        from .dense_ordinal_checkpoint_lifetime import OrdinalForwardInputLifetime,CONTRACT
        from .dense_ordinal_partial_engine import OrdinalPartialTrainingEngine
        from .dense_ordinal_affine_engine import OrdinalAffineTrainingEngine
        if (type(engine)not in(OrdinalPartialTrainingEngine,OrdinalAffineTrainingEngine)
                or type(chain)is not engine.chain_class
                or getattr(engine,'_chain_type',None)is not type(chain)
                or type(ordinal)is not OrdinalForwardInputLifetime
                or ordinal.boundary is not chain._boundary
                or len(ordinal.layers)!=len(chain.layers)
                or any(a is not b for a,b in zip(ordinal.layers,chain.layers,strict=True))
                or getattr(engine,'_chains',{}).get(engine.selected_sequence_bucket)is not chain
                or chain.packed.canonical is not engine.packed.canonical
                or any(getattr(engine,name,None)is not None for name in(
                    'compiled_replay_owner','_streamed_compiled_replay_owner'))
                or getattr(engine,'compiled_backward_recompute',False)):
            raise ValueError('Native ordinal checkpoint lifetime lost its actual engine/chain/input ownership')
        ordinal.validate_idle()
        return ordinal,CONTRACT

    owner = getattr(engine, "compiled_replay_owner", None)
    streamed = getattr(engine, "_streamed_compiled_replay_owner", None)
    if owner is not None and streamed is not None:
        raise ValueError("Native checkpointing cannot choose between two numerical replay authorities")
    owner = streamed if streamed is not None else owner
    if (not getattr(engine, "compiled_backward_recompute", False)
            or not callable(getattr(engine, "recompute_hidden", None))):
        raise ValueError("Native checkpointing needs an existing source-typed recomputation owner")
    if isinstance(owner, StreamedCompiledReplay):
        if owner._active_engine() is not engine:
            raise ValueError("Native checkpoint replay is bound to another engine")
        owner.validate_geometry_idle()
        schedule = ("one_layer_at_reverse_backward_boundary"
                    if owner.layerwise_local_replay else "existing_compiled_checkpoint_replay")
        return owner, schedule
    if isinstance(owner, DenseCompiledReplay) and owner.engine is engine:
        return owner, "existing_compiled_checkpoint_replay"
    raise ValueError(
        "Native checkpointing capability is missing for the selected numerical owner; "
        "no HF wrapper or unqualified replay was substituted"
    )


def bind_native_checkpointing(model, executor):
    """Bind an actual idle existing owner before any training operation.

No owner, kernel, reduction order, RNG controller, parameter or optimizer
buffer is changed. Owner construction and physical admission stay with the
existing numerical/memory planner. This is not new numerical qualification.
"""
    request = getattr(model, "_tt_native_checkpointing_request", None)
    if request is None:
        return None
    if request != {
        "contract": REQUEST_CONTRACT, "requested": True,
        "framework_checkpointing": False, "status": "awaiting_actual_native_owner",
    }:
        raise ValueError("Native checkpointing request identity changed")
    record = bind_native_checkpointing_owner(model, executor.engine)
    executor.report.packing_audit["public_gradient_checkpointing"] = dict(record)
    return record


def bind_native_checkpointing_owner(model, engine):
    """Verify the actual recomputation owner for a configured Native graph."""
    if bool(getattr(model, "is_gradient_checkpointing", False)):
        raise ValueError("HF checkpointing was enabled after Native preparation")
    validate = getattr(engine, "validate_checkpoint_boundary", None)
    if not callable(validate):
        raise ValueError("Native checkpointing requires a verified idle checkpoint boundary")
    validate()
    owner, schedule = _native_checkpoint_owner(engine)
    record = {
        "contract": REQUEST_CONTRACT,
        "requested": True,
        "framework_checkpointing": False,
        "status": "bound_existing_native_owner",
        "owner": type(owner).__module__ + "." + type(owner).__qualname__,
        "checkpoint_schedule": schedule,
        "numerical_contract": getattr(engine, "numerical_contract", None),
        "source_rng_owner_unchanged": True,
        "numerical_owner_unchanged": True,
        "new_numerical_qualification": False,
        "memory_saving_measured": False,
        "scope": "actual_initial_geometry_owner; existing engine owns subsequent geometry selection",
    }
    engine.public_gradient_checkpointing_policy = dict(record)
    return record
