"""Preserve native operation semantics in XLA's executable-cache identity."""

from functools import wraps
import hashlib
import json

_IDENTITIES = {}


def _identity_operand(value, semantics):
    import torch_xla.core.xla_builder as xb
    shape = xb.tensor_shape(value)
    key = (semantics, json.dumps(shape.shape, sort_keys=True, separators=(",", ":")))
    if key not in _IDENTITIES:
        if len(_IDENTITIES) >= 512:
            _IDENTITIES.pop(next(iter(_IDENTITIES)))
        name = "tt_native_identity_" + hashlib.sha256(repr(key).encode()).hexdigest()
        computation = xb.create_computation(name, lambda x: x, [shape])
        _IDENTITIES[key] = xb.xla_computation_as_func(computation, name=name)
    return _IDENTITIES[key]([value])[0]


def with_native_semantic_identity(original, mark_input=_identity_operand):
    @wraps(original)
    def call(args, call_target, output_shapes, output_dtypes,
             has_side_effect=False, backend_config="", api_version=0,
             frontend_attributes=None):
        if call_target == "tt.tt_lang_op":
            from .native_used_owner_census import observe_source_custom_call
            observe_source_custom_call(args, frontend_attributes)
        if call_target in ("tt.tt_lang_op", "tt.weight_dtype_override"):
            # This XLA build hashes neither frontend_attributes nor opaque
            # backend_config. A named identity computation on the first input
            # gives its graph a semantic identity; lowering inlines the exact
            # identity without arithmetic, layout changes or device programs.
            # Storage overrides are numerical contracts too. This same XLA
            # build otherwise reuses BF8 executables for BF4 despite correct
            # StableHLO attributes (actual Source 14277). Preserve the old
            # TT-Lang identity document byte-for-byte on its existing path.
            semantic_version = ("tt_finetune_native_identity" if call_target == "tt.tt_lang_op"
                                else "tt_finetune_frozen_storage_identity")
            semantics = json.dumps({
                semantic_version: 1,
                "frontend_attributes": frontend_attributes or {},
                "backend_config": backend_config,
                "has_side_effect": has_side_effect,
                "api_version": api_version,
            }, sort_keys=True, separators=(",", ":"))
            args = [mark_input(args[0], semantics), *args[1:]]
        return original(args, call_target, output_shapes, output_dtypes,
                        has_side_effect, backend_config, api_version,
                        frontend_attributes)
    call._tt_finetune_semantic_identity = True
    return call


def install_native_semantic_identity():
    from torch_xla.experimental import stablehlo_custom_call
    current = stablehlo_custom_call.stablehlo_custom_call
    if not getattr(current, "_tt_finetune_semantic_identity", False):
        stablehlo_custom_call.stablehlo_custom_call = with_native_semantic_identity(current)
