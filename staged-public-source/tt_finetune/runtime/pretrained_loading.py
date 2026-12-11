"""Fail closed on newly initialized pretrained parameters, without tensor reads.

HF loading diagnostics are parameter-loading evidence, not complete checkpoint
word-integrity or architecture/accuracy qualification. Tied aliases may supply
the same parameter; unused checkpoint tensors and missing nonparameter entries
are retained explicitly, never mistaken for newly initialized model parameters.
"""
from __future__ import annotations

from .hf_import_compatibility import load_causal_model_with_import_guards


def pretrained_loading_report(model, loading_info):
    """Check the actual returned model's parameter identities and HF diagnostics."""
    if not isinstance(loading_info, dict):
        raise RuntimeError("PRETRAINED_LOADING_UNVERIFIED: missing HF loading diagnostics")
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if field not in loading_info or not isinstance(loading_info[field], (list, tuple)):
            raise RuntimeError("PRETRAINED_LOADING_UNVERIFIED: invalid " + field)
    if loading_info["mismatched_keys"] or loading_info["error_msgs"]:
        raise RuntimeError("PRETRAINED_LOADING_REJECTED: mismatched checkpoint tensors or loader errors")
    missing = set(loading_info["missing_keys"])
    unexpected = loading_info["unexpected_keys"]
    if any(not isinstance(name, str) for name in (*missing, *unexpected)):
        raise RuntimeError("PRETRAINED_LOADING_UNVERIFIED: non-string loading keys")
    parameters = dict(model.named_parameters(remove_duplicate=False))
    aliases = {}
    for name, parameter in parameters.items():
        aliases.setdefault(id(parameter), []).append(name)
    absent, supplied_aliases = [], {}
    for name in sorted(missing & parameters.keys()):
        supplied = sorted(set(aliases[id(parameters[name])]) - missing)
        if supplied:
            supplied_aliases[name] = supplied
        else:
            absent.append(name)
    if absent:
        raise RuntimeError(
            "PRETRAINED_PARAMETERS_MISSING: refusing newly initialized pretrained "
            "parameters; verify checkpoint class, pinned custom code and weights: "
            + ", ".join(absent)
        )
    return dict(
        contract="hf-pretrained-parameter-loading-info-v1",
        actual_model_class=type(model).__name__,
        unique_parameter_count=len(aliases),
        parameter_name_count=len(parameters),
        reported_missing_parameter_keys=[],
        missing_parameter_aliases_supplied=supplied_aliases,
        reported_missing_nonparameter_keys=sorted(missing - parameters.keys()),
        unexpected_checkpoint_keys=list(unexpected),
        mismatched_keys=[],
        loader_errors=[],
        reported_parameter_loading_complete=True,
        full_checkpoint_word_integrity_or_accuracy_NOT_proven_by_metadata=True,
    )


def load_pretrained_causal_model(loader, *args, **kwargs):
    """Preserve loader math/RNG/arguments; request and validate its real report."""
    if "output_loading_info" in kwargs and kwargs["output_loading_info"] is not True:
        raise ValueError("Pretrained loading requires output_loading_info=True")
    kwargs["output_loading_info"] = True
    result = load_causal_model_with_import_guards(loader, *args, **kwargs)
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError("PRETRAINED_LOADING_UNVERIFIED: loader did not return model and diagnostics")
    model, info = result
    model._tt_pretrained_loading = pretrained_loading_report(model, info)
    return model
