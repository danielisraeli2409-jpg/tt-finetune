"""Instance-local, cache-free caller ABI compatibility for trusted pinned code.

No class/checkpoint dispatch, model source edits or tensor arithmetic. Actual
forward-source consumers and signatures select missing metadata/call adapters.
Cached decoding, unknown caller protocols and mathematical compatibility are not
provided. Numeric model bodies and all existing modern paths remain unchanged.
"""
from __future__ import annotations

import ast
from functools import lru_cache, wraps
import hashlib
import inspect
import textwrap
from types import MethodType


@lru_cache(maxsize=256)
def _source(function):
    try:
        source = textwrap.dedent(inspect.getsource(function))
        return ast.parse(source), hashlib.sha256(source.encode()).hexdigest()
    except (OSError, TypeError, SyntaxError):
        return None, None


def _forward(module):
    return inspect.unwrap(getattr(module.forward, "__func__", module.forward))


def _reads_metadata(module):
    tree, digest = _source(_forward(module))
    consumed = tree is not None and any(isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name) and node.value.id == "self"
        and node.attr == "_attn_implementation" for node in ast.walk(tree))
    return consumed, digest


def _modern_call(parent, slot):
    tree, digest = _source(_forward(parent))
    if tree is None:
        return False, digest
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == slot
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"]
    return bool(calls) and all({"past_key_values", "cache_position", "use_cache"}
        <= {keyword.arg for keyword in node.keywords} for node in calls), digest


def _calls_original_eager_attention(module):
    tree, _ = _source(_forward(module))
    return tree is not None and any(isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
        and node.func.attr in {"_attn", "_upcast_and_reordered_attn"}
        for node in ast.walk(tree))


def _cache_free_adapter(original):
    @wraps(original)
    def forward(self, *args, **kwargs):
        # Old callers retain the exact old function/argument behavior.
        if "past_key_values" not in kwargs and "cache_position" not in kwargs:
            return original(self, *args, **kwargs)
        use_cache = kwargs.get("use_cache")
        if use_cache is not False and use_cache is not None:
            raise NotImplementedError("LEGACY_TRAINING_ABI: cached decoding is not supported")
        if kwargs.get("past_key_values") is not None or kwargs.get("layer_past") is not None:
            raise NotImplementedError("LEGACY_TRAINING_ABI: nonempty cache is not supported")
        # No-cache sequence scheduling indices are not an input to the old
        # function. Do not read/cast/recompute them or any mathematical tensor.
        kwargs.pop("past_key_values", None)
        kwargs.pop("cache_position", None)
        kwargs["layer_past"] = None
        return original(self, *args, **kwargs)
    return forward


def install_legacy_training_call_compatibility(model, *, enabled, explicit_attention_backend):
    if type(enabled) is not bool:
        raise ValueError("Legacy training ABI compatibility requires an explicit boolean")
    report = dict(contract="trusted-pinned-cache-free-caller-abi-v1", enabled=enabled,
        metadata_initialized=[], call_adapters=[], tensor_arithmetic_changed=False,
        pinned_model_source_changed=False, cached_decoding_supported=False,
        model_or_numerical_acceptance_NOT_granted=True)
    if not enabled:
        return report
    previous = getattr(model, "_tt_legacy_training_compatibility", None)
    if previous is not None:
        for module, adapter in model._tt_legacy_training_compatibility_owners:
            if module.forward is not adapter:
                raise RuntimeError("Legacy training ABI forward ownership changed")
        return previous
    modules = dict(model.named_modules())
    metadata, candidates = [], []
    for path, module in modules.items():
        if hasattr(module, "config") and not hasattr(module, "_attn_implementation"):
            consumed, digest = _reads_metadata(module)
            if consumed:
                metadata.append((path, module, digest))
        if not path:
            continue
        parameters = inspect.signature(module.forward).parameters
        if ("layer_past" not in parameters or "past_key_values" in parameters
                or "cache_position" in parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())):
            continue
        parent_path, _, slot = path.rpartition(".")
        caller, digest = _modern_call(modules[parent_path], slot)
        if caller:
            original = module.forward
            if not isinstance(original, MethodType) or original.__self__ is not module:
                raise NotImplementedError("LEGACY_TRAINING_ABI: unrepresented instance callable ownership")
            _, body_digest = _source(_forward(module))
            if body_digest is None:
                raise NotImplementedError("LEGACY_TRAINING_ABI: uninspectable legacy numerical body")
            candidates.append((path, module, digest, body_digest, original.__func__))
    automatic_eager = {}
    for path, module, _ in metadata:
        # A modern inherited parent may advertise SDPA while its pinned child
        # implements the old eager attention body. Select the child's actual
        # execution contract from the same caller/body ABI used above.
        originals = [child_path for child_path, child, *_ in candidates
            if (not path or child_path.startswith(path + "."))
            and _calls_original_eager_attention(child)]
        selected = getattr(module.config, "_attn_implementation", None)
        if explicit_attention_backend is None and originals:
            selected = "eager"
            automatic_eager[path] = originals
        if explicit_attention_backend not in (None, "eager") or selected != "eager":
            raise NotImplementedError("LEGACY_TRAINING_ABI: missing attention metadata requires explicit eager backend")
    owners = []
    for path, module, digest in metadata:
        if path in automatic_eager:
            module.config._attn_implementation = "eager"
        module._attn_implementation = "eager"
        report["metadata_initialized"].append(dict(path=path,
            attribute="_attn_implementation", value="eager", consuming_forward_sha256=digest,
            automatic_original_eager_attention_children=automatic_eager.get(path, [])))
    for path, module, digest, body_digest, original in candidates:
        # Use the existing isolated-module rebasing protocol. Closing over a
        # bound original method would silently call the live object's children
        # instead of the isolated probe's replaced/tagged projection owners.
        module.forward = MethodType(_cache_free_adapter(original), module)
        owners.append((module, module.forward))
        report["call_adapters"].append(dict(path=path, caller_forward_sha256=digest,
            unchanged_legacy_forward_sha256=body_digest, empty_cache_alias="past_key_values=None -> layer_past=None",
            no_cache_scheduling_cache_position_consumed_by_legacy_body=False))
    model._tt_legacy_training_compatibility = report
    model._tt_legacy_training_compatibility_owners = owners
    return report
