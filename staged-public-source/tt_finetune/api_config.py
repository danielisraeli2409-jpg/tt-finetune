"""Strict CPU-only configuration parsing shared by Python, YAML and CLI."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Mapping
from dataclasses import asdict, fields, replace
from functools import wraps


def public_base_dtype(value):
    """Normalize the BF16 base-model contract of this distribution.

    This is deliberately unrelated to adapter, gradient, optimizer or promoted
    activation dtypes, which retain their source-defined FP32 operations.
    """
    precision = str(value).lower().removeprefix("torch.")
    if precision not in {"bfloat16", "bf16"}:
        raise ValueError("This version supports BF16 base models only; dtype must be bfloat16 or bf16")
    return "bfloat16"


def public_memory_mode(value):
    """Memory strategies must preserve the BF16 frozen-weight contract."""
    if value not in {"auto", "bf16"}:
        raise ValueError("This version supports memory_mode auto or bf16 only")
    return value


class APICompatibilityWarning(DeprecationWarning):
    """An accepted historical spelling has a canonical replacement."""


def deprecated(message):
    warnings.warn(message, APICompatibilityWarning, stacklevel=3)


def explicit_options(cls):
    """Remember supplied options without adding serialized/checkpoint fields."""
    original = cls.__init__
    signature = inspect.signature(original)

    @wraps(original)
    def initialize(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        object.__setattr__(
            self, "_provided_fields", frozenset(set(bound.arguments) - {"self"})
        )
        original(self, *args, **kwargs)

    cls.__init__ = initialize
    return cls


def supplied(value, field):
    return field in getattr(value, "_provided_fields", ())


def evolve(value, **updates):
    """dataclasses.replace while preserving which settings were explicit."""
    # Canonical fields and aliases have already been made consistent by their
    # constructors. Preserve intent when resolving inherited trainer settings.
    if "eval_strategy" in updates and updates["eval_strategy"] in {"no", "none"}:
        updates.setdefault("eval_on_start", False)
        updates.setdefault("eval_on_end", False)
    if "loss" in updates and updates["loss"] is not None:
        updates.setdefault("assistant_only_loss", updates["loss"] != "causal")
    if "assistant_only_loss" in updates and "loss" not in updates:
        updates["loss"] = "assistant" if updates["assistant_only_loss"] else "causal"
    if "template_kwargs" in updates and "enable_thinking" in updates["template_kwargs"]:
        updates.setdefault(
            "chat_template_enable_thinking",
            updates["template_kwargs"]["enable_thinking"],
        )
    if updates.get("packing") is False and "packing_strategy" not in updates:
        updates["packing_strategy"] = None
    result = replace(value, **updates)
    object.__setattr__(
        result,
        "_provided_fields",
        getattr(value, "_provided_fields", frozenset()) | updates.keys(),
    )
    return result


def config_values(cls, value, *, aliases=None):
    if isinstance(value, cls):
        return value
    aliases = aliases or {}
    names = {f.name for f in fields(cls) if f.init}
    if isinstance(value, Mapping):
        raw = dict(value)
    elif type(value).__module__.startswith("transformers"):
        raw = {
            key: getattr(value, key)
            for key in names | aliases.keys()
            if hasattr(value, key)
        }
        extra = set(vars(value)) - names - aliases.keys()
        if extra:
            warnings.warn(
                "Transformers compatibility adapter does not consume these options: "
                + ", ".join(sorted(extra))
                + ". Use native TrainingArguments for strict validation.",
                APICompatibilityWarning,
                stacklevel=3,
            )
        if getattr(value, "fp16", False):
            raise ValueError(
                "Transformers fp16=True has no compatible Blackhole training contract"
            )
        for name in (
            "label_smoothing_factor",
            "tf32",
            "lr_scheduler_kwargs",
            "optim_args",
            "gradient_checkpointing_kwargs",
        ):
            if getattr(value, name, None):
                raise ValueError(
                    f"Transformers {name} cannot be represented by the qualified native API"
                )
        if raw.get("max_steps") == -1:
            raw["max_steps"] = None
        if getattr(value, "bf16", False):
            raw["dtype"] = "bfloat16"
    elif hasattr(value, "__dict__"):
        raw = {key: val for key, val in vars(value).items() if not key.startswith("_")}
    else:
        raise TypeError(f"{cls.__name__} requires a mapping or configuration object")
    for old, new in aliases.items():
        if old not in raw:
            continue
        if new in {"eval_strategy", "save_strategy"}:
            for key in (old, new):
                if key in raw:
                    raw[key] = getattr(raw[key], "value", raw[key])
                    if raw[key] == "no":
                        raw[key] = "none"
        if new in raw and raw[new] != raw[old]:
            raise ValueError(f"Conflicting {cls.__name__} options: {old} and {new}")
        deprecated(f"{cls.__name__}.{old} is deprecated; use {new}.")
        raw[new] = raw.pop(old)
    if "adapter_type" in raw and "adapter_type" not in names:
        expected = cls.__dataclass_fields__.get("adapter_type")
        if expected is None or raw["adapter_type"] != expected.default:
            raise ValueError(f"adapter_type does not identify {cls.__name__}")
        raw.pop("adapter_type")
    unknown = set(raw) - names
    if unknown:
        raise TypeError(
            f"Unknown {cls.__name__} option(s): {', '.join(sorted(unknown))}"
        )
    return cls(**raw)


class ConfigMethods:
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls.from_object(value)

    def replace(self, **updates):
        unknown = set(updates) - {f.name for f in fields(self) if f.init}
        if unknown:
            raise TypeError(
                f"Unknown {type(self).__name__} option(s): {', '.join(sorted(unknown))}"
            )
        return evolve(self, **updates)
