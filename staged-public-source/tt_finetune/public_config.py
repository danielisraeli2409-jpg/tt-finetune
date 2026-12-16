"""Canonical public YAML/JSON I/O and worker-evidence presentation, CPU-only."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path

from .api_config import deprecated
from .config import DataConfig, TrainingArguments
from .data import DatasetSource
from .model import FastTTModel, TokenizerHandle
from .public_contract import adapter_from_dict


def _load_json(text):
    # JSON accepts exponent notation without a decimal point. PyYAML can
    # silently turn these numbers into strings, including optimizer fields.
    def mapping(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate configuration key: {key}")
            result[key] = value
        return result

    def number(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite JSON number: {token}")
        return value

    return json.loads(
        text, object_pairs_hook=mapping, parse_float=number, parse_constant=number
    )


def _load_yaml(text):
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"Duplicate configuration key: {key}")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping
    )
    return yaml.load(text, Loader=UniqueLoader)


def read_config(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    raw = _load_json(text) if path.suffix.lower() == ".json" else _load_yaml(text)
    if not isinstance(raw, Mapping):
        raise TypeError("Configuration must be a mapping")
    return dict(raw)


def _only(value, names, section):
    if not isinstance(value, Mapping):
        raise TypeError(f"{section} must be a mapping")
    unknown = set(value) - set(names)
    if unknown:
        raise TypeError(f"Unknown {section} option(s): {', '.join(sorted(unknown))}")
    return dict(value)



def _restore_adapter_origin(model,name,requested,revision):
    from .model import _replace_plan
    selected=next(p for p in model.adapters if p.name==name)
    selected=replace(selected,requested_path=requested or selected.requested_path,revision=revision or selected.revision)
    return _replace_plan(model,adapters=tuple(selected if p.name==name else p for p in model.adapters),
        adapter_requested_path=selected.requested_path,adapter_revision=selected.revision)

def _legacy_adapter(value):
    value = dict(value)
    if value.pop("task_type", "CAUSAL_LM") != "CAUSAL_LM":
        raise ValueError("Only causal text SFT is supported")
    kind = value.get("adapter_type", "lora")
    if kind in ("lora", "ia3"):
        for key, expected in (
            ("token_contract_path", None),
            ("token_contract_sha256", None),
            ("token_row_mode", "joint"),
        ):
            if key in value and value.pop(key) != expected:
                raise ValueError(f"{key} is only applicable to token-row adapters")
    if kind == "lora":
        for key, expected in (
            ("ia3_feedforward_modules", "ia3_feedforward"),
            ("init_ia3_weights", True),
        ):
            if key in value and value.pop(key) != expected:
                raise ValueError(f"{key} conflicts with a LoRA adapter")
    elif kind == "ia3":
        if "ia3_feedforward_modules" in value:
            if (
                "feedforward_modules" in value
                and value["feedforward_modules"] != value["ia3_feedforward_modules"]
            ):
                raise ValueError("Conflicting IA3 feedforward selectors")
            value["feedforward_modules"] = value.pop("ia3_feedforward_modules")
        defaults = {
            "r": (None, 1, 8),
            "lora_alpha": (None, 1, 16),
            "lora_dropout": (0.0,),
            "bias": ("none",),
            "use_rslora": (False,),
            "use_dora": (False,),
            "lora_plus_lr_ratio": (None,),
            "init_lora_weights": (True,),
            "resident_full_mlp_backward": (False,),
            "resident_output_attention_backward": (False,),
            "scalable_full_projection": (False,),
            "scalable_projection_strict": (False,),
        }
        for key, allowed in defaults.items():
            if key in value and value.pop(key) not in allowed:
                raise ValueError(f"Legacy {key} is not applicable to IA3")
    deprecated(
        "Legacy adapter container normalized; inactive type defaults are not independent options."
    )
    return value


def _source(value, root):
    if isinstance(value, Mapping) and "source" in value:
        allowed = DatasetSource.__dataclass_fields__
        raw = _only(value, allowed, "DatasetSource")
        if "source" not in raw:
            raise ValueError("DatasetSource requires source")
        raw["source"] = _source(raw["source"], root)
        return DatasetSource(**raw)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return [_source(item, root) for item in value]
    if isinstance(value, str):
        candidate = (root / value).resolve()
        if candidate.exists():
            return str(candidate)
        if value.startswith(("./", "../", "~", "/")) or Path(value).suffix in {
            ".jsonl",
            ".json",
            ".csv",
            ".tsv",
            ".txt",
            ".md",
            ".parquet",
            ".arrow",
            ".ndjson",
            ".markdown",
            ".gz",
            ".bz2",
            ".xz",
        }:
            return str(
                Path(value).expanduser().resolve()
                if value.startswith(("~", "/"))
                else candidate
            )
    return value


def load_trainer_config(path, **overrides):
    path = Path(path).expanduser().resolve()
    raw = read_config(path)
    _only(
        raw,
        {
            "model",
            "tokenizer",
            "adapter",
            "lora",
            "adapters",
            "data",
            "training",
            "train_dataset",
            "eval_dataset",
            "datasets",
            "workspace",
            "backend",
        },
        "public configuration",
    )
    if "adapter" in raw and "lora" in raw:
        raise ValueError("pass adapter or legacy lora, not both")
    model = raw.get("model", {})
    model = {"name_or_path": model} if isinstance(model, str) else dict(model)
    if "name" in model:
        if "name_or_path" in model and model["name"] != model["name_or_path"]:
            raise ValueError("Conflicting model names")
        deprecated("YAML model.name is deprecated; use name_or_path.")
        model["name_or_path"] = model.pop("name")
    allowed = {
        "name_or_path",
        "revision",
        "trust_remote_code",
        "attn_implementation",
        "use_fast_tokenizer",
        "initial_adapter_path",
        "initial_adapter_name",
        "initial_adapter_revision",
        "initial_adapter_requested_path",
        "max_seq_length",
        "dtype",
        "tokenizer_name_or_path",
        "tokenizer_revision",
        "tokenizer_trust_remote_code",
        "tokenizer_use_fast",
    }
    _only(model, allowed, "model")
    if not model.get("name_or_path"):
        raise ValueError("model.name_or_path is required")
    tokenizer = raw.get("tokenizer")
    legacy_tokenizer = model.pop("tokenizer_name_or_path", None)
    settings = {
        key: model.pop(key, None)
        for key in (
            "tokenizer_revision",
            "tokenizer_trust_remote_code",
            "tokenizer_use_fast",
        )
    }
    if legacy_tokenizer is None and any(v is not None for v in settings.values()):
        raise ValueError("Tokenizer settings require tokenizer_name_or_path")
    if legacy_tokenizer:
        legacy = TokenizerHandle(
            str(_source(legacy_tokenizer, path.parent)),
            revision=settings["tokenizer_revision"],
            trust_remote_code=model.get("trust_remote_code", False)
            if settings["tokenizer_trust_remote_code"] is None
            else settings["tokenizer_trust_remote_code"],
            use_fast=model.get("use_fast_tokenizer", True)
            if settings["tokenizer_use_fast"] is None
            else settings["tokenizer_use_fast"],
        )
        if tokenizer is not None:
            raise ValueError("Tokenizer specified in model and tokenizer sections")
        tokenizer = legacy
    if isinstance(tokenizer, Mapping):
        tokenizer_values = _only(
            tokenizer,
            {"name_or_path", "revision", "trust_remote_code", "use_fast"},
            "tokenizer",
        )
        if "name_or_path" in tokenizer_values:
            tokenizer_values["name_or_path"] = str(
                _source(tokenizer_values["name_or_path"], path.parent)
            )
        tokenizer = TokenizerHandle(**tokenizer_values)
    if isinstance(tokenizer, str):
        tokenizer = TokenizerHandle(str(_source(tokenizer, path.parent)))
    initial_adapter = model.pop("initial_adapter_path", None)
    initial_name = model.pop("initial_adapter_name", "default")
    initial_revision = model.pop("initial_adapter_revision", None)
    initial_requested_path = model.pop("initial_adapter_requested_path", None)
    name = str(_source(model.pop("name_or_path"), path.parent))
    plan = FastTTModel.from_pretrained(name, tokenizer=tokenizer, **model)
    config = dict(raw.get("data", {}))
    datasets = _only(raw.get("datasets", {}), {"train", "eval"}, "datasets")
    for split, old in (("train", "train_file"), ("eval", "eval_file")):
        candidates = [
            value
            for value in (
                datasets.get(split),
                raw.get(f"{split}_dataset"),
                config.pop(old, None),
            )
            if value is not None
        ]
        if len(candidates) > 1:
            raise ValueError(f"{split} dataset specified more than once")
        datasets[split] = _source(candidates[0], path.parent) if candidates else None
    if datasets["train"] is None:
        raise ValueError("train_dataset is required")
    training = dict(raw.get("training", {}))
    for old, new in (
        ("max_train_samples", "sample_limit"),
        ("max_eval_samples", "eval_sample_limit"),
    ):
        if old in training:
            value = training.pop(old)
            deprecated(f"Legacy YAML training.{old} belongs in DataConfig.{new}.")
            if value is not None:
                if config.get(new) is not None and config[new] != value:
                    raise ValueError(f"Conflicting {old} and {new}")
                config[new] = value
    if "group_compatible_adapters" in training:
        value = training.pop("group_compatible_adapters")
        if value is not True:
            raise ValueError(
                "group_compatible_adapters applies only to the legacy multi-stage coordinator"
            )
        deprecated(
            "group_compatible_adapters has no effect for a single SFTTrainer; use the stage coordinator for grouped stages."
        )
    if "weight_dtype_overrides" in training:
        if training.pop("weight_dtype_overrides") is not None:
            raise ValueError(
                "This version preserves BF16 frozen weights; weight_dtype_overrides is not available"
            )
        deprecated(
            "Unused legacy weight_dtype_overrides=None omitted; memory_mode is the public preference."
        )
    if training.get("run_final_validation") is True and datasets["eval"] is None:
        training["run_final_validation"] = False
        deprecated(
            "Historical run_final_validation=True without eval data meant disabled; normalized to False."
        )
    if (
        datasets["eval"] is None
        and "lora" in raw
        and training.get("eval_on_start") is True
    ):
        training["eval_on_start"] = False
        deprecated(
            "Historical eval_on_start=True without held-out data meant disabled; normalized to False."
        )
    for key, default in (
        ("fallback_role_separator", "\n"),
        ("fallback_assistant_prefix", "Assistant:"),
    ):
        if key in config:
            if config.pop(key) != default:
                raise ValueError(
                    f"Legacy {key} requires an explicit DataConfig.chat_template in the unified API"
                )
            deprecated(
                f"Legacy {key} is replaced by explicit tokenizer/named/custom chat templates."
            )
    training.setdefault("output_dir", str(path.parent / "tt-output"))
    training["output_dir"] = str(
        (path.parent / Path(training["output_dir"]).expanduser()).resolve()
    )
    if training.get("compile_cache_dir") is not None:
        training["compile_cache_dir"] = str(
            (path.parent / Path(training["compile_cache_dir"]).expanduser()).resolve()
        )
    args = TrainingArguments.from_object(training)
    adapter = (
        adapter_from_dict(
            raw["adapter"] if "adapter" in raw else _legacy_adapter(raw["lora"])
        )
        if "adapter" in raw or "lora" in raw
        else None
    )
    if "lora" in raw:
        deprecated("YAML lora is deprecated; use adapter.")
    registry = raw.get("adapters", [])
    if registry:
        if initial_adapter:
            raise ValueError(
                "Specify the adapter registry or initial_adapter_path, not both"
            )
        for item in registry:
            item = _only(item, {"name", "config", "path", "requested_path", "revision"}, "adapter registry")
            if item.get("path"):
                plan = plan.load_adapter(
                    _source(item["path"], path.parent), adapter_name=item["name"],revision=item.get("revision")
                )
                plan=_restore_adapter_origin(plan,item["name"],item.get("requested_path"),item.get("revision"))
                if adapter_from_dict(item["config"]) != plan.adapter_config:
                    raise ValueError(
                        "Adapter registry config differs from saved PEFT metadata"
                    )
            else:
                plan = plan.add_adapter(
                    item["name"], adapter_config=adapter_from_dict(item["config"])
                )
        plan = plan.set_adapter(initial_name)
        if adapter is not None and adapter != plan.adapter_config:
            raise ValueError("Active adapter and registry config differ")
    elif initial_adapter:
        plan = plan.load_adapter(
            _source(initial_adapter, path.parent), adapter_name=initial_name,revision=initial_revision
        )
        plan=_restore_adapter_origin(plan,initial_name,initial_requested_path,initial_revision)
        # Imported PEFT values own initialization; explicit mismatches are errors.
        if adapter is not None and adapter != plan.adapter_config:
            raise ValueError("adapter differs from imported PEFT configuration")
        adapter = None
    result = {
        "model": plan,
        "train_dataset": datasets["train"],
        "eval_dataset": datasets["eval"],
        "args": args,
        "data_config": DataConfig.from_object(config),
        "adapter_config": adapter,
        "workspace": (
            str((path.parent / Path(raw["workspace"]).expanduser()).resolve())
            if raw.get("workspace") is not None
            else None
        ),
        "backend": raw.get("backend"),
    }
    allowed_overrides = {"workspace", "backend"}
    _only(overrides, allowed_overrides, "from_yaml override")
    result.update(overrides)
    return result


def _saved_source(value):
    if isinstance(value, (str, Path)):
        return (
            str(Path(value).expanduser().resolve())
            if Path(value).exists()
            else str(value)
        )
    if isinstance(value, DatasetSource):
        return {**asdict(value), "source": _saved_source(value.source)}
    if isinstance(value, Mapping):
        if any(isinstance(v, (list, tuple)) and len(v) > 10000 for v in value.values()):
            raise ValueError(
                "Large columnar sources must be saved as external files before YAML export"
            )
        return dict(value)
    if isinstance(value, (list, tuple)) and len(value) <= 10000:
        return list(value)
    raise TypeError(
        "Save configuration requires file/Hub sources or <=10000 literal rows; export generators/transformed datasets to JSONL first"
    )


def save_trainer_config(trainer, path):
    from .text_data.core import atomic_file, plain

    if trainer.data_config.formatting_func is not None:
        raise TypeError(
            "Python formatting callbacks cannot be serialized to YAML; export the formatted dataset first"
        )
    model = trainer.model
    metadata = {
        "name_or_path": model.name_or_path,
        "revision": model.revision,
        "trust_remote_code": model.trust_remote_code,
        "attn_implementation": model.attn_implementation,
        "use_fast_tokenizer": model.use_fast_tokenizer,
        "initial_adapter_path": model.adapter_path,
        "initial_adapter_name": model.adapter_name,
    }
    if model.adapter_revision is not None:
        metadata["initial_adapter_revision"] = model.adapter_revision
    if model.adapter_requested_path is not None:
        metadata["initial_adapter_requested_path"] = model.adapter_requested_path
    if trainer._worker_tokenizer is not None:
        metadata.update(trainer._worker_tokenizer.worker_loading_settings())
    data = trainer.data_config.to_dict()
    training = trainer.args.to_dict()
    data.pop("assistant_only_loss")
    thinking = data.pop("chat_template_enable_thinking")
    if thinking:
        data["template_kwargs"] = {
            **data["template_kwargs"],
            "enable_thinking": thinking,
        }
    training.pop("max_seq_length")
    training.pop("dataloader_drop_last")
    data.pop("seed")  # Inherit the canonical training seed on reload.
    payload = {
        "model": metadata,
        "adapter": asdict(model.adapter_config),
        "data": data,
        "training": training,
        "train_dataset": _saved_source(trainer._original_train_dataset),
    }
    if trainer._original_eval_dataset is not None:
        payload["eval_dataset"] = _saved_source(trainer._original_eval_dataset)
    if trainer._workspace is not None:
        payload["workspace"] = str(Path(trainer._workspace).expanduser().resolve())
    if model.adapters and (len(model.adapters) > 1 or model.adapter_name != "default"):
        payload["adapters"] = [
            {"name": p.name, "config": asdict(p.adapter), "path": p.path,
             "requested_path":p.requested_path,"revision":p.revision}
            for p in model.adapters
        ]
        payload["model"]["initial_adapter_path"] = None
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == ".json":
        value = json.dumps(
            plain(payload), indent=2, ensure_ascii=False, allow_nan=False
        ) + "\n"
    else:
        import yaml

        value = yaml.safe_dump(plain(payload), sort_keys=False, allow_unicode=True)
    if len(value.encode()) > 16 * 1024**2:
        raise ValueError("Trainer config exceeds 16 MiB; keep datasets in external files")
    with atomic_file(path, overwrite=True) as output:
        output.write(value)
    return path


def execution_evidence(result, *, requested, display=None):
    metrics = dict(result) if isinstance(result, Mapping) else {}
    path = getattr(result, "metrics_path", None)
    if path and Path(path).is_file():
        metrics = json.loads(Path(path).read_text(encoding="utf-8"))
    if display is not None:
        display.observe(metrics)
    execution = metrics.get("execution", {})
    selected = execution.get("actual_executor") or execution.get("selected_path")
    if execution.get("mode") == "original_layerwise":
        selected = execution["mode"]
    return {
        "status": "reported" if selected else "not_reported",
        "requested": requested,
        "selected_path": selected,
        "selected_plan": execution.get("selected_plan"),
        "fallback": execution.get("fallback", "not_reported"),
        "performance_implications": "Fallback may change performance; use this run's measured timings"
        if execution.get("fallback")
        else "No performance claim inferred from API/backend name",
        "evidence": execution,
        "metrics_path": str(path) if path else None,
    }
