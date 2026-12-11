"""Versioned, declarative text transformations; YAML never executes code."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from .core import DataError, identity, optional
from .documents import clean_text, documents_dataset
from .schema import normalize_record, convert_record
from .sources import load_dataset, interleave, concatenate


@dataclass(frozen=True)
class DataRecipe:
    definition: dict
    base_dir: Path = Path(".")

    def __post_init__(self):
        object.__setattr__(self, "base_dir", Path(self.base_dir).resolve())
        if not isinstance(self.definition, dict):
            raise DataError("Recipe must be a mapping")
        if self.definition.get("version", 1) != 1:
            raise DataError("Unsupported recipe version")
        if (
            sum(key in self.definition for key in ("source", "documents", "datasets"))
            != 1
        ):
            raise DataError(
                "Recipe requires exactly one of source, documents or datasets"
            )
        allowed = {
            "version",
            "source",
            "documents",
            "datasets",
            "mix",
            "steps",
            "data_config",
            "planning",
            "tokenizer",
        }
        if set(self.definition) - allowed:
            raise DataError(f"Unknown recipe keys: {set(self.definition) - allowed}")

    @classmethod
    def from_file(cls, path):
        path = Path(path).resolve()
        if path.stat().st_size > 1024**2:
            raise DataError("Recipe exceeds 1 MiB")
        raw = path.read_text()
        definition = (
            json.loads(raw)
            if path.suffix == ".json"
            else optional("yaml", "recipes").safe_load(raw)
        )
        if not isinstance(definition, dict):
            raise DataError("Recipe must be a mapping")
        return cls(definition, path.parent)

    @property
    def fingerprint(self):
        return identity(
            {"recipe": self.definition, "base_dir": str(self.base_dir.resolve())}
        )

    def _source(self, spec):
        if isinstance(spec, str):
            spec = {"path": spec}
        spec = dict(spec)
        if "path" in spec and "hub" in spec:
            raise DataError("Choose either a path or Hub source")
        source = spec.pop("path", spec.pop("hub", None))
        if source is None:
            raise DataError("Source requires path or hub")
        candidate = self.base_dir / source
        if candidate.exists():
            source = candidate
        return load_dataset(source, **spec)

    def dataset(self, *, callbacks=None):
        callbacks = callbacks or {}
        definition = self.definition
        if "documents" in definition:
            docs = definition["documents"]
            dataset = documents_dataset(
                [self.base_dir / p for p in docs["paths"]],
                chunking=docs.get("chunking"),
                cleaning=docs.get("cleaning"),
            )
        elif "datasets" in definition:
            datasets = [self._source(s) for s in definition["datasets"]]
            mixing = definition.get("mix", {})
            dataset = (
                interleave(datasets, **mixing) if mixing else concatenate(*datasets)
            )
        else:
            dataset = self._source(definition["source"])
        for step in definition.get("steps", []):
            step = dict(step)
            operation = step.pop("op")
            if operation == "take":
                dataset = dataset.take(step["count"])
            elif operation == "shuffle":
                dataset = dataset.shuffle(**step)
            elif operation == "sample":
                dataset = dataset.sample(**step)
            elif operation == "deduplicate":
                dataset = dataset.deduplicate(**step)
            elif operation == "select":
                dataset = dataset.select_columns(step["columns"])
            elif operation == "rename":
                dataset = dataset.rename_columns(step["mapping"])
            elif operation == "clean":
                column = step.pop("column", "text")
                dataset = dataset.map(
                    lambda row, c=column, s=step: {**row, c: clean_text(row[c], **s)},
                    fingerprint={"clean": step, "column": column},
                )
            elif operation == "merge":
                columns = step["columns"]
                target = step.get("target", "text")
                separator = step.get("separator", "\n")
                dataset = dataset.map(
                    lambda row, c=columns, t=target, s=separator: {
                        **row,
                        t: s.join(str(row[k]) for k in c),
                    },
                    fingerprint={"merge": step},
                )
            elif operation == "convert":
                from ..config import DataConfig

                config = DataConfig(**step.get("config", {}))
                target = step.get("target", "messages")
                dataset = dataset.map(
                    lambda row, c=config, t=target: convert_record(
                        normalize_record(row, c), t, allow_lossy=False
                    )[0],
                    fingerprint={"convert": step},
                )
            elif operation == "jinja":
                from .templates import validate_jinja
                from jinja2.sandbox import ImmutableSandboxedEnvironment
                from jinja2 import StrictUndefined

                template = ImmutableSandboxedEnvironment(
                    undefined=StrictUndefined
                ).from_string(validate_jinja(step["template"]))
                target = step.get("target", "text")

                def format_row(row, template=template, target=target):
                    result = template.render(**row)
                    if len(result) > 2_000_000:
                        raise DataError("Recipe template output exceeds 2M chars")
                    return {**row, target: result}

                dataset = dataset.map(format_row, fingerprint={"jinja": step})
            elif operation in {"map", "filter"}:
                name = step["callback"]
                if name not in callbacks:
                    raise DataError(
                        f"Recipe callback {name!r} must be explicitly registered in Python"
                    )
                dataset = getattr(dataset, operation)(
                    callbacks[name], fingerprint=step.get("fingerprint", name)
                )
            else:
                raise DataError(f"Unknown recipe operation {operation!r}")
        return dataset

    def prepare(self, tokenizer=None, **kwargs):
        from ..config import DataConfig
        from .planning import prepare_data

        if tokenizer is None:
            spec = self.definition.get("tokenizer")
            if not spec:
                raise DataError("Provide a tokenizer or recipe tokenizer identity")
            from transformers import AutoTokenizer

            if isinstance(spec, dict):
                spec = dict(spec)
                name = spec.pop(
                    "name_or_path",
                    spec.pop("path", spec.pop("pretrained_model_name_or_path", None)),
                )
                if name is None:
                    raise DataError("Recipe tokenizer needs name_or_path or path")
                path = self.base_dir / str(name)
                tokenizer = AutoTokenizer.from_pretrained(
                    str(path) if path.exists() else name, **spec
                )
            else:
                path = self.base_dir / spec
                tokenizer = AutoTokenizer.from_pretrained(
                    str(path) if path.exists() else spec
                )
        return prepare_data(
            self.dataset(),
            tokenizer,
            DataConfig(**self.definition.get("data_config", {})),
            **{**self.definition.get("planning", {}), **kwargs},
        )

    def preview(self, count=3):
        return list(self.dataset().take(count))

    def export(self, path, **kwargs):
        return self.dataset().export(path, **kwargs)
