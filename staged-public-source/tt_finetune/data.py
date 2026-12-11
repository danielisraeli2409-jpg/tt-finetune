"""Public dataset sources resolved without exposing TT input tensors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import TTDependencyError


@dataclass(frozen=True)
class DatasetSource:
    source: Any
    split: str = "train"
    name: str | None = None
    data_files: Any = None
    revision: str | None = None
    streaming: bool = False
    format: str | None = None
    encoding: str = "utf-8"
    reader: str | None = None
    source_id: Any = None
    on_error: str = "raise"

    def __post_init__(self) -> None:
        if type(self.streaming) is not bool:
            raise TypeError("DatasetSource.streaming must be boolean")


def _local_rows(path: Path) -> Any:
    # Preserve the historical JSONL path handoff. Other formats use the same
    # lazy CPU source implementation as public prepare_data().
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return path
    from .text_data.sources import load_dataset

    return load_dataset(path)


def resolve_dataset(source: Any, *, default_split: str = "train") -> Any:
    """Resolve local/Hugging Face sources while preserving in-memory datasets."""

    if source is None:
        return None
    spec = (
        source
        if isinstance(source, DatasetSource)
        else DatasetSource(source, default_split)
    )
    value = spec.source
    if isinstance(source, DatasetSource):
        if value is None:
            return None
        from .text_data.sources import load_dataset

        return load_dataset(spec)
    if spec.streaming or spec.reader or spec.format or spec.on_error != "raise":
        from .text_data.sources import load_dataset

        return load_dataset(spec)
    if not isinstance(value, (str, Path)):
        if isinstance(value, Mapping) or type(value).__module__.split(".")[0] in {
            "pandas",
            "polars",
        }:
            from .text_data.sources import load_dataset

            return load_dataset(spec)
        return value
    path = Path(value).expanduser()
    if path.is_file():
        return _local_rows(path.resolve())
    if path.is_dir():
        from .text_data.sources import load_dataset

        return load_dataset(spec)
    text = str(value)
    if path.suffix.lower() in {
        ".json",
        ".jsonl",
        ".ndjson",
        ".txt",
        ".text",
        ".csv",
        ".tsv",
        ".parquet",
        ".arrow",
        ".md",
        ".markdown",
        ".gz",
        ".bz2",
        ".xz",
    } or str(value).startswith(("/", "./", "~")):
        raise FileNotFoundError(path)
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise TTDependencyError(
            "Loading a Hugging Face dataset ID requires the optional `datasets` "
            "package. Install tt-finetune with `pip install 'tt-finetune[data]'`."
        ) from error
    return load_dataset(
        text,
        spec.name,
        split=spec.split,
        data_files=spec.data_files,
        revision=spec.revision,
    )


_TEXT_EXPORTS = {
    "DataError",
    "DataContractError",
    "EngineIntegrationError",
    "TextDataset",
    "load_dataset",
    "register_reader",
    "concatenate",
    "interleave",
    "Message",
    "TextRecord",
    "normalize_record",
    "detect_format",
    "convert_record",
    "combine_conversations",
    "ChatTemplate",
    "get_chat_template",
    "list_chat_templates",
    "render_record",
    "TokenizedSample",
    "tokenize_record",
    "preview_tokens",
    "tokenizer_identity",
    "PreparedData",
    "TextBatch",
    "prepare_data",
    "inspect_dataset",
    "measure_batches",
    "split_leakage",
    "Document",
    "extract_documents",
    "documents_dataset",
    "chunk_document",
    "clean_text",
    "DataRecipe",
    "SyntheticConfig",
    "generate_synthetic",
    "HTTPTextProvider",
}
__all__ = ["DatasetSource", "resolve_dataset", *sorted(_TEXT_EXPORTS)]  # noqa: PLE0604 -- lazy string registry


def __getattr__(name):
    if name not in _TEXT_EXPORTS:
        raise AttributeError(name)
    from . import text_data

    value = getattr(text_data, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
