"""Device-independent identities, errors and atomic data artifacts."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
from functools import lru_cache
from typing import Any

VERSION = "tt-text-data-v1"


class DataError(ValueError):
    """Invalid or ambiguous data; includes source/record context where available."""


class DataContractError(DataError):
    """A processing or resume identity differs from the saved contract."""


class EngineIntegrationError(DataError):
    """CPU preparation is supported, but the execution capability is unqualified."""


def plain(value: Any, _seen=None, _depth=0) -> Any:
    if _depth > 128:
        raise DataContractError("Data/identity exceeds maximum nesting depth")
    _seen = set() if _seen is None else _seen
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if id(value) in _seen:
        raise DataContractError("Cyclic data cannot be serialized or fingerprinted")
    _seen = _seen | {id(value)}
    if is_dataclass(value) and not isinstance(value, type):
        return plain(
            {f.name: getattr(value, f.name) for f in fields(value)}, _seen, _depth + 1
        )
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise DataContractError(
                "JSON metadata keys must be strings; normalize them explicitly"
            )
        return {k: plain(v, _seen, _depth + 1) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v, _seen, _depth + 1) for v in value]
    if hasattr(value, "tolist"):
        device = getattr(value, "device", None)
        if device is not None and getattr(device, "type", "cpu") != "cpu":
            raise DataError("Text preparation accepts CPU arrays only")
        return plain(value.tolist(), _seen, _depth + 1)
    raise DataContractError(
        f"Non-serializable identity {type(value).__name__}; supply an explicit fingerprint key"
    )


def dumps(value: Any) -> str:
    return json.dumps(
        plain(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def identity(value: Any) -> str:
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def processing_identity():
    import importlib.metadata
    import sys

    root = Path(__file__).parent
    files = sorted(root.glob("*.py")) + [
        root.parent / "data_pipeline.py",
        root.parent / "config.py",
        root.parent / "api_config.py",
    ]
    versions = {}
    for name in (
        "transformers",
        "tokenizers",
        "Jinja2",
        "datasets",
        "ijson",
        "pyarrow",
        "pandas",
        "polars",
        "pypdf",
        "python-docx",
        "openpyxl",
        "jsonschema",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return identity(
        {
            "files": {p.name: file_digest(p) for p in files},
            "dependencies": versions,
            "python": list(sys.version_info[:2]),
        }
    )


@contextmanager
def atomic_file(path: str | Path, *, binary=False, overwrite=True):
    """Sibling temporary, fsync and atomic publish; failed writes leave target intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".partial", dir=path.parent
    )
    try:
        with os.fdopen(
            fd, "wb" if binary else "w", **({} if binary else {"encoding": "utf-8"})
        ) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            # link is an atomic no-clobber publish, unlike exists()+replace().
            os.link(temporary, path)
            os.unlink(temporary)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value, **kwargs):
    with atomic_file(path, **kwargs) as handle:
        handle.write(dumps(value) + "\n")


def optional(module, extra):
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(
            f"{module} is optional; install tt-finetune[{extra}]"
        ) from error
