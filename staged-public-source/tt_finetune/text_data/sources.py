"""Repeatable, lazy text sources. No model, tensor or accelerator imports."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import bz2
import codecs
import csv
import gzip
import itertools
import json
import lzma
import math
import random
import re
import sqlite3
import tempfile
from io import text_encoding
from locale import getencoding
from pathlib import Path
from typing import Any, Callable
import uuid

from .core import (
    DataError,
    DataContractError,
    atomic_file,
    dumps,
    file_digest,
    identity,
    optional,
)

_READERS: dict[str, Callable] = {}
_JSONL_RECORD_LIMIT = 8 * 1024**2
_ESCAPED_UTF8_BYTES = re.compile(r"[\udc80-\udcff]")
_SUFFIXES = {
    ".json",
    ".jsonl",
    ".ndjson",
    ".csv",
    ".tsv",
    ".txt",
    ".text",
    ".md",
    ".markdown",
    ".parquet",
    ".arrow",
    ".feather",
}


def field_value(row, path):
    if isinstance(path, (list, tuple)):
        return [field_value(row, p) for p in path]
    if path in row:
        return row[path]
    value = row
    for part in path.split("."):
        value = value[part]
    return value


def register_reader(name: str, reader: Callable, *, replace=False):
    if not callable(reader) or (name in _READERS and not replace):
        raise DataError(f"Invalid or already registered reader: {name}")
    _READERS[name] = reader


def open_text(path, encoding="utf-8", *, errors="strict"):
    opener = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}.get(
        Path(path).suffix, open
    )
    return opener(path, "rt", encoding=encoding, errors=errors, newline="")


def open_binary(path):
    opener = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}.get(
        Path(path).suffix, open
    )
    return opener(path, "rb")


def _format(path):
    p = Path(path)
    return (
        p.with_suffix("").suffix.lower()
        if p.suffix in {".gz", ".bz2", ".xz"}
        else p.suffix.lower()
    )


def _rows(
    path, *, format=None, encoding="utf-8", reader=None, on_error="raise", split="train"
):
    if reader:
        yield from _READERS[reader](path)
        return
    fmt = format or _format(path).lstrip(".")
    if fmt in {"jsonl", "ndjson"}:
        encoding_name = text_encoding(encoding)
        if encoding_name == "locale":
            encoding_name = getencoding()
        utf8 = codecs.lookup(encoding_name).name in {"utf-8", "utf-8-sig"}
        # Keep malformed bytes in their own record even if the text stream
        # decodes a later record during read-ahead.
        errors = "surrogateescape" if utf8 else "strict"
        with open_text(path, encoding, errors=errors) as handle:
            for line, text in enumerate(
                iter(lambda: handle.readline(_JSONL_RECORD_LIMIT + 1), ""), 1
            ):
                if len(text) > _JSONL_RECORD_LIMIT:
                    raise DataError(
                        f"{path}:{line}: record exceeds 8 MiB reader limit; split it or provide a custom reader"
                    )
                if not text.strip():
                    continue
                invalid_utf8 = (
                    utf8 and not text.isascii() and _ESCAPED_UTF8_BYTES.search(text)
                )
                if invalid_utf8:
                    problem, cause = "invalid UTF-8 text", None
                else:
                    try:
                        row = json.loads(text)
                    except (ValueError, TypeError) as error:
                        problem, cause = f"invalid JSON: {error}", error
                    else:
                        yield row
                        continue
                message = f"{path}:{line}: {problem}"
                if on_error == "raise":
                    raise DataError(message) from cause
                if on_error == "record":
                    if invalid_utf8:
                        text = _ESCAPED_UTF8_BYTES.sub("\ufffd", text)
                    yield {"_ingestion_error": message, "_raw": text}
    elif fmt == "json":
        # Streaming JSON arrays use a bounded incremental parser, not json.load.
        ijson = optional("ijson", "data")
        with open_binary(path) as handle:
            # Standard top-level arrays; nested containers require explicit reader.
            first = next(
                (c for c in iter(lambda: handle.read(1), b"") if not c.isspace()), b""
            )
        prefix = "item"
        if first == b"{":
            with open_binary(path) as handle:
                field = next(
                    (
                        prefix
                        for prefix, event, value in ijson.parse(handle)
                        if event == "start_array" and prefix in {"data", "rows", split}
                    ),
                    None,
                )
            if field is None:
                raise DataError(
                    "JSON object has no recognized row array; use a custom reader for other schemas"
                )
            prefix = field + ".item"
        elif first != b"[":
            raise DataError(
                "JSON source must be an array or a data/rows/split container"
            )
        with open_binary(path) as handle:
            yield from ijson.items(handle, prefix, use_float=True)
    elif fmt in {"csv", "tsv"}:
        with open_text(path, encoding) as handle:
            yield from csv.DictReader(handle, delimiter="\t" if fmt == "tsv" else ",")
    elif fmt in {"txt", "text", "md", "markdown"}:
        with open_text(path, encoding) as handle:
            for line, text in enumerate(handle, 1):
                if text.strip():
                    yield {"text": text.rstrip("\r\n"), "_line": line}
    elif fmt == "parquet":
        parquet = optional("pyarrow.parquet", "columnar")
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=64):
            yield from batch.to_pylist()
    elif fmt in {"arrow", "feather"}:
        pa = optional("pyarrow", "columnar")
        with pa.memory_map(str(path), "r") as source:
            try:
                reader = pa.ipc.open_file(source)
                for index in range(reader.num_record_batches):
                    batch = reader.get_batch(index)
                    for start in range(0, batch.num_rows, 64):
                        yield from batch.slice(start, 64).to_pylist()
            except pa.ArrowInvalid:
                source.seek(0)
                for batch in pa.ipc.open_stream(source):
                    for start in range(0, batch.num_rows, 64):
                        yield from batch.slice(start, 64).to_pylist()
    else:
        raise DataError(f"Unknown source format {fmt!r}: {path}")


class TextDataset(Iterable):
    """Lazy repeatable rows with composable processing identities.

    Iterators are accepted, but explicitly non-replayable. Use a factory with
    source_id/version for exact resume, or write a bounded on-disk JSONL cache.
    """

    def __init__(
        self,
        factory: Callable[[], Iterable],
        fingerprint: Any,
        *,
        replayable=True,
        count=None,
        composition=None,
        finite=None,
    ):
        self._factory = factory
        self._identity = fingerprint
        self.replayable = replayable
        self.count = count
        self.finite = count is not None if finite is None else finite
        self.composition = composition or []

    @property
    def fingerprint(self):
        return identity(
            self._identity() if callable(self._identity) else self._identity
        )

    def __iter__(self):
        for index, row in enumerate(self._factory()):
            if isinstance(row, str):
                row = {"text": row}
            if not isinstance(row, Mapping):
                raise DataError(f"Row {index} is not a mapping: {type(row).__name__}")
            if any(not isinstance(k, str) for k in row):
                raise DataError(
                    "Dataset column names must be strings; rename them explicitly"
                )
            yield dict(row)

    def take(self, n):
        if n < 0:
            raise DataError("take count must be nonnegative")
        result = self._derive(
            lambda: itertools.islice(self, n),
            {"take": n},
            count=min(self.count, n) if self.count is not None else None,
        )
        result.finite = True
        return result

    def count_records(self, limit=None):
        """Explicit bounded-memory count; a caller may cap an unbounded source."""
        return sum(1 for _ in itertools.islice(self, limit))

    def _derive(self, factory, operation, *, count=None):
        return TextDataset(
            factory,
            lambda: {"parent": self.fingerprint, "operation": operation},
            replayable=self.replayable,
            count=count,
            composition=self.composition,
            finite=self.finite,
        )

    def map(self, function, *, fingerprint=None):
        key = _callable_key(function, fingerprint)
        return self._derive(
            lambda: (function(dict(row)) for row in self),
            {"map": key},
            count=self.count,
        )

    def filter(self, predicate, *, fingerprint=None):
        key = _callable_key(predicate, fingerprint)
        return self._derive(
            lambda: (row for row in self if predicate(row)), {"filter": key}
        )

    def select_columns(self, columns):
        columns = tuple(columns)
        return self.map(
            lambda row: {key: row[key] for key in columns},
            fingerprint={"select": columns},
        )

    def rename_columns(self, mapping):
        def rename(row):
            keys = [mapping.get(k, k) for k in row]
            if len(set(keys)) != len(keys):
                raise DataError("Column rename collision")
            return {mapping.get(k, k): v for k, v in row.items()}

        return self.map(rename, fingerprint={"rename": mapping})

    def shuffle(self, seed=3407, buffer_size=1024):
        if buffer_size < 1:
            raise DataError("shuffle buffer must be positive")

        def generate():
            rng = random.Random(seed)
            stream = iter(self)
            buffer = list(itertools.islice(stream, buffer_size))
            for row in stream:
                i = rng.randrange(len(buffer))
                yield buffer[i]
                buffer[i] = row
            rng.shuffle(buffer)
            yield from buffer

        return self._derive(
            generate, {"shuffle": seed, "buffer_size": buffer_size}, count=self.count
        )

    def sample(self, probability, *, seed=3407):
        if not 0 <= probability <= 1:
            raise DataError("sampling probability must be in [0,1]")

        def generate():
            rng = random.Random(seed)
            for row in self:
                if rng.random() < probability:
                    yield row

        return self._derive(generate, {"sample": probability, "seed": seed})

    def sample_n(self, count, *, seed=3407):
        """Uniform reservoir sample; memory bounded by the requested sample."""
        if count < 0:
            raise DataError("Sample count must be nonnegative")

        def generate():
            rng = random.Random(seed)
            reservoir = []
            for index, row in enumerate(self):
                if len(reservoir) < count:
                    reservoir.append(row)
                else:
                    chosen = rng.randrange(index + 1)
                    if chosen < count:
                        reservoir[chosen] = row
            rng.shuffle(reservoir)
            yield from reservoir

        return self._derive(
            generate,
            {"sample_n": count, "seed": seed},
            count=min(count, self.count) if self.count is not None else None,
        )

    def extend_conversations(self, group_size=2, *, seed=None, config=None):
        from .schema import combine_conversations, normalize_record

        if group_size < 1:
            raise DataError("group_size must be positive")
        source = self if seed is None else self.shuffle(seed)

        def generate():
            stream = iter(source)
            while rows := list(itertools.islice(stream, group_size)):
                yield combine_conversations(
                    [normalize_record(r, config) for r in rows]
                ).to_dict()

        return self._derive(
            generate,
            {"extend_conversations": group_size, "seed": seed, "config": config},
        )

    def split(self, fractions=(0.8, 0.1, 0.1), *, seed=3407, group_by=None):
        if (
            not fractions
            or any(x < 0 for x in fractions)
            or abs(sum(fractions) - 1) > 1e-9
        ):
            raise DataError("split fractions must sum to one")
        if not self.replayable:
            raise DataContractError("Split requires a repeatable source")

        def bucket(row):
            # Identical documents share a split, independent of row order.
            value = (
                field_value(row, group_by)
                if group_by
                else {k: v for k, v in row.items() if k != "_provenance"}
            )
            number = int(identity([seed, value])[:16], 16) / 2**64
            cumulative = 0
            for index, fraction in enumerate(fractions):
                cumulative += fraction
                if number < cumulative:
                    return index
            return len(fractions) - 1

        return tuple(
            self.filter(
                lambda row, i=i: bucket(row) == i,
                fingerprint={
                    "split": fractions,
                    "seed": seed,
                    "group": group_by,
                    "index": i,
                },
            )
            for i in range(len(fractions))
        )

    def deduplicate(
        self,
        *,
        columns=None,
        normalize=None,
        fingerprint=None,
        directory=None,
        max_index_bytes=1024**3,
    ):
        """Exact disk-backed deduplication; no growing in-memory hash set."""
        key = None if normalize is None else _callable_key(normalize, fingerprint)

        def generate():
            with tempfile.TemporaryDirectory(
                prefix="tt-dedupe-", dir=directory
            ) as root:
                connection = sqlite3.connect(str(Path(root) / "keys.sqlite"))
                try:
                    connection.execute("CREATE TABLE seen (value TEXT PRIMARY KEY)")
                    for index, row in enumerate(self):
                        selected = (
                            row if columns is None else {k: row[k] for k in columns}
                        )
                        value = dumps(
                            selected if normalize is None else normalize(selected)
                        )
                        cursor = connection.execute(
                            "INSERT OR IGNORE INTO seen VALUES (?)", (value,)
                        )
                        if cursor.rowcount:
                            yield row
                        if index % 512 == 0:
                            connection.commit()
                            size = (
                                connection.execute("PRAGMA page_count").fetchone()[0]
                                * connection.execute("PRAGMA page_size").fetchone()[0]
                            )
                            if size > max_index_bytes:
                                raise DataError(
                                    "Deduplication index exceeds configured disk quota"
                                )
                finally:
                    connection.close()

        return self._derive(generate, {"dedupe": columns, "normalizer": key})

    def export(self, path, *, format=None, max_bytes=1024**3, overwrite=False):
        """Bounded, atomic export; the explicit cap prevents runaway caches."""
        path = Path(path)
        fmt = format or path.suffix.lstrip(".")
        if max_bytes <= 0:
            raise DataError("max_bytes must be positive")
        if fmt in {"jsonl", "ndjson", "json", "csv", "tsv"}:
            with atomic_file(path, overwrite=overwrite) as handle:
                total = 0
                if fmt == "json":
                    handle.write("[")
                writer = None
                for index, row in enumerate(self):
                    encoded = dumps(row)
                    total += len(encoded.encode()) + 2
                    if total > max_bytes:
                        raise DataError(
                            "Export byte limit exceeded; target was not published"
                        )
                    if fmt in {"csv", "tsv"}:
                        if writer is None:
                            writer = csv.DictWriter(
                                handle,
                                list(row),
                                delimiter="\t" if fmt == "tsv" else ",",
                            )
                            writer.writeheader()
                        writer.writerow(
                            {
                                k: dumps(v) if isinstance(v, (dict, list)) else v
                                for k, v in row.items()
                            }
                        )
                    else:
                        handle.write(
                            ("," if fmt == "json" and index else "")
                            + encoded
                            + ("\n" if fmt != "json" else "")
                        )
                if fmt == "json":
                    handle.write("]\n")
                if handle.tell() > max_bytes:
                    raise DataError(
                        "Export byte limit exceeded; target was not published"
                    )
        elif fmt in {"parquet", "arrow"}:
            pa = optional("pyarrow", "columnar")
            with atomic_file(path, binary=True, overwrite=overwrite) as handle:
                writer = None
                try:
                    source = iter(self)
                    while rows := list(itertools.islice(source, 512)):
                        columns = list(dict.fromkeys(k for row in rows for k in row))
                        table = pa.Table.from_pylist(
                            [{k: row.get(k) for k in columns} for row in rows]
                        )
                        if writer is None:
                            writer = (
                                optional("pyarrow.parquet", "columnar").ParquetWriter(
                                    handle, table.schema
                                )
                                if fmt == "parquet"
                                else pa.ipc.new_file(handle, table.schema)
                            )
                        writer.write_table(table)
                        if handle.tell() > max_bytes:
                            raise DataError("Export byte limit exceeded")
                finally:
                    if writer is not None:
                        writer.close()
                if handle.tell() > max_bytes:
                    raise DataError(
                        "Columnar export including footer exceeds byte limit"
                    )
        else:
            raise DataError(f"Unsupported export format {fmt}")
        return path

    def to_huggingface(self, *, streaming=True, cache_dir=None, max_bytes=1024**3):
        ds = optional("datasets", "data")
        if streaming:
            return ds.IterableDataset.from_generator(lambda: iter(self))

        def bounded_rows():
            size = 0
            for row in self:
                size += len(dumps(row).encode())
                if size > max_bytes:
                    raise DataError(
                        "HF materialization exceeds configured input-byte quota"
                    )
                yield row

        return ds.Dataset.from_generator(bounded_rows, cache_dir=cache_dir)


def _callable_key(function, supplied):
    if supplied is not None:
        return supplied
    # Bytecode alone misses globals and closures. Require an explicit version.
    raise DataContractError(
        "Custom callables require fingerprint='your-transform-v1' (include configuration/dependency versions)"
    )


def concatenate(*datasets):
    datasets = tuple(load_dataset(d) for d in datasets)
    return TextDataset(
        lambda: itertools.chain.from_iterable(datasets),
        lambda: {"concat": [d.fingerprint for d in datasets]},
        replayable=all(d.replayable for d in datasets),
        count=sum(d.count for d in datasets)
        if all(d.count is not None for d in datasets)
        else None,
        finite=all(d.finite for d in datasets),
    )


def interleave(
    datasets,
    *,
    weights=None,
    seed=3407,
    stopping="all_exhausted",
    repeat=False,
    max_records=None,
):
    datasets = tuple(load_dataset(d) for d in datasets)
    weights = tuple(weights or [1] * len(datasets))
    if (
        not datasets
        or len(weights) != len(datasets)
        or any(w < 0 or not math.isfinite(w) for w in weights)
        or not any(weights)
    ):
        raise DataError(
            "Provide nonnegative weights with positive total, one per source"
        )
    if stopping not in {"all_exhausted", "first_exhausted"}:
        raise DataError("Unknown interleave stopping policy")
    if repeat and (max_records is None or not all(d.replayable for d in datasets)):
        raise DataContractError(
            "Repeating weighted mixing requires repeatable sources and max_records"
        )
    if max_records is not None and max_records < 0:
        raise DataError("max_records must be nonnegative")

    def generate():
        rng = random.Random(seed)
        streams = {i: iter(d) for i, d in enumerate(datasets) if weights[i] > 0}
        count = 0
        while streams and (max_records is None or count < max_records):
            keys = list(streams)
            i = rng.choices(keys, [weights[k] for k in keys])[0]
            try:
                row = next(streams[i])
            except StopIteration:
                if repeat:
                    streams[i] = iter(datasets[i])
                    try:
                        row = next(streams[i])
                    except StopIteration:
                        del streams[i]
                        continue
                    count += 1
                    yield row
                    continue
                del streams[i]
                if stopping == "first_exhausted":
                    break
            else:
                count += 1
                yield row

    return TextDataset(
        generate,
        lambda: {
            "mix": [d.fingerprint for d in datasets],
            "weights": weights,
            "seed": seed,
            "stopping": stopping,
            "repeat": repeat,
            "max_records": max_records,
        },
        replayable=all(d.replayable for d in datasets),
        finite=max_records is not None or all(d.finite for d in datasets),
        composition=[
            {"fingerprint": d.fingerprint, "weight": w}
            for d, w in zip(datasets, weights)
        ],
    )


def load_dataset(
    source,
    *,
    split="train",
    revision=None,
    name=None,
    data_files=None,
    streaming=True,
    format=None,
    encoding="utf-8",
    reader=None,
    source_id=None,
    on_error="raise",
):
    from ..data import DatasetSource

    if isinstance(source, TextDataset):
        return source
    if isinstance(source, DatasetSource):
        return load_dataset(
            source.source,
            split=source.split,
            revision=source.revision,
            name=source.name,
            data_files=source.data_files,
            streaming=source.streaming,
            format=source.format,
            encoding=source.encoding,
            reader=source.reader,
            source_id=source.source_id,
            on_error=source.on_error,
        )
    if on_error not in {"raise", "skip", "record"}:
        raise DataError("on_error must be raise, skip or record")
    if reader and reader not in _READERS:
        raise DataError(f"Reader {reader!r} has not been registered")
    if reader and source_id is None:
        raise DataContractError(
            "Custom readers require source_id including their implementation/data version"
        )
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.exists():
            paths = (
                sorted(
                    p
                    for p in path.rglob("*")
                    if p.is_file() and (_format(p) in _SUFFIXES or reader)
                )
                if path.is_dir()
                else [path]
            )
            if data_files is not None:
                if not path.is_dir():
                    raise DataError(
                        "Local data_files selection requires a source directory"
                    )
                selection = (
                    data_files.get(split, [])
                    if isinstance(data_files, Mapping)
                    else data_files
                )
                selection = [selection] if isinstance(selection, str) else selection
                paths = sorted(
                    {
                        p
                        for pattern in selection
                        for p in path.glob(str(pattern))
                        if p.is_file()
                    }
                )
            if not paths:
                raise DataError(f"No recognized dataset shards: {path}")

            def generate():
                for p in paths:
                    for i, row in enumerate(
                        _rows(
                            p,
                            format=format,
                            encoding=encoding,
                            reader=reader,
                            on_error=on_error,
                            split=split,
                        )
                    ):
                        if isinstance(row, str):
                            row = {"text": row}
                        if not isinstance(row, Mapping):
                            if on_error == "raise":
                                raise DataError(f"{p} row {i} is not an object")
                            if on_error == "skip":
                                continue
                            row = {
                                "_ingestion_error": f"{p} row {i} is not an object",
                                "_raw": row,
                            }
                        row = dict(row)
                        row.setdefault(
                            "_provenance", {"source": str(p.resolve()), "record": i}
                        )
                        yield row

            return TextDataset(
                generate,
                lambda: {
                    "files": [(str(p.resolve()), file_digest(p)) for p in paths],
                    "format": format,
                    "encoding": encoding,
                    "reader": reader,
                    "reader_version": source_id,
                    "on_error": on_error,
                    "split": split,
                },
                finite=not bool(reader),
            )
        if (
            isinstance(source, Path)
            or path.suffix in _SUFFIXES
            or str(source).startswith(("/", "./", "~"))
        ):
            raise FileNotFoundError(path)
        ds = optional("datasets", "data")
        # Resolve a mutable Hub branch/tag once and pin the actual dataset SHA.
        # Local/HF Dataset objects do not make any network request here.
        hub = optional("huggingface_hub", "data")
        resolved_revision = (
            revision
            if str(source) in {"json", "csv", "parquet", "arrow", "text"}
            else hub.HfApi().dataset_info(str(source), revision=revision).sha
        )
        value = ds.load_dataset(
            str(source),
            name,
            split=split,
            revision=resolved_revision,
            data_files=data_files,
            streaming=streaming,
        )
        # Actual resolved HF fingerprint/info is added when supplied by datasets.
        result = load_dataset(
            value,
            split=split,
            source_id={
                "hub": str(source),
                "revision": resolved_revision,
                "config": name,
                "split": split,
                "files": data_files,
            },
        )
        return result
    if isinstance(source, Mapping):
        if split in source and not isinstance(source[split], str):
            return load_dataset(source[split], source_id=source_id)
        if (
            isinstance(source.get("input_ids"), (list, tuple))
            and (not source["input_ids"] or isinstance(source["input_ids"][0], int))
        ) or (
            isinstance(source.get("messages", source.get("conversations")), list)
            and source.get("messages", source.get("conversations"))
            and isinstance(source.get("messages", source.get("conversations"))[0], dict)
        ):
            return TextDataset(lambda: iter([source]), lambda: {"row": source}, count=1)
        if source and all(isinstance(v, (list, tuple)) for v in source.values()):
            sizes = {len(v) for v in source.values()}
            if len(sizes) != 1:
                raise DataError("Column lengths differ")
            n = sizes.pop()
            return TextDataset(
                lambda: ({k: v[i] for k, v in source.items()} for i in range(n)),
                lambda: {"columns": source},
                count=n,
            )
        return TextDataset(lambda: iter([source]), lambda: {"row": source}, count=1)
    module = type(source).__module__.split(".")[0]
    if module == "pandas":
        return TextDataset(
            lambda: (
                dict(zip(source.columns, row))
                for row in source.itertuples(index=False, name=None)
            ),
            lambda: {"pandas": source.to_json(orient="split")},
            count=len(source),
        )
    if module == "polars":
        return TextDataset(
            lambda: source.iter_rows(named=True),
            lambda: {"polars": source.hash_rows().to_list()},
            count=source.height,
        )
    if callable(source):
        if source_id is None:
            raise DataContractError(
                "Repeatable reader factories require source_id including data version"
            )
        return TextDataset(source, {"factory": source_id})
    if isinstance(source, Sequence):
        if source and all(
            isinstance(x, Path)
            or (
                isinstance(x, str)
                and "\n" not in x
                and (_format(x) in _SUFFIXES or x.startswith(("/", "./", "~")))
            )
            for x in source
        ):
            return concatenate(
                *(
                    load_dataset(
                        p,
                        split=split,
                        format=format,
                        encoding=encoding,
                        reader=reader,
                        source_id=source_id,
                        on_error=on_error,
                    )
                    for p in source
                )
            )
        return TextDataset(
            lambda: iter(source), lambda: {"rows": source}, count=len(source)
        )
    if isinstance(source, Iterator):
        used = False

        def once():
            nonlocal used
            if used:
                raise DataContractError(
                    "One-shot iterator was already consumed; use a factory or export a JSONL cache"
                )
            used = True
            yield from source

        return TextDataset(once, {"one_shot": uuid.uuid4().hex}, replayable=False)
    if isinstance(source, Iterable):
        key = source_id or getattr(source, "_fingerprint", None)
        if key is None and module == "datasets" and hasattr(source, "_ex_iterable"):
            from datasets.fingerprint import Hasher

            key = {"hf_iterable": Hasher.hash(source._ex_iterable)}
        if key is None:
            raise DataContractError(
                "Iterable requires source_id/version to support deterministic processing"
            )
        return TextDataset(
            lambda: iter(source),
            {
                "iterable": key,
                "type": f"{type(source).__module__}.{type(source).__name__}",
            },
            count=len(source) if hasattr(source, "__len__") else None,
        )
    raise DataError(f"Unsupported dataset source: {type(source).__name__}")
