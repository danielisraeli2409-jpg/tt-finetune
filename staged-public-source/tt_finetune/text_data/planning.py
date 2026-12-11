"""Bounded CPU sequence planning and exact consumer-cursor resume."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
from queue import Queue, Full
from threading import Event, Thread

from .core import (
    VERSION,
    DataError,
    DataContractError,
    dumps,
    EngineIntegrationError,
    identity,
    write_json,
    processing_identity,
)
from .sources import TextDataset, load_dataset
from .tokenization import TokenizedSample, padding_token_id, tokenize_record, tokenizer_identity
from .loader_workers import (resolve_worker_policy, OrderedCollationWorkers,
    bounded_groups, synchronous_collation)


def bounded_map(function, source, workers=0, queue_size=4):
    if workers < 1:
        yield from map(function, source)
        return
    source = iter(source)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tt-text") as pool:
        pending = deque()
        try:
            for _ in range(max(workers, queue_size)):
                try:
                    pending.append(pool.submit(function, next(source)))
                except StopIteration:
                    break
            while pending:
                yield pending.popleft().result()
                try:
                    pending.append(pool.submit(function, next(source)))
                except StopIteration:
                    pass
        finally:
            for future in pending:
                future.cancel()


def prefetch(source, capacity=2):
    """Bounded producer; state belongs to the consumer, not this queue."""
    if capacity <= 0:
        yield from source
        return
    queue, stopped = Queue(capacity), Event()

    def put(value):
        while not stopped.is_set():
            try:
                queue.put(value, timeout=0.05)
                return True
            except Full:
                pass
        return False

    def produce():
        try:
            for value in source:
                if not put((True, value)):
                    break
        except BaseException as error:
            put((False, error))
        finally:
            put((True, None))
            close = getattr(source, "close", None)
            if close:
                close()

    thread = Thread(target=produce, name="tt-text-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            success, value = queue.get()
            if not success:
                raise value
            if value is None:
                break
            yield value
    finally:
        stopped.set()
        thread.join(timeout=5)


def _slice(sample, start, end, *, consumed_until=0):
    labels = sample.labels[start:end].copy()
    for i in range(min(len(labels), max(0, consumed_until - start))):
        labels[i] = -100
    return TokenizedSample(
        sample.input_ids[start:end],
        labels,
        sample.attention_mask[start:end],
        None if sample.position_ids is None else sample.position_ids[start:end],
        None if sample.segment_ids is None else sample.segment_ids[start:end],
        sample.provenance,
        {
            **sample.metadata,
            "source_range": [start, end],
            "original_length": len(sample.input_ids),
        },
    )


def split_sample(sample, max_length, config):
    n = len(sample.input_ids)
    if config.position_policy == "document" and sample.position_ids is None:
        sample.position_ids = list(range(n))
    if n <= max_length:
        yield sample
        return
    if config.packing_strategy == "wrapped" and config.long_documents in {
        "truncate",
        "split",
    }:
        for start in range(0, n, max_length):
            yield _slice(sample, start, min(n, start + max_length))
        return
    policy = config.long_documents
    if config.packing_strategy == "bfd_split" and policy == "truncate":
        policy = "split"
    if policy == "error" or (policy == "truncate" and not config.truncation):
        raise DataError(f"Sample of {n} tokens exceeds {max_length}")
    if policy == "truncate":
        start = n - max_length if config.truncation_side == "left" else 0
        result = _slice(sample, start, start + max_length)
        result.metadata["truncated_tokens"] = n - max_length
        if not any(x != -100 for x in result.labels[1:]):
            if config.fully_masked == "drop":
                return
            raise DataError("Truncation removed all supervised causal targets")
        yield result
        return
    stride = (
        config.window_stride
        if policy == "sliding" and config.window_stride
        else max_length - 1
    )
    if not 1 <= stride < max_length:
        raise DataError(
            "Window stride must be in [1, max_length-1] to retain next-token context"
        )
    consumed = 0
    for start in range(0, n, stride):
        end = min(n, start + max_length)
        result = _slice(sample, start, end, consumed_until=consumed)
        if any(x != -100 for x in result.labels[1:]):
            yield result
        consumed = end
        if end == n:
            break


def _combine(samples, *, isolated):
    ids, labels, masks, positions, segments = [], [], [], [], []
    segment_count = 0
    for index, sample in enumerate(samples):
        labels_part = sample.labels.copy()
        if isolated and labels_part:
            labels_part[0] = -100
        positions.extend(
            sample.position_ids
            if sample.position_ids is not None
            else range(len(sample.input_ids))
            if isolated
            else range(len(ids), len(ids) + len(sample.input_ids))
        )
        ids.extend(sample.input_ids)
        labels.extend(labels_part)
        masks.extend(sample.attention_mask)
        if isolated:
            # Preserve actual nested/pretokenized segment equivalence while
            # giving every input row its own disjoint segment namespace.
            local_segments = (sample.segment_ids if sample.segment_ids is not None
                              else [0] * len(sample.input_ids))
            remap = {}
            for segment in local_segments:
                if segment not in remap:
                    remap[segment] = segment_count
                    segment_count += 1
                segments.append(remap[segment])
        else:
            # Continuous packing deliberately retains provenance without
            # imposing attention boundaries between the original rows.
            segments.extend([index] * len(sample.input_ids))
    return TokenizedSample(
        ids,
        labels,
        masks,
        positions,
        segments,
        [s.provenance for s in samples],
        {
            "packed_lengths": [len(s.input_ids) for s in samples],
            "attention_boundary": "isolated" if isolated else "continuous",
        },
    )


def pack_samples(samples, length, config):
    from ..data_pipeline import best_fit_pack_indices

    strategy = config.packing_strategy
    if strategy is None:
        yield from samples
        return
    isolated = config.packing_boundary == "isolated"
    if strategy == "wrapped":
        parts, used = [], 0
        for sample in samples:
            start = 0
            while start < len(sample.input_ids):
                size = min(length - used, len(sample.input_ids) - start)
                parts.append(_slice(sample, start, start + size))
                start += size
                used += size
                if used == length:
                    yield _combine(parts, isolated=isolated)
                    parts, used = [], 0
        if parts:
            yield _combine(parts, isolated=isolated)
        return
    source = iter(samples)
    while window := list(itertools.islice(source, config.packing_buffer_size)):
        order = sorted(range(len(window)), key=lambda i: (-len(window[i].input_ids), i))
        groups = best_fit_pack_indices(
            [len(s.input_ids) for s in window], length, order=order
        )
        for group in groups:
            yield _combine([window[i] for i in group], isolated=isolated)


def segment_isolation_required(batch):
    """Honor actual supplied segments unless continuous packing was requested."""
    return batch.boundary == "isolated" or (
        batch.boundary != "continuous" and any(
            len({segment for live, segment in zip(mask, segments, strict=True) if live}) > 1
            for mask, segments in zip(batch.attention_mask, batch.segment_ids, strict=True)
        )
    )


@dataclass
class TextBatch:
    input_ids: list[list[int]]
    labels: list[list[int]]
    attention_mask: list[list[int]]
    position_ids: list[list[int]]
    segment_ids: list[list[int]]
    provenance: list
    lengths: list[int]
    optimizer_step: int
    accumulation_index: int
    boundary: str

    def to_dict(self):
        return asdict(self)

    def attention_allowed(self, batch, query, key):
        """Compact causal/block-causal mask predicate; never allocates S×S."""
        return bool(
            self.attention_mask[batch][query]
            and self.attention_mask[batch][key]
            and key <= query
            and (
                self.boundary == "continuous"
                or self.segment_ids[batch][query] == self.segment_ids[batch][key]
            )
        )


def collate(samples, *, length, config, pad_id, batch_index, accumulation):
    actual = max(len(s.input_ids) for s in samples)
    physical = length if config.padding == "fixed" else actual
    if config.sequence_buckets:
        physical = next(
            (b for b in sorted(config.sequence_buckets) if b >= actual), None
        )
        if physical is None:
            raise DataError("No configured sequence bucket fits the batch")
    multiple = config.pad_to_multiple_of
    physical = math.ceil(physical / multiple) * multiple
    if any(len(s.input_ids) != physical for s in samples) and (
        type(pad_id) is not int or pad_id < 0
    ):
        raise DataError(
            "Padding requires an existing tokenizer PAD or EOS token ID"
        )
    fields = {
        k: []
        for k in (
            "input_ids",
            "labels",
            "attention_mask",
            "position_ids",
            "segment_ids",
        )
    }
    for sample in samples:
        n = len(sample.input_ids)
        position, default_positions = 0, []
        for mask in sample.attention_mask:
            default_positions.append(max(0, position if mask else position - 1))
            position += bool(mask)
        for key, values, pad in (
            ("input_ids", sample.input_ids, pad_id),
            ("labels", sample.labels, -100),
            ("attention_mask", sample.attention_mask, 0),
            (
                "position_ids",
                sample.position_ids
                if sample.position_ids is not None
                else default_positions,
                0,
            ),
            (
                "segment_ids",
                sample.segment_ids if sample.segment_ids is not None else [0] * n,
                0,
            ),
        ):
            fields[key].append(list(values) + [pad] * (physical - n))
    return TextBatch(
        **fields,
        provenance=[s.provenance for s in samples],
        lengths=[len(s.input_ids) for s in samples],
        optimizer_step=batch_index // accumulation,
        accumulation_index=batch_index % accumulation,
        boundary=config.packing_boundary if config.packing_strategy else "single",
    )


class PreparedData:
    """One public CPU preparation plan, usable independently or via TTTrainer.

    Resume replays deterministic bounded transforms to the saved consumer cursor
    and verifies the entire consumed prefix. This is O(cursor) CPU work, O(1)
    dataset memory; it never persists live generator/thread state.
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        config=None,
        *,
        max_seq_length=None,
        batch_size=1,
        gradient_accumulation_steps=1,
        shuffle=False,
        drop_last=None,
        sample_limit=None,
        token_limit=None,
    ):
        from ..config import DataConfig

        self.config = DataConfig.from_object(config)
        if max_seq_length is not None and self.config.max_seq_length is not None and max_seq_length != self.config.max_seq_length:
            raise DataError("Preparation max_seq_length conflicts with DataConfig.max_seq_length")
        max_seq_length = max_seq_length if max_seq_length is not None else self.config.max_seq_length or 128
        if drop_last is not None and self.config.drop_last is not None and drop_last != self.config.drop_last:
            raise DataError("Preparation drop_last conflicts with DataConfig.drop_last")
        drop_last = drop_last if drop_last is not None else bool(self.config.drop_last)
        from ..api_config import evolve, supplied
        self.config = evolve(self.config, max_seq_length=max_seq_length, drop_last=drop_last)
        self.dataset = load_dataset(dataset)
        if self.config.formatting_func is not None:
            if self.config.loss not in {None,"causal"}:
                raise DataError("Text formatting_func conflicts with non-causal loss masking")
            formatter = self.config.formatting_func
            def format_row(row):
                value = formatter(row)
                if not isinstance(value, str) or not value: raise DataError("formatting_func must return nonempty text")
                return {**row, "text": value}
            self.dataset = self.dataset.map(format_row, fingerprint=self.config.formatting_id)
            self.config = evolve(self.config, format="text", loss="causal", assistant_only_loss=False)
        self.tokenizer = (
            tokenizer.load()
            if type(tokenizer).__name__ == "TokenizerHandle"
            else tokenizer
        )
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.accumulation = gradient_accumulation_steps
        self.shuffle, self.drop_last = shuffle, drop_last
        self.sample_limit, self.token_limit = (
            sample_limit if sample_limit is not None else self.config.sample_limit,
            token_limit,
        )
        if (
            any(
                type(v) is not int
                for v in (max_seq_length, batch_size, gradient_accumulation_steps)
            )
            or min(max_seq_length, batch_size, gradient_accumulation_steps) < 1
            or max_seq_length < 2
        ):
            raise DataError(
                "Sequence length >=2, batch size and accumulation >=1 are required"
            )
        if (
            sample_limit is not None
            and (type(sample_limit) is not int or sample_limit < 0)
            or token_limit is not None
            and (type(token_limit) is not int or token_limit < 0)
        ):
            raise DataError("Limits must be nonnegative")
        self._tokenizer_identity = tokenizer_identity(self.tokenizer)

    @property
    def contract(self):
        from .templates import template_registry

        template = self.config.chat_template
        registry_item = template_registry().get(template) if template else None
        return {
            "version": VERSION,
            "processing_implementation": processing_identity(),
            "source": self.dataset.fingerprint,
            "tokenizer": self._tokenizer_identity,
            "config": {k:v for k,v in asdict(self.config).items() if k != "formatting_func"},
            "template_content": registry_item.get("sha256") if registry_item else None,
            "max_seq_length": self.max_seq_length,
            "batch_size": self.batch_size,
            "accumulation": self.accumulation,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "sample_limit": self.sample_limit,
            "token_limit": self.token_limit,
            "labels": "unshifted_causal_v1",
        }

    @property
    def fingerprint(self):
        return identity(self.contract)

    def worker_policy(self):
        """Resolve actual CPU/prefetch limits, not measured utilization or RSS."""
        return resolve_worker_policy(self.config,batch_size=self.batch_size,max_seq_length=self.max_seq_length)

    def samples(self, *, epoch=0):
        yield from self._samples(epoch=epoch,workers=self.worker_policy()['tokenization_workers'])

    def _samples(self, *, epoch, workers):
        source = self.dataset
        if self.sample_limit is not None:
            source = source.take(self.sample_limit)
        if self.shuffle:
            source = source.shuffle(
                self.config.seed + epoch, self.config.shuffle_buffer_size
            )
        if workers > 8:
            raise DataError(
                "CPU tokenization is bounded to 8 workers; shard externally for larger preprocessing jobs"
            )
        tokens = 0
        report = {"loaded_records": 0, "dropped_records": 0, "errors": [], "actual_tokenization_worker_limit":workers}
        self.last_preparation_report = report

        def encode(row):
            try:
                return tokenize_record(row, self.tokenizer, self.config), None
            except (DataError, KeyError, TypeError) as error:
                if self.config.invalid_records == "error":
                    raise
                return None, {"source": row.get("_provenance"), "error": str(error)}

        encoded=bounded_map(encode, source, workers, max(2, workers * 2))
        try:
            for sample, error in encoded:
                report["loaded_records"] += 1
                if sample is None:
                    report["dropped_records"] += 1
                    if error and len(report["errors"]) < 20:
                        report["errors"].append(error)
                    continue
                for part in split_sample(sample, self.max_seq_length, self.config):
                    if (
                        self.token_limit is not None
                        and tokens + len(part.input_ids) > self.token_limit
                    ):
                        return
                    tokens += len(part.input_ids)
                    yield part
        finally:
            encoded.close()

    def _batch_groups(self, epoch, policy):
        samples=self._samples(epoch=epoch,workers=policy['tokenization_workers'])
        source=iter(pack_samples(samples,self.max_seq_length,self.config))
        try:
            index = 0
            while window := list(
                itertools.islice(
                    source,
                    max(
                        self.batch_size,
                        self.config.packing_buffer_size
                        if self.config.sequence_bucketing is True
                        else self.batch_size,
                    ),
                )
            ):
                if self.config.sequence_bucketing is True:
                    window.sort(key=lambda s: len(s.input_ids))
                for start in range(0, len(window), self.batch_size):
                    group = window[start : start + self.batch_size]
                    if len(group) < self.batch_size and self.drop_last:
                        continue
                    yield index,tuple(group)
                    index += 1
        finally:
            try:source.close()
            finally:samples.close()

    def _collate_group(self, item):
        index,group=item
        return collate(group,length=self.max_seq_length,config=self.config,
            pad_id=padding_token_id(self.tokenizer),batch_index=index,
            accumulation=self.accumulation)

    def _cursor_batches(self, epoch, *, max_batches=None):
        policy=self.worker_policy()
        self.last_worker_policy=dict(policy)
        groups=bounded_groups(self._batch_groups(epoch,policy),max_batches)
        workers=policy['effective_dataloader_workers']
        stream=(OrderedCollationWorkers(self._collate_group,groups,workers=workers,
            capacity=policy['total_inflight_collation_job_bound'])if workers else
            synchronous_collation(self._collate_group,groups))
        return stream,policy

    def _batches(self, epoch=0):
        stream,_=self._cursor_batches(epoch)
        try:yield from stream
        finally:stream.close()

    def _bounded_batches(self, epoch, *, max_batches):
        # Archive staging bounds groups BEFORE speculative collation, so
        # dataloader_workers cannot over-read an additional one-shot batch.
        stream,_=self._cursor_batches(epoch,max_batches=max_batches)
        try:yield from stream
        finally:stream.close()

    def batches(self, *, epoch=None, state=None):
        if state is not None and not isinstance(state, dict):
            raise DataContractError("CPU cursor checkpoint must be a mapping")
        if epoch is None:
            epoch = state.get("epoch", 0) if state is not None else 0
        if type(epoch) is not int or epoch < 0:
            raise DataContractError("Invalid data epoch")
        if tokenizer_identity(self.tokenizer) != self._tokenizer_identity:
            raise DataContractError(
                "Tokenizer mutated after planning; create a new data plan"
            )
        return BatchCursor(self, epoch=epoch, state=state)

    def validate_engine(self, capabilities=()):
        required = {"pretokenized_labels_v1"}
        if self.config.packing_strategy and self.config.packing_boundary == "isolated":
            required.add("block_causal_segments_v1")
        if self.config.padding == "dynamic" or self.config.sequence_buckets:
            required.add("dynamic_sequence_geometry_v1")
        if self.batch_size > 1:
            required.add("physical_batch_v1")
        missing = required - set(capabilities)
        if missing:
            raise EngineIntegrationError(
                "CPU preparation complete; execution integration pending: "
                + ", ".join(sorted(missing))
            )

    def export(self, path, *, max_bytes=1024**3, overwrite=False):
        source = TextDataset(
            lambda: (s.to_dict() for s in self.samples()),
            self.fingerprint,
            replayable=self.dataset.replayable,
        )
        return source.export(path, max_bytes=max_bytes, overwrite=overwrite)

    def as_training_dataset(self, *, max_samples=None):
        """Bridge to the existing JSONL loader, without claiming qualification.

        Use DataConfig(format='pretokenized', packing=False,
        append_eos_token=False) on the trainer. Engine-side streaming and packed
        block attention are intentionally not inferred from CPU support.
        """
        if self.config.packing_strategy and self.config.packing_boundary == "isolated":
            raise EngineIntegrationError(
                "Prepared packing requires explicit engine attention/position integration"
            )
        if not self.dataset.replayable or (
            not self.dataset.finite
            and max_samples is None
            and self.sample_limit is None
        ):
            raise EngineIntegrationError(
                "Existing training loader needs a bounded source; supply max_samples or a finite materialized source"
            )
        plan_id = self.fingerprint

        def rows():
            source = pack_samples(self.samples(), self.max_seq_length, self.config)
            if max_samples is not None:
                source = itertools.islice(source, max_samples)
            for sample in source:
                result = sample.to_dict()
                if (
                    self.config.packing_strategy
                    and self.config.packing_boundary == "continuous"
                ):
                    result.pop("segment_ids", None)
                result["_data_plan_fingerprint"] = plan_id
                yield result

        return TextDataset(
            rows,
            {"prepared": plan_id, "max_samples": max_samples},
            count=None,
            finite=True,
        )

    def native_inputs(self, contract, *, steps, auxiliary_inputs=None, epoch=0, state=None):
        """Bind this data plan to an already prepared Native program.

        This is a data adapter, not hardware admission or a new execution mode.
        The engine must independently qualify the program and its capabilities.
        Preparing inputs never advances the committed checkpoint cursor.
        """
        from ..runtime.native_prepared_data import PreparedNativeInputs

        return PreparedNativeInputs(
            self, contract, steps=steps, auxiliary_inputs=auxiliary_inputs,
            epoch=epoch, state=state,
        )

    def inspect(self, **kwargs):
        from .inspection import inspect_dataset

        result=inspect_dataset(self, **kwargs)
        result['cpu_worker_policy']=self.worker_policy()
        return result

    def cache(self, directory, *, max_bytes=1024**3):
        """Content-checked, process-locked bounded JSONL cache; no auto eviction."""
        import fcntl
        from .core import file_digest

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        fingerprint = self.fingerprint
        output, manifest = (
            directory / f"{fingerprint}.jsonl",
            directory / f"{fingerprint}.json",
        )
        # One directory writer lock also serializes quota decisions across
        # different keys, preventing concurrent writers exceeding the quota.
        with (directory / ".cache.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if manifest.exists() and output.exists():
                saved = json.loads(manifest.read_text())
                if saved["fingerprint"] != fingerprint or saved[
                    "sha256"
                ] != file_digest(output):
                    raise DataContractError("Cache content identity changed")
                return output
            total = sum(p.stat().st_size for p in directory.iterdir() if p.is_file())
            # Recover only this cache key's own interrupted atomic writes while
            # holding its exclusive writer lock.
            for partial in directory.glob(f".{output.name}.*.partial"):
                total -= partial.stat().st_size
                partial.unlink()
            manifest_payload = {
                "fingerprint": fingerprint,
                "sha256": "0" * 64,
                "contract": self.contract,
            }
            reserve = len(dumps(manifest_payload).encode()) + 1
            if output.exists():
                total -= output.stat().st_size
            if total + reserve >= max_bytes:
                raise DataError("Cache directory quota exhausted")
            self.export(output, max_bytes=max_bytes - total - reserve, overwrite=True)
            write_json(
                manifest,
                {
                    "fingerprint": fingerprint,
                    "sha256": file_digest(output),
                    "contract": self.contract,
                },
            )
        return output


class BatchCursor:
    def __init__(self, plan, *, epoch=0, state=None):
        self.plan = plan
        self.epoch, self.cursor = epoch, 0
        self.prefix = "0" * 64
        self.fingerprint = plan.fingerprint
        self._pending_batch = None
        self._at_end = False
        factory=getattr(plan,'_cursor_batches',None)
        if callable(factory):
            stream,self.worker_policy=factory(epoch)
            self._stream=iter(stream)
        else:
            # Sealed Native archives already contain final collated batches.
            # Replay their exact bounded stream; no duplicate collator/pool,
            # reader fanout, speculative source copy or legacy default thread.
            self.worker_policy=dict(execution='PREPARED_FINAL_BATCH_STREAM',
                effective_dataloader_workers=0,loader_prefetch_threads=0)
            self._stream=iter(plan._batches(epoch))
        if state is not None:
            if type(state.get("batch_cursor")) is not int or state["batch_cursor"] < 0:
                self.close()
                raise DataContractError("Invalid checkpoint batch cursor")
            if not plan.dataset.replayable:
                self.close()
                raise DataContractError(
                    "Exact resume requires repeatable source or an explicit cache"
                )
            if (
                state.get("version") != VERSION
                or state.get("fingerprint") != self.fingerprint
                or state.get("epoch") != epoch
            ):
                self.close()
                raise DataContractError(
                    "Dataset/tokenizer/template/processing identity changed; explicitly create a new data plan"
                )
            try:
                for _ in range(state["batch_cursor"]):
                    next(self)
            except StopIteration as error:
                raise DataContractError(
                    "Saved batch cursor exceeds source length"
                ) from error
            if self.prefix != state.get("prefix_sha256"):
                self.close()
                raise DataContractError("Consumed batch prefix differs from checkpoint")

    def __iter__(self):
        return self

    def __next__(self):
        if self._pending_batch is not None:
            batch, self._pending_batch = self._pending_batch, None
        else:
            batch = next(self._stream)
        self.prefix = identity([self.prefix, batch.to_dict()])
        self.cursor += 1
        return batch

    def at_epoch_end(self):
        """Observe exhaustion without consuming or acknowledging another batch.

        Like the existing prefetcher, this may prepare the next CPU data batch.
        The public cursor/prefix changes only when that batch is actually read.
        """
        if self._pending_batch is not None:
            return False
        if not self._at_end:
            try:
                self._pending_batch = next(self._stream)
            except StopIteration:
                self._at_end = True
        return self._at_end

    def state_dict(self):
        return {
            "version": VERSION,
            "fingerprint": self.fingerprint,
            "epoch": self.epoch,
            "batch_cursor": self.cursor,
            "sample_order_prefix": self.prefix,
            "prefix_sha256": self.prefix,
            "optimizer_step": self.cursor // self.plan.accumulation,
            "accumulation_index": self.cursor % self.plan.accumulation,
        }

    def save(self, path):
        write_json(path, self.state_dict())

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def prepare_data(dataset, tokenizer, config=None, **kwargs):
    return PreparedData(dataset, tokenizer, config, **kwargs)
