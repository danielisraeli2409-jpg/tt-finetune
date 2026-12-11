"""Bounded ordered CPU collation; never fork or copy a model/tokenizer.

Source iteration, formatting, tokenization ordering, packing and bucketing stay
with their single existing owner. Workers receive only an already ordered
sample group and perform stateless collation. The consumer alone commits the
cursor. ``prefetch_batches`` bounds TOTAL submitted collation jobs, including
running jobs; an explicit worker count is an upper concurrency limit.
"""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import math
import os
import struct
import sys


def available_cpus():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def resolve_worker_policy(config, *, batch_size, max_seq_length):
    cpus = available_cpus()
    requested_tokens = config.tokenization_workers
    requested_loader = config.dataloader_workers
    capacity = config.prefetch_batches
    token_workers = min(2, cpus) if requested_tokens == 'auto' else int(requested_tokens)
    loader_limit = (min(2, max(0, cpus-token_workers)) if requested_loader == 'auto'
                    else int(requested_loader))
    effective_loader = min(loader_limit, capacity, cpus)
    if requested_tokens == 'auto' and requested_loader != 'auto':
        token_workers = min(2, max(0, cpus-effective_loader))
    inflight = capacity if effective_loader else 1
    logical_bound = max(max_seq_length, max(config.sequence_buckets or (0,)))
    physical = math.ceil(logical_bound/config.pad_to_multiple_of)*config.pad_to_multiple_of
    # Token-container estimate, not an RSS/admission/allocator observation.
    # Count input groups AND returned fields independently; do not grant Python
    # int/list alias credits. Arbitrary provenance and tokenizer buffers are
    # deliberately excluded rather than claimed covered by this number.
    pointer = struct.calcsize('P')
    cell = max(64, sys.getsizeof(2**63-1)+pointer)
    batch_fields = 5*(sys.getsizeof([])+batch_size*(pointer+sys.getsizeof([])+physical*cell))
    return dict(contract='ORDERED_STATELESS_CPU_COLLATION_WORKERS_V1',
        requested_tokenization_workers=requested_tokens, requested_dataloader_workers=requested_loader,
        available_CPU_affinity_slots=cpus, tokenization_workers=token_workers,
        requested_loader_concurrency_limit=loader_limit, effective_dataloader_workers=effective_loader,
        loader_prefetch_threads=0, total_inflight_collation_job_bound=inflight,
        inflight_bound_includes_running_and_ready=True,
        prefetch_batches=capacity, maximum_collation_physical_sequence_bound=physical,
        scope='RESOLVED_LIMITS_NOT_MEASURED_THREAD_UTILIZATION',
        execution='CALLER_SYNCHRONOUS' if not effective_loader else 'ORDERED_COLLATION_THREAD_POOL',
        source_iteration='SINGLE_CALLER_OWNER', cursor_commit='CONSUMER_ONLY',
        fork_or_model_or_tokenizer_copies=False,
        token_field_container_reserve_estimate_bytes=2*inflight*batch_fields,
        reserve_scope='INPUT_AND_OUTPUT_TOKEN_FIELD_CONTAINERS_ASSUMING_INT64_VALUES;NOT_RSS_OR_TOTAL_HOST_PEAK',
        provenance_tokenizer_packing_and_tokenization_buffers_NOT_included=True,
        CPU_explicit_tokenization_oversubscription=(token_workers+effective_loader>cpus))


class OrderedCollationWorkers:
    """Single-reader, bounded FIFO futures with deterministic error position."""
    def __init__(self, function, source, *, workers, capacity):
        if (type(workers) is not int or workers <= 0 or type(capacity) is not int or capacity < workers):
            raise ValueError('Collation workers need positive bounded worker/job counts')
        self.function, self.source = function, iter(source)
        self.capacity = capacity
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='tt-data-loader')
        self.pending = deque()
        self.source_done = self.closed = False

    def __iter__(self):
        return self

    def _fill(self):
        while not self.source_done and len(self.pending) < self.capacity:
            try:
                group = next(self.source)
            except StopIteration:
                self.source_done = True
                break
            except Exception as error:
                # A source failure at groupN must not discard valid groups<N
                # merely because speculative work discovered it early.
                failed = Future()
                failed.set_exception(error)
                self.pending.append(failed)
                self.source_done = True
                break
            self.pending.append(self.pool.submit(self.function, group))

    def __next__(self):
        if self.closed:
            raise StopIteration
        try:
            self._fill()
            if not self.pending:
                self.close()
                raise StopIteration
            return self.pending.popleft().result()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        for future in self.pending:
            future.cancel()
        # Actual CPU thread completion, not an inferred DEVICE completion.
        # Collation is stateless bounded library code; no unsafe thread kill.
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()
        close = getattr(self.source, 'close', None)
        if close is not None:
            close()


def bounded_groups(source, limit):
    """Closable exact group bound for sealing one-shot Native archives."""
    try:
        if limit is None:
            yield from source
        else:
            for _ in range(limit):
                try:
                    yield next(source)
                except StopIteration:
                    return
    finally:
        close = getattr(source, 'close', None)
        if close is not None:
            close()


def synchronous_collation(function, source):
    try:
        for group in source:
            yield function(group)
    finally:
        close = getattr(source, 'close', None)
        if close is not None:
            close()
