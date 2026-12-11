"""Internal execution policy for the existing rectangular attention kernels.

These packaged mechanisms have component and experimental Native4 evidence.
They are not automatically selected or promoted to production qualification.
The default factory returns the original plan, including its cache identity.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path

from .attention_mask_page_cache import cache_mask_pages, cache_backward_mask_pages
from .query_chunk_output_schedule import output_grid, schedule
from .query_reader_complete_overwrite import transform as skip_overwritten_clears
from .query_reader_invariant_l1 import transform as reuse_invariant_reads
from .tt_lang_two_axis_query_chunk import (
    QueryChunkForwardPlan, QueryChunkBackwardPlan, query_chunk_head_grid,
    build_query_chunk, PHASES)


@dataclass(frozen=True)
class QueryChunkExecutionPolicy:
    output_rows: bool = False
    reuse_mask_pages: bool = False
    reader_transport: str = "original"

    def __post_init__(self):
        if type(self.output_rows) is not bool or type(self.reuse_mask_pages) is not bool:
            raise ValueError('query execution policy requires explicit Boolean selections')
        if self.reader_transport not in ("original", "full_overwrite", "invariant_l1"):
            raise ValueError("Unknown query-chunk reader transport")
        if self.reader_transport == "invariant_l1" and not self.output_rows:
            raise ValueError("Invariant query-chunk reads require private output-row ownership")

    @property
    def selected(self):
        return self.output_rows or self.reuse_mask_pages or self.reader_transport != "original"

    def provenance(self):
        return dict(output_rows=self.output_rows, reuse_mask_pages=self.reuse_mask_pages,
            reader_transport=self.reader_transport,
            selection='explicit_internal_kernel_policy', numerical_accepted=False,
            default_selected=False, separate_execution_engine=False,
            reference_math_precision_RNG_and_optimizer_unchanged=True,
            complete_physical_and_lifecycle_qualification='PENDING')


_worker_policy = ContextVar("query_chunk_worker_policy", default=None)
_worker_builder = ContextVar("query_chunk_worker_builder", default=None)


@contextmanager
def query_chunk_execution_scope(policy, *, operation_cache_size=None):
    """Bind one typed policy through construction and lazy device preparation."""
    if not isinstance(policy, QueryChunkExecutionPolicy):
        raise ValueError("Query-chunk worker scope requires its typed execution policy")
    if operation_cache_size is not None and (
            type(operation_cache_size) is not int or operation_cache_size <= 0):
        raise ValueError("Query-chunk wrapper cache needs a positive bounded slot count")
    build = (None if operation_cache_size is None else
             lru_cache(maxsize=operation_cache_size)(_build_query_chunk_execution))
    token = _worker_policy.set(policy)
    builder_token = _worker_builder.set(build)
    try:
        yield build
    finally:
        _worker_builder.reset(builder_token)
        _worker_policy.reset(token)


def current_query_chunk_execution_policy():
    return _worker_policy.get()


class _ExecutionPlan:
    def __post_init__(self):
        super().__post_init__()
        QueryChunkExecutionPolicy(self.output_rows, self.reuse_mask_pages, self.reader_transport)

    @property
    def core_grid(self):
        return output_grid(self) if self.output_rows else query_chunk_head_grid(self.geometry)

    def program(self):
        result = super().program()
        if self.output_rows:
            result = schedule(result, self)
        if self.reuse_mask_pages:
            transform = cache_backward_mask_pages if isinstance(self, QueryChunkBackwardPlan) else cache_mask_pages
            result, proof = transform(result)
            if not proof['eligible']:
                raise ValueError('mask-page reuse is unqualified for this original integer mask geometry')
        if self.reader_transport != "original":
            result = skip_overwritten_clears(self, result)
        if self.reader_transport == "invariant_l1":
            result = reuse_invariant_reads(self, result)
        return result

    def identity(self):
        original = super().identity()
        root = Path(__file__).resolve().parent
        sources = ('tt_lang_query_chunk_execution.py', 'query_chunk_output_schedule.py',
                   'attention_mask_page_cache.py', 'query_reader_complete_overwrite.py',
                   'query_reader_invariant_l1.py')
        hashes = ''.join(hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources)
        return hashlib.sha256((original+hashes).encode()).hexdigest()


@dataclass(frozen=True)
class QueryChunkForwardExecutionPlan(_ExecutionPlan, QueryChunkForwardPlan):
    output_rows: bool = False
    reuse_mask_pages: bool = False
    reader_transport: str = "original"


@dataclass(frozen=True)
class QueryChunkBackwardExecutionPlan(_ExecutionPlan, QueryChunkBackwardPlan):
    output_rows: bool = False
    reuse_mask_pages: bool = False
    reader_transport: str = "original"


def query_chunk_execution_plan(geometry, phase='forward', *, policy=None):
    if policy is None:
        policy = QueryChunkExecutionPolicy()
    if not isinstance(policy, QueryChunkExecutionPolicy):
        raise ValueError('query execution selection needs its explicit typed kernel policy')
    if phase not in ('forward', *PHASES):
        raise ValueError('unknown query-chunk execution phase')
    if not policy.selected:
        return QueryChunkForwardPlan(geometry) if phase == 'forward' else QueryChunkBackwardPlan(geometry, phase)
    options = dict(output_rows=policy.output_rows, reuse_mask_pages=policy.reuse_mask_pages,
                   reader_transport=policy.reader_transport)
    return (QueryChunkForwardExecutionPlan(geometry, **options) if phase == 'forward' else
            QueryChunkBackwardExecutionPlan(geometry, phase, **options))


def build_query_chunk_execution(plan):
    build = _worker_builder.get()
    return (build if build is not None else _build_query_chunk_execution)(plan)


def _build_query_chunk_execution(plan):
    if isinstance(plan, (QueryChunkForwardExecutionPlan, QueryChunkBackwardExecutionPlan)):
        # Frontend/backend custom-call attributes alone are not an XLA cache
        # identity. Reuse the established arithmetic-free named identity hook.
        from ..runtime.custom_call_identity import install_native_semantic_identity
        install_native_semantic_identity()
    return build_query_chunk(plan)
