"""Optional wall clocks around existing streamed training boundaries."""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter


_observer = ContextVar("streamed_phase_attribution", default=None)


@contextmanager
def phase_attribution(enabled):
    observations = []
    pending = defaultdict(lambda: [0, 0.0])
    token = _observer.set((observations, pending) if enabled else None)
    try:
        yield observations
    finally:
        _observer.reset(token)


def _ignore_phase(_):
    pass


def phase_clock(region):
    state = _observer.get()
    if state is None:
        return _ignore_phase
    _, pending = state
    start = perf_counter()

    def record(stage):
        nonlocal start
        end = perf_counter()
        sample = pending[f"{region}.{stage}"]
        sample[0] += 1
        sample[1] += end - start
        start = end

    return record


def record_completed_backward():
    state = _observer.get()
    if state is not None:
        observations, pending = state
        if pending:
            observations.append({name: dict(calls=calls, seconds=elapsed)
                                 for name, (calls, elapsed) in pending.items()})
        pending.clear()
