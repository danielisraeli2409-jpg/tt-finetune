"""Synchronous partition events for an admitted worker. Inactive outside its scope."""
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar("pjrt_fences", default=None)


def observe(event, index=None):
    callback = _active.get()
    if callback is not None:
        callback(event if index is None else f"{event}-{index}")


def observe_partition(elapsed_ns):
    callback = _active.get()
    if callback is not None:
        callback('local-partition-return')
        record = getattr(callback, 'record_partition', None)
        if record is not None:
            record(elapsed_ns)


def rotary_values(sequence, values):
    callback = _active.get()
    if callback is None:
        return values
    return callback.tables(sequence, values)


def current_observer():
    return _active.get()


@contextmanager
def inherit_observer(observer):
    """Autograd can invoke a synchronous VJP on a thread without the caller's context."""
    current = _active.get()
    if current is observer:
        yield
    elif current is not None or observer is None:
        raise ValueError("Backward reached a different worker resource scope")
    else:
        with scope(observer):
            yield


def collecting():
    callback = _active.get()
    return callback is not None and callback.dry


class Collected(BaseException):
    """Unwind the isolated dry worker without publishing a result."""


@contextmanager
def scope(callback):
    if _active.get() is not None:
        raise ValueError("Overlapping worker resource scopes")
    token = _active.set(callback)
    try:
        yield
    finally:
        _active.reset(token)
