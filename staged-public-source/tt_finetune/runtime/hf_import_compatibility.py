"""Import-only compatibility for unused retired Transformers exports.

Pinned trusted code can import an old symbol it never consumes. These guards
provide NO execution semantics: construction/forward always reject. Existing
exports, model source, installed dependencies and parameter math are untouched.
"""
from contextlib import contextmanager
from threading import RLock

from torch import nn

_LOCK = RLock()
_REMOVED_EXPORTS = ('SequenceSummary',)


def _unused_export_guard(name):
    class UnsupportedRemovedExport(nn.Module):
        def __init__(self, *args, **kwargs):
            raise NotImplementedError(
                f'Unsupported removed Transformers export consumed: {name}; '
                'import compatibility supplies no execution semantics')

        def forward(self, *args, **kwargs):
            raise NotImplementedError(
                f'Unsupported removed Transformers export consumed: {name}')
    return UnsupportedRemovedExport


@contextmanager
def allow_unused_legacy_imports(*, enabled, namespace=None):
    """Only explicit trusted remote-code loading may enable import guards."""
    if type(enabled) is not bool:
        raise ValueError('Legacy import policy requires an explicit boolean')
    report = dict(policy='unused-retired-transformers-export-guards-v1',
        added_exports=[], execution_semantics_provided=False,
        existing_exports_unchanged=True)
    if not enabled:
        yield report
        return
    if namespace is None:
        from transformers import modeling_utils
        namespace = modeling_utils
    with _LOCK:
        added = {}
        try:
            for name in _REMOVED_EXPORTS:
                if not hasattr(namespace, name):
                    guard = _unused_export_guard(name)
                    setattr(namespace, name, guard)
                    added[name] = guard
            report['added_exports'] = sorted(added)
            yield report
        finally:
            changed = []
            for name, guard in added.items():
                if getattr(namespace, name, None) is guard:
                    delattr(namespace, name)
                else:
                    changed.append(name)
            if changed:
                raise RuntimeError(f'Legacy import guard ownership changed: {changed}')


def load_causal_model_with_import_guards(loader, *args, **kwargs):
    """Preserve the actual HF loader and arguments; record import-only policy."""
    with allow_unused_legacy_imports(enabled=kwargs.get('trust_remote_code', False)) as report:
        result = loader(*args, **kwargs)
    model = result[0] if isinstance(result, tuple) else result
    if report['added_exports']:
        model._tt_hf_import_compatibility = dict(report)
    return result
