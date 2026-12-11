"""Original parent-only Native preload lifetime; no numerical/runtime changes."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re


@contextmanager
def parent_only_runtime_preload(library, runtime_identity, *, receipt):
    """The exact runtime is already loaded and verified before this boundary.

    Compiler children do not use the Native numerical interposers. Keep the
    parent's live CDLL and every other qualified SDK preload. Restore the full
    environment after completion/failure for subsequent persistent requests.
    """
    path = Path(runtime_identity['path']).resolve(strict=True)
    if not getattr(library, '_handle', 0) or Path(library._name).resolve(strict=True) != path:
        raise ValueError('Compiler environment requires the actual loaded Native owner')
    before = os.environ.get('LD_PRELOAD')
    entries = [x for x in re.split(r'[:\s]+', before or '') if x]
    removed = [x for x in entries if Path(x).resolve() == path]
    if not removed:
        raise ValueError('Verified Native preload missing before compiler isolation')
    kept = [x for x in entries if Path(x).resolve() != path]
    try:
        if kept:
            os.environ['LD_PRELOAD'] = ':'.join(kept)
        else:
            os.environ.pop('LD_PRELOAD', None)
        with Path(receipt).open('x') as stream:
            json.dump(dict(contract='PARENT_ONLY_LOADED_NATIVE_RUNTIME_V1',
                runtime=runtime_identity, live_parent_library_retained=True,
                compiler_children_inherit_native_runtime=False,
                other_qualified_preloads_preserved=kept,
                environment_restored_after_terminal_completion_or_failure=True,
                numerical_program_compiler_options_and_runtime_unchanged=True), stream, indent=2)
        yield
    finally:
        if before is None:
            os.environ.pop('LD_PRELOAD', None)
        else:
            os.environ['LD_PRELOAD'] = before
