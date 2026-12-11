"""Pin the optional observer used by this isolated Native diagnostic."""

import hashlib
import os
from pathlib import Path


def diagnostic_preload(base, status, environment):
    if environment.get("TT_FINETUNE_DIAGNOSTIC_CQ_PROGRESS") != "1":
        return base, None
    from .training import DIRECT_BINDING_STATUS
    if status not in {"INTEGRATION_CANDIDATE", "COMPILED_NATIVE_EXECUTION", DIRECT_BINDING_STATUS}:
        raise ValueError("CQ progress diagnostics require an identified Native binding")
    observer = Path(__file__).with_name("cq_progress_probe.so").resolve(strict=True)
    with observer.open("rb") as binary:
        actual = hashlib.file_digest(binary, "sha256").hexdigest()
    if actual != "bd30b320519edd401953e51d42b3ed2067232591d018e46a63ce13a8eff1980e":
        raise ValueError("CQ progress observer identity changed")
    return str(observer) + os.pathsep + base, observer
