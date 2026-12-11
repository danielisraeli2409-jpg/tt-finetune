"""Stable identities for numerical scalars embedded in native programs."""

from __future__ import annotations

import hashlib
import struct


def scale_fingerprint(value: float) -> str:
    """Identify the exact Python scalar used to specialize a native owner."""

    payload = struct.pack("<d", float(value))
    return hashlib.sha256(payload).hexdigest()[:12]


__all__ = ["scale_fingerprint"]
