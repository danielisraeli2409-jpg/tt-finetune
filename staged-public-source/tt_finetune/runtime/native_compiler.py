"""Compatibility import; implementation lives in the canonical Native engine."""
import sys
from native_engine import bindings as _implementation
sys.modules[__name__] = _implementation
