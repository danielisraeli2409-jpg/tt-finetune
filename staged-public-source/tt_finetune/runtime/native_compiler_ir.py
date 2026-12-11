"""Compatibility import; implementation lives in the canonical Native engine."""
import sys
from native_engine import structural as _implementation
sys.modules[__name__] = _implementation
