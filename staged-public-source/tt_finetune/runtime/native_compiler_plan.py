"""Compatibility exports for the single canonical Source input/owner implementation."""
from native_engine.source_inputs import *
from native_engine.ownership import owned_program
from native_engine import source_inputs as _source_inputs


def __getattr__(name):
    # Preserve existing internal helper imports through the compatibility name.
    return getattr(_source_inputs, name)
