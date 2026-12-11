"""Callable orchestration extracted from the original Native development engine.

This package owns orchestration, not another compiler or numerical backend.
The original planner and preparation programs remain the implementations.
The development frontend and installed public API import this implementation.
"""

from .orchestration import NativeEngine

__all__ = ["NativeEngine"]
