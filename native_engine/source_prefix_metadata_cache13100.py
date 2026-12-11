"""Parse immutable descriptor JSON once within one pure prefix-planning call.

All original descriptor, byte-hash and output-equality checks remain in place.
No cache survives the call, validation boundary or postcheck.
"""
from functools import lru_cache
from . import prepare_dynamic_source_prefix_binding12630 as original

def candidate(program,modules,threshold):
    read=original.read
    cached=lru_cache(maxsize=1024)(read)
    original.read=cached
    try:
        return original.candidate(program,modules,threshold)
    finally:
        original.read=read
        cached.cache_clear()
