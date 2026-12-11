"""Captured cache-reference lifetime, independent of module attention math.

Only the actual two-axis module-QK owner advertises this enclosing layer
capability. It uses the preexisting complete layer tensor boundary. Saved
checkpoints and returned gradients remain strong references; no whole-layer
checkpoint/rematerialization protocol is selected by this storage policy.
"""
import os

from .public_training_memory_policy import selected_training_storage

ENVIRONMENT='TT_FINETUNE_MODULE_CACHE_STORAGE'
PERSISTENT='persistent_v1'
COMPLETED='completed_layer_cache_v1'
CONTRACT='public_two_axis_module_completed_layer_cache_lifetimes_v2'


def selected_module_cache_storage():
    policy=selected_training_storage(ENVIRONMENT,PERSISTENT)
    if policy not in (PERSISTENT,COMPLETED):
        raise ValueError('unknown module destination cache storage policy')
    return policy
