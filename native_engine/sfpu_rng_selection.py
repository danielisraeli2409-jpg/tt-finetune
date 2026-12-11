"""Compose the original pairing proof and word-qualified SFPU recognizers."""

from copy import deepcopy
from functools import partial

from native_engine.original_optimizer_loader import original_module


def recognize(operation, *, recognize_paired=None):
    if recognize_paired is None:
        recognize_paired = original_module("prepare_sfpu_model_rng_6198").parent.recognize
    spec = recognize_paired(operation)
    if spec is not None or operation['type_type'] != 'GenericOp':
        return spec
    kernels = operation['type']['program']['kernels']
    if len(kernels) != 3:
        return None
    try:
        normalized = original_module("prepare_paired_threefry_738").paired(kernels[0]['source'])
    except AssertionError:
        # Pairing's literal geometry/coordinate preconditions were not met.
        return None
    if normalized is None:
        return None
    candidate = deepcopy(operation)
    candidate['type']['program']['kernels'][0]['source'] = normalized[0]
    return recognize_paired(candidate)


if __name__ == '__main__':
    original = original_module("prepare_sfpu_model_rng_6198")
    original.parent.recognize = partial(recognize, recognize_paired=original.parent.recognize)
    original.parent.__file__ = __file__
    original.parent.main()
