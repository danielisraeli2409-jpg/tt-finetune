"""Stable compiler markers for one materialized native normalization owner.

The qualified vendor RMSNorm composite creates a new marker ID on every eager
call. Its arithmetic is unchanged here; retaining the builder makes that ID
stable across the owner's already separated forward/rematerialization graphs.
Distinct owners must have distinct builders. Do not share this object between
owners or remove their existing device-data/materialization boundaries.

Only marker metadata is retained: never inputs, outputs, or saved statistics.
This is compiler identity, not a different normalization or a CPU fallback.
"""
import math

import torch.nn.functional as F


class CompiledRMSNormComposite:
    __slots__ = ('_shape', '_epsilon', '_builder')

    def __init__(self, normalized_shape, epsilon):
        shape = tuple(normalized_shape)
        if not shape or any(type(value) is not int or value <= 0 for value in shape):
            raise ValueError('composite normalization requires positive normalized dimensions')
        if epsilon is not None and (not math.isfinite(epsilon) or epsilon <= 0):
            raise ValueError('composite normalization requires a finite positive epsilon')
        self._shape, self._epsilon, self._builder = shape, epsilon, None

    def __call__(self, input, weight=None):
        if self._builder is None:
            # Use the qualified vendor identity allocator once per owner. No
            # vendor monkeypatch or process-global ID reset/collision policy.
            from tt_torch.composite_ops import _make_composite_builder
            attr = {'normalized_shape': list(self._shape)}
            if self._epsilon is not None:
                attr['epsilon'] = self._epsilon
            self._builder = _make_composite_builder(name='tenstorrent.rms_norm', attr=attr)
        builder = self._builder
        if weight is not None:
            input, weight = builder.mark_inputs(input, weight)
        else:
            input = builder.mark_inputs(input)
        output = F.rms_norm(input, list(self._shape), weight, self._epsilon)
        output = builder.mark_outputs(output)
        return output

    def provenance(self):
        return dict(contract='same_materialized_owner_stable_RMSNorm_composite_marker_v1',
            initialized=self._builder is not None, shared_across_owners=False,
            retained_tensor_state=False, arithmetic='qualified_vendor_composite_RMSNorm_unchanged')
