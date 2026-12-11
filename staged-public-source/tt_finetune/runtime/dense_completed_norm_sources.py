"""Forward-local completed word operands; never share mutable norm destinations.

Only the validated parallel replay owner selects this scope. Both normalization
expressions, checkpoint owners and existing completion seams remain separate.
"""


class CompletedNormSources:
    """Reuse one completed BF16-to-FP32 source for identical input objects."""

    def __init__(self, owners):
        self.owners = tuple(owners)
        if not self.owners or len({id(n) for n in self.owners}) != len(self.owners):
            raise ValueError('completed norm sources need distinct actual owners')
        self.sources = {}
        self.active = False
        self.closed = False

    def __enter__(self):
        if self.active or self.closed:
            raise RuntimeError('completed norm source scope cannot be entered twice')
        self.active = True
        return self

    def __exit__(self, *error):
        self.sources.clear()
        self.active = False
        self.closed = True

    def source(self, norm, value):
        if not self.active or not any(norm is n for n in self.owners):
            raise RuntimeError('completed norm source lost its forward/owner scope')
        # CPU remains the independent literal diagnostic, never an XLA cache.
        if norm.device.type != 'xla':
            return norm._widen(value, 'source_fp32')
        norm._check(value)
        key = id(value), norm.rows, norm.width
        previous = self.sources.get(key)
        if previous is None:
            widened = norm._widen(value, 'source_fp32')
            self.sources[key] = value, widened
            return widened
        source, widened = previous
        if (source is not value or source.device != widened.device
                or source.device != norm.device or widened.shape != source.shape):
            raise RuntimeError('completed norm source changed its input or geometry')
        # Keep the second owner's wait-true seam and every private cache root.
        # This does not assign its mutable DPS key to the first owner's buffer.
        return norm._retire_widened(value, widened)
