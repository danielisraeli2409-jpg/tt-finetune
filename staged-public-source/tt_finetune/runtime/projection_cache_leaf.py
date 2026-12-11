"""Completed projection destination wrappers, preserving all physical DPS banks."""
NAMES = ('delta', 'rank', 'dx_adapter', 'da', 'db', 'replay_delta', 'replay_rank')

def complete(destinations, values, *, boundary):
    values = tuple(values)
    cached = []
    for name in NAMES:
        found = destinations.cached_buffers((name,))
        if found:
            if len(found) != 1:
                raise RuntimeError('projection cache name is not uniquely owned')
            cached.append((name, found[0]))
    roots = tuple({id(v): v for v in (*values, *(v for _, v in cached))}.values())
    if not roots:
        raise ValueError('projection join requires actual tensor authority')
    leaves = tuple(boundary(roots))
    if len(leaves) != len(roots) or any(((a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device) for a, b in zip(roots, leaves, strict=True))):
        raise RuntimeError('projection cache retirement changed tensor metadata')
    mapping = dict(zip(map(id, roots), leaves, strict=True))
    for name, value in cached:
        found = destinations.cached_buffers((name,))
        if len(found) != 1 or found[0] is not value:
            raise RuntimeError('projection cache authority changed during completed join')
    for name, value in cached:
        destinations.rebind_after_boundary(name, source=value, replacement=mapping[id(value)], retired_tensors=leaves)
    return tuple((mapping[id(value)] for value in values))


class ProjectionCacheLeafBoundary:
    def __init__(self, destinations, boundary):
        self.destinations, self.original_boundary = destinations, boundary
        self.completed_joins = 0

    def __call__(self, values):
        result = complete(self.destinations, values, boundary=self.original_boundary)
        self.completed_joins += 1
        return result


def bind_projection_cache_leaf_boundary(projection):
    from .dense_promoted_lora_projection import PromotedLoRAProjection
    from .dense_projection import DenseDestinations
    if (type(projection) is not PromotedLoRAProjection
            or not isinstance(projection.destinations, DenseDestinations)
            or not callable(projection.boundary)
            or projection.pending is not None or projection._failed
            or projection.generation != 0 or projection.a is not None or projection.b is not None
            or getattr(projection, 'projection_cache_leaf_boundary', None) is not None
            or any(projection.destinations.cached_buffers((name,)) for name in NAMES)):
        raise RuntimeError('projection cache leaf selection requires a fresh idle typed owner')
    boundary = ProjectionCacheLeafBoundary(projection.destinations, projection.boundary)
    projection.boundary = projection.projection_cache_leaf_boundary = boundary
    return boundary
