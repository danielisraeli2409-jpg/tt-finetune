"""Bounded-depth compilation plan for native resident decoder stacks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResidentLayerPartition:
    layer_start: int
    layer_stop: int

    @property
    def layer_count(self) -> int:
        return self.layer_stop - self.layer_start


def plan_resident_layer_partitions(
    layer_count: int,
    *,
    maximum_partition_layers: int = 4,
    minimum_partition_layers: int = 2,
) -> tuple[ResidentLayerPartition, ...]:
    """Choose a deterministic bounded compilation depth from model geometry.

    TT-Lang serializes every physical child into the enclosing custom-call
    compiler object.  Keeping a four-layer ceiling bounds IR size while each
    partition still owns several consecutive layer handoffs.  The planner
    prefers multi-layer partitions but can deliberately emit one-layer owners
    when the runtime needs a smaller physical-program payload.  This is
    arithmetic on depth only and contains no model or checkpoint identity.
    """

    if layer_count < minimum_partition_layers:
        raise ValueError(
            "resident partitioning requires at least "
            f"{minimum_partition_layers} layers"
        )
    if minimum_partition_layers < 1:
        raise ValueError("minimum_partition_layers must be at least one")
    if maximum_partition_layers < minimum_partition_layers:
        raise ValueError(
            "maximum_partition_layers must be no smaller than the minimum"
        )

    maximum = min(layer_count, maximum_partition_layers)
    depth = next(
        (
            candidate
            for candidate in range(maximum, minimum_partition_layers - 1, -1)
            if (
                layer_count % candidate == 0
                or layer_count % candidate >= minimum_partition_layers
            )
        ),
        None,
    )
    if depth is None:
        # This is reachable only for deliberately narrow caller bounds.
        raise ValueError(
            "no bounded resident partition satisfies the requested depth: "
            f"layers={layer_count}, min={minimum_partition_layers}, "
            f"max={maximum_partition_layers}"
        )

    partitions = tuple(
        ResidentLayerPartition(start, min(layer_count, start + depth))
        for start in range(0, layer_count, depth)
    )
    if any(
        item.layer_count < minimum_partition_layers
        or item.layer_count > maximum_partition_layers
        for item in partitions
    ):
        raise AssertionError("resident partition planner emitted an invalid depth")
    if partitions[0].layer_start != 0 or partitions[-1].layer_stop != layer_count:
        raise AssertionError("resident partitions do not cover the model depth")
    return partitions


__all__ = [
    "ResidentLayerPartition",
    "plan_resident_layer_partitions",
]
