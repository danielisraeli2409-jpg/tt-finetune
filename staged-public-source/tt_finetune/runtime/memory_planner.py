"""Capacity-driven single-P150a memory planning for public admission."""

from __future__ import annotations
from .physical_memory_policy import (estimated_memory_rejected, public_physical_memory_report)

from dataclasses import dataclass
from typing import Any


P150A_ALLOCATABLE_DRAM_BYTES = 34_217_131_008
P150A_GUARDED_DRAM_BYTES = int(P150A_ALLOCATABLE_DRAM_BYTES * 0.88)
FROZEN_WEIGHT_EXECUTABLE_COPY_FACTOR = 2.0


@dataclass(frozen=True)
class MemoryEstimate:
    requested_mode: str
    selected_mode: str
    frozen_weight_dtype: str
    frozen_weights_bytes_per_copy: int
    frozen_weights_cached_bytes: int
    trainable_parameter_bytes: int
    gradient_bytes: int
    optimizer_moment_bytes: int
    activation_workspace_bytes: int
    runtime_reserve_bytes: int
    estimated_peak_bytes: int
    allocatable_dram_bytes: int
    guarded_dram_bytes: int
    admitted: bool
    selection_reason: str
    retained_bf16_source_bytes: int = 0
    bf4_fraction_of_reduced_weights: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        result=dict(vars(self))
        policy=public_physical_memory_report()
        if policy is not None:
            result.update(memory_admission_policy=policy,estimated_within_planning_target=self.estimated_peak_bytes<=self.guarded_dram_bytes)
        return result


def estimate_memory(
    *,
    base_parameter_count: int,
    lora_parameter_count: int,
    logical_tokens: int,
    hidden_size: int,
    layer_count: int,
    requested_mode: str = "auto",
    trainable_itemsize: int = 2,
) -> MemoryEstimate:
    """Estimate peak by semantic geometry, never checkpoint identity."""

    from ..api_config import public_memory_mode
    public_memory_mode(requested_mode)
    if type(trainable_itemsize)is not int or trainable_itemsize not in(2,4):
        raise ValueError('Trainable memory requires its actual BF16 or FP32 element size')
    trainable = lora_parameter_count * trainable_itemsize
    gradients = lora_parameter_count * trainable_itemsize
    moments = lora_parameter_count * 2 * trainable_itemsize
    # Six checkpoint-equivalent hidden streams per layer is conservative for
    # the generic path; resident/streamed schedules reuse a subset.
    activations = logical_tokens * hidden_size * 2 * layer_count * 6
    runtime_reserve = 768 * 1024**2

    per_copy = base_parameter_count * 2
    cached = int(per_copy * FROZEN_WEIGHT_EXECUTABLE_COPY_FACTOR)
    total = cached + trainable + gradients + moments + activations + runtime_reserve
    reason = ("automatic planning preserves the BF16 frozen-weight contract"
              if requested_mode == "auto" else "explicit BF16 memory contract")
    return MemoryEstimate(
        requested_mode=requested_mode,
        selected_mode="bf16",
        frozen_weight_dtype="bf16",
        frozen_weights_bytes_per_copy=per_copy,
        frozen_weights_cached_bytes=int(
            per_copy * FROZEN_WEIGHT_EXECUTABLE_COPY_FACTOR
        ),
        trainable_parameter_bytes=trainable,
        gradient_bytes=gradients,
        optimizer_moment_bytes=moments,
        activation_workspace_bytes=activations,
        runtime_reserve_bytes=runtime_reserve,
        estimated_peak_bytes=total,
        allocatable_dram_bytes=P150A_ALLOCATABLE_DRAM_BYTES,
        guarded_dram_bytes=P150A_GUARDED_DRAM_BYTES,
        admitted=not estimated_memory_rejected(total,P150A_GUARDED_DRAM_BYTES),
        selection_reason=reason,
        retained_bf16_source_bytes=0,
        bf4_fraction_of_reduced_weights=0.0,
    )


__all__ = [
    "FROZEN_WEIGHT_EXECUTABLE_COPY_FACTOR",
    "MemoryEstimate",
    "P150A_ALLOCATABLE_DRAM_BYTES",
    "P150A_GUARDED_DRAM_BYTES",
    "estimate_memory",
]
