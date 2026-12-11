"""The original 10087 address-preserving smaller-arena rebind."""

from copy import deepcopy

from .original_optimizer_loader import original_module


def rebind_smaller_arena(plan, projected_snapshot, failed_request, capacity):
    """Apply 10087 to a snapshot projected onto the admitted physical root."""
    if len(plan["segments_per_bank"]) != 1 or not 0 < capacity < plan["segments_per_bank"][0]:
        raise ValueError("Original arena rebind requires one smaller physical root")
    maximum = max(row["offset_per_bank"] + row["bytes_per_bank"] for row in plan["requests"])
    if maximum > capacity:
        raise ValueError("EXISTING_OFFSETS_EXCEED_OBSERVED_SMALLER_ARENA")
    new = deepcopy(plan)
    new["segments_per_bank"] = [capacity]
    check = original_module("check_workspace_intervals10050").check
    return new, check(projected_snapshot, new, failed_request)
