"""Typed first/body binding extracted from original 2826 preparation."""

from .modular_phase_resource_geometry_001 import resource_boundaries


def select_resource_retirement(program, points, capacity):
    schedule = program["variant_schedule"]
    if "direct_placement_scope" in program:
        variants = schedule["startup"] + schedule["cycle"]
        bodies = ["first", *(row["block"] for row in variants)]
        keep = {row["block"]: row["completion_keep_cells"] for row in variants}
        ends = {row["block"]: row["completion_index"] for row in variants}
        view = dict(program, completion_indices={**program["completion_indices"], **ends},
                    completion_keep_cells={**program["completion_keep_cells"], **keep})
        bindings = [row[key] for row in variants for key in ("entry_bindings", "bindings", "final_bindings")]
        return _select(view, dict(zip(bodies, bodies)), points, capacity,
                       bindings=[*bindings, schedule["startup_final_bindings"]])
    assert not schedule["startup"] and len(schedule["cycle"]) == 1
    row, = schedule["cycle"]
    cycle = row["block"]
    # This view feeds the original compiler's two entry names. The emitted
    # program continues to use the original variant blocks and bindings.
    view = dict(
        program,
        blocks={name: ops for name, ops in program["blocks"].items()
                if name not in {cycle, "body"}} | {"body": program["blocks"][cycle]},
        completion_indices=dict(program["completion_indices"], body=row["completion_index"]),
        completion_keep_cells=dict(program["completion_keep_cells"], body=row["completion_keep_cells"]),
        first_bindings=row["entry_bindings"],
        steady_bindings=row["bindings"],
        final_bindings=row["final_bindings"],
        first_step_final_bindings=schedule["startup_final_bindings"],
    )
    return _select(view, {"first": "first", "body": cycle}, points, capacity)


def _select(view, names, points, capacity, *, bindings=None):
    original = {
        name: [
            dict(event=index - 1, keep_cells=point["keep_cells"],
                 source_call=view["blocks"][name][index - 1].get("source_call"))
            for (block, index), point in points.items() if block == target
        ]
        for name, target in names.items()
    }
    cuts, selection = resource_boundaries(view, original, capacity, bodies=names, bindings=bindings)
    selected = dict(points)
    added = set()
    for name, cuts_for_block in cuts.items():
        block = names[name]
        for cut in cuts_for_block:
            index = cut["event"] + 1
            key = block, index
            if key in selected:
                if selected[key]["keep_cells"] != cut["keep_cells"]:
                    raise ValueError("Original resource scheduler changed a prior keep set")
                continue
            selected[key] = dict(
                block=block, before_event=index, keep_cells=cut["keep_cells"],
                reason=cut["resource_reason"],
                estimated_retireable_interface_bytes=cut["estimated_retireable_interface_bytes"],
            )
            added.add(key)
    return selected, added, selection
