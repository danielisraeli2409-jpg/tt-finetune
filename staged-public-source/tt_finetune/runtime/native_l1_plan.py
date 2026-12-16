"""Known CB frontier bound for the existing private normal-L1 workspace.

This is metadata accounting, not a claim about actual SDK/kernel L1 peak.
Allocator geometry, alignment and tensor requests are measured at preparation.
The existing runtime collision, ownership and completion guards stay active.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path

from .native_input_tape import digest


CONTRACT = "ACTUAL_PREPARATION_REQUESTS_AND_ALLOCATOR_L1_GEOMETRY_V1"
_NORMAL_CB_BUDGET = ContextVar("native_normal_L1_CB_budget", default=None)


def normal_l1_cb_ceiling(geometry):
    """Keep the existing mandatory private and foreign-owner pages available."""
    page = 4096
    envelope = geometry["normal_L1_top_address"] - geometry["unreserved_CB_base"]
    ceiling = (envelope - 2 * page - 1) // page * page
    if ceiling <= 0:
        raise ValueError("Verified Normal-L1 geometry has no conditional CB space")
    return ceiling


@contextmanager
def normal_l1_cb_scope(*, normal_pool_required):
    """Exclude kernels that cannot coexist with the two mandatory Normal-L1 pages.

    Actual private workspace requests and address inequalities are still
    checked by the physical planner and runtime.
    """
    if not normal_pool_required:
        yield None
        return
    from native_engine.private_l1_preparation import _geometry

    geometry, _, _ = _geometry()
    ceiling = normal_l1_cb_ceiling(geometry)
    token = _NORMAL_CB_BUDGET.set(ceiling)
    try:
        yield ceiling
    finally:
        _NORMAL_CB_BUDGET.reset(token)


def normal_l1_cb_budget():
    return _NORMAL_CB_BUDGET.get()


def prepare_l1_policy(program, directory):
    """Bound selected numerical programs, not every program in their image."""
    from native_engine.private_l1_preparation import normal_l1_output

    selected = {(int(op["binary_id"]), int(op["program"]))
                for block in program["blocks"].values() for op in block
                if op["kind"] == "submit"}
    modules = {int(row["image"]["binary_id"]): row for row in program["modules"]}
    if len(modules) != len(program["modules"]):
        raise ValueError("Duplicate Native numerical image identity in L1 plan")
    for row in program.get("experimental_device_prefix_initializers", {}).get("modules", ()):
        binary = int(row["binary_id"])
        if binary in modules:
            raise ValueError("Duplicate original compact initializer identity in L1 plan")
        modules[binary] = row
        selected.add((binary, 0))
    selected = sorted(selected)
    rows, normal_owners, unknown, pins, visited = [], [], {}, {}, set()
    pending = list(selected)
    while pending:
        binary, index = pending.pop()
        if (binary, index) in visited:
            continue
        visited.add((binary, index))
        module = modules[binary]
        pin = module["metadata"]
        if digest(pin["path"]) != pin["sha256"]:
            raise ValueError("Native L1 resource metadata changed")
        pins[pin["path"]] = pin["sha256"]
        document = json.loads(Path(pin["path"]).read_text())
        if index < 0 or index >= len(document["programs"]):
            raise ValueError("Native L1 numerical program index outside metadata")
        for ordinal, op in enumerate(document["programs"][index]["operations"]):
            kind = op["type_type"]
            owner = normal_l1_output(op, binary=binary, index=index, ordinal=ordinal)
            if owner is not None:
                normal_owners.append(owner)
            if kind == "GenericOp":
                sizes = [cb["total_size"] for cb in op["type"]["program"].get("cbs", [])]
                if any(type(size) is not int or size <= 0 for size in sizes):
                    raise ValueError("Invalid Native circular buffer physical size")
                # Do not use max(per-core sum): aligned starts and reconvergent
                # core ranges can leave gaps. Sum ALL descriptors once per
                # serialized program, plus one actual alignment gap per CB.
                # Multiple CB indices sharing one descriptor are charged once.
                rows.append(dict(binary_id=binary, program=index, operation=ordinal,
                                 total_descriptor_bytes=sum(sizes), descriptors=len(sizes)))
            elif kind == "LoadCachedOp":
                callee = op["type"]["program_idx"]
                if type(callee) is not int:
                    raise ValueError("Invalid cached Native L1 program index")
                pending.append((binary, callee))
            elif kind not in {"GetDeviceOp", "EmptyOp", "DeallocateOp", "ReshapeOp"}:
                unknown[kind] = unknown.get(kind, 0) + 1
    rows.sort(key=lambda row: (row["binary_id"], row["program"], row["operation"]))
    normal_owners.sort(key=lambda row: (row["binary_id"], row["program"], row["operation"]))
    auxiliary=[]
    if 'terminal_evaluation'in program:
        auxiliary.extend([
            dict(owner='SEPARATE_HELDOUT_FROZEN_GATHER',total_descriptor_bytes=12288,descriptors=2),
            dict(owner='READ_ONLY_HELDOUT_SCALAR_LEDGER',total_descriptor_bytes=8192,descriptors=1),
        ])
    if 'experimental_device_original_ordinal_rng'in program:
        producer=program['experimental_device_original_ordinal_rng']
        # The unchanged linear/probability modules each reserve two4KiB CBs
        # per participating core. They execute serially before Source kernels;
        # charge this frontier as another program, not as a layerwise sum.
        for item in producer['component_authorities']:
            if digest(item['path'])!=item['sha256']:
                raise ValueError('Original ordinal CB resource authority changed')
        auxiliary.append(dict(owner='ORIGINAL_ORDINAL_MT_INPUT_PRODUCERS',
            total_descriptor_bytes=8192,descriptors=2,
            component_authorities=producer['component_authorities']))
    report = dict(contract=CONTRACT, selected_programs=[list(row) for row in selected],
                  reachable_programs=[list(row) for row in sorted(visited)],
                  serialized_generic_programs=rows, metadata_sources=pins,
                  normal_L1_source_operations=normal_owners,
                  auxiliary_native_owners=auxiliary,
                  unknown_implementation_operations=unknown,
                  bound="MAX_OVER_SERIAL_PROGRAMS(SUM_ALL_CB_SIZES + CB_COUNT * (ACTUAL_DRAM_ALIGNMENT - 1))",
                  actual_SDK_and_kernel_local_L1_peak="UNKNOWN;RUNTIME_CAPACITY_CHECKS_RETAINED",
                  numerical_images_modified=False, actual_physical_acceptance=False)
    path = Path(directory) / "L1_RESOURCE_PLAN.json"
    with path.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return dict(contract=CONTRACT, source_resource_report=dict(path=str(path), sha256=digest(path)),
                CB_frontier_terms=rows+auxiliary, actual_allocator_geometry_at_preparation=True,
                require_zero_L1_SMALL_requests=True, numerical_schedule_unchanged=True)
