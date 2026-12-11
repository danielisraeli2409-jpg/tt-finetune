"""Conservative accounting for original initialized owners before epoch staging."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from math import prod
from pathlib import Path

from .optimization import checked_reference
from .preparation_lifetimes import decode_direct_lifetimes
from .structural import read


@dataclass(frozen=True)
class HostCreator:
    shape: tuple
    dtype: str
    size: int
    offset: int | None


@dataclass(frozen=True)
class DeviceUpload:
    event: int
    format: dict
    origin: HostCreator


def _host_creator(event, recipes):
    if (event["kind"] not in ("create_owned_host", "create_borrowed_host")
            or event["inputs"] or len(event["outputs"]) != 1
            or event.get("dynamic_role") is not None):
        return None
    recipe = recipes.get(event.get("initializer"), {})
    kind = recipe.get("kind")
    if (kind not in ("CPU_creator_segment", "original_literal_prefix_zero_tail_v1")
            or recipe["origin"] != "ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"):
        return None
    shape = event["shape"]
    dtype, itemsize = {2: ("BFloat16", 2), 0: ("Float32", 4)}.get(event["data_type_enum"], (None, 0))
    if (dtype is None or event["itemsize"] != itemsize or len(shape) != 2
            or any(type(side) is not int or side <= 0 or side % 32 for side in shape)
            or event["stride"] != [shape[-1], 1] or recipe["bytes"] != event["bytes"]
            or event["bytes"] != prod(shape) * itemsize):
        return None
    offset = recipe["offset"] if kind == "CPU_creator_segment" else None
    if offset is not None and (type(offset) is not int or offset < 0):
        return None
    return HostCreator(tuple(shape), dtype, event["bytes"], offset)


def _matches_upload(creator, descriptor, banks):
    memory = descriptor.get("layout", {}).get("memory_desc", {})
    tile = memory.get("tile_shape")
    tiled = tile == {"x": 32, "y": 32}
    row_major = tile == {"x": 1, "y": 1} and creator.shape[0] % banks == 0
    return ((tiled or row_major)
            and descriptor.get("shape") == descriptor.get("local_shape") == list(creator.shape)
            and descriptor.get("mesh_shape") == [1, 1]
            and descriptor.get("shard_status") == "Unsharded"
            and memory.get("storage_type") == "Device" and memory.get("data_type") == creator.dtype
            and memory.get("memory_config") == {"tensor_memory_layout": "Interleaved", "buffer_type": "DRAM"})


def _exact_copy_destination(compiled):
    operations = compiled["operations"]
    if ([operation["type_type"] for operation in operations] != ["GenericOp", "DeallocateOp"]
            or len(compiled["inputs"]) != 2 or len(compiled["outputs"]) != 1):
        return None
    destination, source = compiled["inputs"]
    result, = compiled["outputs"]
    generic, release = (operation["type"] for operation in operations)
    if (destination != result or destination["desc"] != source["desc"]
            or destination["global_id"] == source["global_id"]
            or generic["io_tensors"] not in ([source, destination], [destination, source])
            or generic.get("additional_args")
            or release["in"] != source or release["force"] is not False):
        return None
    return destination["desc"]


def _initialization_cuts(program):
    initialization = program["blocks"]["initialization"]
    baseline = {p["before_event"]: set(p["keep_cells"])
                for p in program["owner_completion_retirement"]["points"] if p["block"] == "initialization"}
    lifetime = program.get("experimental_compile_load_lifetimes", {})
    if lifetime.get("initialization_retirement_with_observer_roots") is not True:
        return baseline
    if (lifetime.get("contract") != "COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1"
            or lifetime.get("genuine_CQ_completion_before_release") is not True
            or lifetime.get("initial_snapshot_and_all_opaque_cache_pins_still_owned") is not True):
        raise ValueError("Unproven initialization lifetimes")
    policy = decode_direct_lifetimes(program)["experimental_compile_load_lifetimes"]["owner_policy"]
    owner = program["experimental_owned_forward"]
    observers = set(owner["optimizer_state_cells"]) | set(owner["final_optimizer_state_cells"])
    pins = set(program["bootstrap_cache_input_cells_retained_through_device_close"])
    bounded = lifetime.get("bounded_initialization_retirement_contract")
    if bounded not in (None, "BOUNDED_SOURCE_INITIALIZER_BACKINGS_AFTER_GENUINE_CQ_V1"):
        raise ValueError("Unknown bounded initialization lifetime")
    active = {} if bounded else {i: keep for i, keep in baseline.items() if i != len(initialization)}
    for point in policy["points"]:
        index = point["before_event"]
        if point["block"] == "initialization" and (bounded or index == len(initialization)):
            current = set(point["keep_cells"])
            if not pins <= current:
                raise ValueError("Opaque cache pins removed by initialization retirement")
            active[index] = current | observers
    return active


def _live_uploads(program, *, banks):
    initialization = program["blocks"]["initialization"]
    writers = Counter(cell for event in initialization for cell in event["outputs"])
    host_users = Counter(cell for event in initialization for cell in event["inputs"])
    modules = {m["image"]["binary_id"]: m["metadata"] for m in program["modules"]}
    layouts = {l["label"]: l for l in program["layouts"]}
    lifetime_cuts = _initialization_cuts(program)
    live = {}

    @cache
    def compiled(binary, index):
        return read(checked_reference(modules[binary])["path"])["programs"][index]

    def retire(cut):
        for cell in live.keys() - cut:
            del live[cell]

    for index, event in enumerate(initialization):
        if index in lifetime_cuts:
            retire(lifetime_cuts[index])
        inputs = [live.get(cell) for cell in event["inputs"]]
        result = _host_creator(event, program["initializers"])
        if (event["kind"] == "toLayout" and len(inputs) == 1 and isinstance(inputs[0], HostCreator)
                and host_users[event["inputs"][0]] == writers[event["inputs"][0]] == 1
                and event.get("retain_option") == 1 and "experimental_device_prefix_initializer" not in event):
            layout = layouts[event["layout"]]
            descriptor = compiled(layout["binary_id"], layout["program"])["inputs"][layout["port"]]["desc"]
            if _matches_upload(inputs[0], descriptor, banks):
                result = DeviceUpload(index, descriptor, inputs[0])
        if (event["kind"] == "submit" and len(inputs) == 2
                and all(isinstance(value, DeviceUpload) for value in inputs)
                and inputs[0].event != inputs[1].event and len(event["outputs"]) == 1):
            descriptor = _exact_copy_destination(compiled(event["binary_id"], event["program"]))
            if descriptor == inputs[0].format == inputs[1].format:
                result = inputs[0]
        if event["kind"] == "submit" or (event["kind"] == "toLayout" and event["retain_option"] != 1):
            # An unrecognized operation receives no lifetime or alias credit.
            used = {value.event for value in inputs if isinstance(value, DeviceUpload) and value is not result}
            for cell, upload in tuple(live.items()):
                if isinstance(upload, DeviceUpload) and upload.event in used:
                    del live[cell]
        for cell in event["outputs"]:
            live.pop(cell, None)
        if result is not None and len(event["outputs"]) == 1:
            live[event["outputs"][0]] = result
    if len(initialization) in lifetime_cuts:
        retire(lifetime_cuts[len(initialization)])
    return {cell: upload for cell, upload in live.items() if isinstance(upload, DeviceUpload)}


def _lookup_floor(program):
    if (program.get("experimental_finite_frozen_lookup") is not None
            or "original_frozen_lookup_sharing" in program
            or "experimental_shared_frozen_lookup_table" in program
            or "experimental_epoch_disjoint_reset_targets" not in program):
        return 0
    candidate = program.get("experimental_device_frozen_lookup", {})
    if candidate.get("contract") != "RAW_NORMALIZED_TOKEN_IDS_TO_FROZEN_BF16_LOOKUP_V1":
        return 0
    binding = read(checked_reference(candidate["binding"])["path"])
    if (binding["input_producer_contract"] != "original_frozen_lookup_four_port_v1"
            or binding["expected_output_layout"]["dtype"] != "BF16"
            or binding["geometry"] != program["geometry"]
            or binding.get("matrix_conversion") != "EXACT_EXISTING_lookup_tensor_TO_BFLOAT16_AT_PREPARATION"
            or binding.get("original_checkpoint_unchanged") is not True):
        return 0
    extent = binding["BF16_weight_slice"]
    rows, columns = extent["rows"], extent["columns"]
    if (type(rows) is not int or rows <= 0 or type(columns) is not int or columns < 32
            or columns % 32 or extent["logical_row_bytes"] != 2 * columns
            or extent["bytes"] != 2 * rows * columns or extent["row_major"] is not True):
        return 0
    offset = extent["byte_offset"]
    storage = Path(binding["matrix_storage"]["path"])
    if type(offset) is not int or offset < 0 or offset + extent["bytes"] > storage.stat().st_size:
        raise ValueError("Frozen lookup backing extent changed")
    # The qualified constructor allocates an independent DRAM MeshBuffer.
    # Tensor payload bytes and row/page alignment receive no extra charge here.
    return extent["bytes"]


def _extent_union(extents):
    total = covered_end = 0
    for begin, end in sorted(extents):
        total += max(0, end - max(begin, covered_end))
        covered_end = max(covered_end, end)
    return total


def retained_direct_epoch_dram(program, *, banks):
    """Price typed uploads and original lookup alongside proved epoch reset owners."""
    if ("direct_placement_scope" not in program
            or program.get("schema") != "experimental_compact_training_program_variants_v3"
            or program["device_schedule"]["mode"] != "full_step_resident"
            or program["trace_replay"] is not False
            or program["no_physical_alias_or_readonly_credit"] is not True
            or "experimental_epoch_disjoint_reset_targets" not in program):
        return None
    live = _live_uploads(program, banks=banks)
    source = program.get("CPU_initializer_source")
    source_bytes = Path(source["path"]).stat().st_size if source is not None else 0
    roots = set(program["experimental_owned_forward"]["optimizer_state_cells"])
    if not roots <= set(program["direct_placement_scope"]["optimizer_state_owners"]):
        raise ValueError("Missing verified Direct optimizer roots")
    phases = program["direct_physical_boundaries"]["phase_partitions"]
    consumers = {cell for name in phases for op in program["blocks"][name] for cell in op["inputs"]}
    static, states, literals = [], [], {}
    for cell, upload in live.items():
        size, offset = upload.origin.size, upload.origin.offset
        if offset is not None:
            if offset + size > source_bytes:
                raise ValueError("Original retained initializer exceeds its packed source extent")
            if cell in consumers:
                static.append((offset, offset + size))
            if cell in roots:
                states.append((offset, offset + size))
        elif cell in roots:
            literals[upload.event] = size
    static_bytes = _extent_union(static)
    total_uploads = _extent_union(static + states) + sum(literals.values())
    lookup_bytes = _lookup_floor(program)
    return dict(initialized_static_upload_bytes=static_bytes, packed_initializer_source=source,
                additional_exact_optimizer_bytes=total_uploads - static_bytes,
                optimizer_roots=[dict(cell=cell, upload_event=live[cell].event, bytes=live[cell].origin.size)
                                 for cell in sorted(roots & live.keys())],
                independent_lookup_bytes=lookup_bytes,
                retained_initialized_bytes=total_uploads + lookup_bytes)


def retained_stock_streamed_reset_dram(program, *, banks, steps, include_sites=False):
    """Price the partial-bank Tile32 uploads that cannot use whole-bank resets."""
    from tt_finetune.runtime.interleaved_dram import interleaved_dram_bytes

    schedule = program.get("variant_schedule", {})
    cycles = schedule.get("cycle", ())
    epoch_targets = program.get("experimental_epoch_disjoint_reset_targets")
    if (banks != 8 or type(steps) is not int or steps < 2
            or "direct_placement_scope" not in program
            or program.get("schema") != "experimental_compact_training_program_variants_v3"
            or program.get("trace_replay") is not False
            or program.get("no_physical_alias_or_readonly_credit") is not True
            or program.get("original_finite_streamed_reset_horizon") is not True
            or program.get("experimental_compact_streamed_identity_resets") is not True
            or program.get("initial_optimizer_step", 0) != 0
            or program.get("device_schedule", {}).get("mode") != "full_step_resident"
            or not epoch_targets or schedule.get("startup") or len(cycles) != 1
            or cycles[0].get("dynamic_scalar") is not True
            or "bounded_input_transport" in program["device_schedule"]
            or any(key in program for key in ("geometry_variants", "input_window_variants",
                "source_execution_variants", "terminal_evaluation", "evaluation_schedule"))):
        return None

    cycle = cycles[0]["block"]
    if cycle != epoch_targets["cycle_block"]:
        raise ValueError("Stock streamed reset scope differs from the verified epoch layout")
    layouts = {row["label"]: row for row in program["layouts"]}
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}

    @cache
    def compiled(binary):
        return read(checked_reference(modules[binary])["path"])["programs"]

    def body(block, pair_output, origin):
        events = program["blocks"][block]
        paired = {pair[pair_output] for pair in epoch_targets["pairs"]}
        consumers = Counter(cell for event in events for cell in event["inputs"])
        writers = Counter(cell for event in events for cell in event["outputs"])
        extents = Counter()
        sites = []
        for index, (creator, conversion) in enumerate(zip(events, events[1:]), 1):
            if (creator["kind"] not in ("create_owned_host", "create_borrowed_host")
                    or creator["inputs"] or len(creator["outputs"]) != 1
                    or creator.get("dynamic_role") is not None or conversion["kind"] != "toLayout"
                    or conversion["inputs"] != creator["outputs"] or len(conversion["outputs"]) != 1
                    or conversion.get("dynamic_role") is not None
                    or consumers[creator["outputs"][0]] != 1 or writers[creator["outputs"][0]] != 1
                    or conversion.get("retain_option") != 1
                    or conversion["outputs"][0] in paired or "experimental_device_prefix_initializer" in conversion):
                continue
            recipe = program["initializers"].get(str(creator.get("initializer")), {})
            if (recipe.get("kind") != "source_defined_streamed_identity_v1"
                    or recipe.get("origin") != "ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"
                    or recipe.get("offset") != 0 or recipe.get("runtime_step_origin") != origin
                    or type(recipe.get("serial_stride_per_step")) is not int
                    or recipe["serial_stride_per_step"] <= 0):
                continue
            shape = creator["shape"]
            dtype, itemsize = {0: ("Float32", 4), 2: ("BFloat16", 2)}.get(creator["data_type_enum"], (None, 0))
            if (dtype is None or itemsize != creator["itemsize"] or len(shape) != 2
                    or any(type(side) is not int or side < 32 or side % 32 for side in shape)
                    or creator["stride"] != [shape[-1], 1]):
                continue
            size = creator["bytes"]
            page_bytes = 1024 * itemsize
            if size != recipe["bytes"] or size != prod(shape) * itemsize or size % (page_bytes * banks) == 0:
                continue
            layout = layouts[conversion["layout"]]
            descriptor = compiled(layout["binary_id"])[layout["program"]]["inputs"][layout["port"]]["desc"]
            if (descriptor.get("layout", {}).get("memory_desc", {}).get("tile_shape") == {"x": 32, "y": 32}
                    and _matches_upload(HostCreator(tuple(shape), dtype, size, None), descriptor, banks)):
                # The allocator probe measures banks, not alignment. One byte
                # keeps the rounded bank-page extent a lower bound.
                extent = interleaved_dram_bytes(size, page_bytes, bank_count=banks, alignment_bytes=1)
                extents[extent] += 1
                if include_sites:
                    sites.append(index)
        return dict(owner_count=sum(extents.values()),
                    one_generation_bytes=sum(extent * count for extent, count in extents.items()),
                    **({"sites": sites} if include_sites else {}))

    first = body("first", "first_output", 1)
    recurring = body(cycle, "cycle_output", 2)
    if not first["owner_count"] and not recurring["owner_count"]:
        return None
    # The stock converter retains first-body owners. Each unmatched recurrent
    # port has an independent reset target and one source for each recurrent
    # epoch, including the prototype. None is part of the paired reset floor.
    return dict(first=first, recurring=recurring, invocation_steps=steps, bank_count=banks,
                bytes=first["one_generation_bytes"] + steps * recurring["one_generation_bytes"])


def retained_capacity_prefix_dram(program, *, banks):
    """Add back each compact prefix upload introduced by the verified rescue."""
    from .source_prefix_initialization import EPOCH_CAPACITY_PREFIX_PROOF, PREFIX_POLICY
    from tt_finetune.runtime.interleaved_dram import interleaved_dram_bytes

    authority = program.get(EPOCH_CAPACITY_PREFIX_PROOF)
    if authority is None:
        return 0
    proof = read(checked_reference(authority)["path"])
    selected = {tuple(site) for site in proof["selected_sites"]}
    if len(selected) != len(proof["selected_sites"]):
        raise ValueError("The exact compact reset proof contains repeated uploads")
    modules = {row["binary_id"]: row for row in program[PREFIX_POLICY]["modules"]}

    @cache
    def extent(binary):
        module = modules[binary]
        metadata = read(checked_reference(module["metadata"])["path"])
        source, = metadata["programs"][0]["inputs"]
        descriptor = source["desc"]
        dtype = descriptor["layout"]["memory_desc"]["data_type"]
        itemsize = {"BFloat16": 2, "Float32": 4}[dtype]
        prefix = HostCreator((32, 256), dtype, 32 * 256 * itemsize, None)
        if (not _matches_upload(prefix, descriptor, banks)
                or descriptor["layout"]["memory_desc"]["tile_shape"] != {"x": 32, "y": 32}):
            raise ValueError("Compact prefix changed its original retained Tile32 input")
        return interleaved_dram_bytes(prefix.size, 1024 * itemsize, bank_count=banks, alignment_bytes=1)

    return sum(extent(program["blocks"][block][index]["experimental_device_prefix_initializer"]["binary_id"])
               for block, index in selected)
