"""Size the early compile/load workspace from the compiled allocation pressure."""

from collections import Counter, defaultdict
from json import dumps
from math import prod

from .original_head_loss_compaction import _loss_modules
from .original_optimizer_loader import original_module
from .structural import pin, read


FIELD = "original_stock_loss_metadata_workspace"
CONTRACT = "ORIGINAL_STOCK_LOSS_METADATA_WORKSPACE_V1"
COMPLETE_CONTRACT = "ORIGINAL_PREPARATION_DRAM_WORKSPACE_V1"
RESHAPE_CACHE_LIBRARIES = {
    "lib64/_ttnncpp.so": "08701b910ef63e9e125fad4aef1b643a80a8e4d67971a360996c9b48c6bc65c6",
    "lib64/libTTMLIRRuntime.so": "9d81b8bf3e839d552597eef57151c185241d39d96124d65ea0ff60599c503375",
    "lib64/libtt_metal.so": "9376f87cf7d21bf9a766faffcff1a17296641ecf27259e44509c61fba24d95f3",
}
# The deferred SDK retains the same ReshapeView cache key and additionally
# rejects recording without the program cache. Require the entire verified
# library set, including the runtime that supplies the placement arguments.
DEFERRED_RESHAPE_LIBRARIES = {
    "lib64/_ttnncpp.so": "fa33ae02939857b5b7ebeade895865ee2a7bf1b16c107a68c2408d8213c85269",
    "lib64/libTTMLIRRuntime.so": RESHAPE_CACHE_LIBRARIES["lib64/libTTMLIRRuntime.so"],
    "lib64/libtt_metal.so": "e93b98ca5c7832ac596120261383ceabc25bae5a87a273e510b004a69a26cb35",
}

# Worker observation is opt-in. No kernel or ReshapeView cache changes.
# Keep exact SDK tuples usable only with their own authenticated controllers.
WORKER_RESHAPE_LIBRARIES = dict(DEFERRED_RESHAPE_LIBRARIES)
WORKER_RESHAPE_LIBRARIES["lib64/libtt_metal.so"] = "6d2497623d82acd34ba56cc66fc8720283301da97a67c58d74fa595186b46174"
NESTED_VIEW_LIBRARIES = dict(WORKER_RESHAPE_LIBRARIES)
NESTED_VIEW_LIBRARIES["lib64/libtt_metal.so"] = "a0e321f812d830880ad6baec9760e070afac082d0b469ece3c749e93dd5e8c8d"
from .installed_sdk import cache_libraries
DEFERRED_CACHE_CONTRACTS = (DEFERRED_RESHAPE_LIBRARIES, WORKER_RESHAPE_LIBRARIES, NESTED_VIEW_LIBRARIES,
                            *cache_libraries())


def public_bf16_loss_capacity_pressure(program, failure, capacity):
    """Recognize a measured BF16 vocabulary plane declined by stock loss preparation."""
    from .ownership import _owned_arena_boundary
    from tt_finetune.runtime.public_logits_loss_memory import PublicLogitsLossWorkspace

    workspace = program.get(FIELD)
    if (not workspace or workspace.get("contract") != COMPLETE_CONTRACT
            or program.get("device_schedule", {}).get("mode") != "full_step_resident"
            or capacity.get("kind") != "total_capacity"
            or capacity.get("memory_domain", "DRAM") != "DRAM"
            or failure.get("compile_load_failure", {}).get("genuine_CQ_drain") is not True
            or failure["compile_load_failure"].get("numerical_submissions") != 0):
        return None
    boundary = _owned_arena_boundary(program, failure, metadata=True)
    if boundary is None:
        return None
    block, event = boundary
    instruction = program["blocks"][block][event]
    if (instruction["kind"] != "submit" or
            dict(block=block, event=event, binary=instruction["binary_id"]) not in workspace["sites"]):
        return None
    groups = _loss_modules(program)
    modules = [row for group in groups for _, row in group if row["image"]["binary_id"] == instruction["binary_id"]]
    if len(modules) != 1:
        return None
    metadata = modules[0]["metadata"]
    if pin(metadata["path"]) != metadata:
        raise ValueError("Stock loss allocation pressure lost its compiled metadata")
    entry = read(metadata["path"])["programs"][instruction["program"]]
    batch, sequence = program["geometry"]["B"], program["geometry"]["S"]
    observed = capacity["allocator"]
    if observed["banks"] != 8:
        return None
    matched_vocabularies = set()
    for op in entry["operations"]:
        if op["type_type"] != "MatmulOp":
            continue
        target = op["type"]["out"]["desc"]
        shape = target["shape"]
        if (len(shape) < 2 or prod(shape[:-1]) != batch * sequence
                or target["layout"]["memory_desc"]["data_type"] != "BFloat16"):
            continue
        standard = PublicLogitsLossWorkspace(batch, sequence, shape[-1])
        if standard.plane_bytes == observed["requested_aligned_per_bank"] * observed["banks"]:
            matched_vocabularies.add(shape[-1])
    if len(matched_vocabularies) != 1:
        return None
    vocabulary, = matched_vocabularies
    return {"batch_size": batch, "sequence_length": sequence, "vocabulary_size": vocabulary,
            "unplaceable_stock_plane_per_bank_bytes": observed["requested_aligned_per_bank"],
            "deficit_all_banks_bytes": capacity["deficit_all_banks_bytes"]}


def _tiled_reshape_shape(ref):
    desc = ref["desc"]
    memory = desc["layout"]["memory_desc"]
    shape = desc["shape"]
    if (desc.get("mesh_shape") != [1, 1] or desc.get("shard_status") != "Unsharded"
            or desc.get("local_shape") != shape or len(shape) not in (2, 3)
            or any(type(extent) is not int or extent <= 0 for extent in shape)
            or memory.get("storage_type") != "Device"
            or memory.get("tile_shape") != {"x": 32, "y": 32}
            or memory.get("memory_config") != {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"}
            or memory.get("data_type") not in ("BFloat16", "Float32")):
        return None
    return tuple(shape) if len(shape) == 3 else (1, *shape)


def _cached_reshape_mapping_classes(document, banks, alignment):
    """Price the verified reshape factory's independent map, outside scratch."""
    from tt_finetune.runtime.tiled_reshape_memory import TiledReshapeMappingPlan

    result = {}
    for index, program in enumerate(document["programs"]):
        classes = []
        for operation in program["operations"]:
            if operation["type_type"] != "ReshapeOp":
                continue
            fields = operation["type"]
            source, target = map(_tiled_reshape_shape, (fields["in"], fields["out"]))
            if (source is None or target is None or source == target or min(source[0], target[0]) != 1
                    or source[-1] != target[-1] or prod(source) != prod(target)
                    or fields["shape"] != fields["out"]["desc"]["shape"]
                    or fields["in"]["desc"]["layout"]["memory_desc"]["data_type"]
                    != fields["out"]["desc"]["layout"]["memory_desc"]["data_type"]):
                continue
            mapping = TiledReshapeMappingPlan(source, target, bank_count=banks, dram_alignment_bytes=alignment)
            if not mapping.mapping_required:
                continue
            key = None
            if (set(fields) == {"in", "out", "shape", "memory_config"}
                    and fields["memory_config"] == {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"}):
                # The pinned single-chip path has one enabled mesh program cache.
                # ReshapeView's hash includes input TensorSpec, output shape and
                # placement, factory, optional core grid and mesh coordinates.
                # DeviceStorage hashes no addresses. Compare the full descriptors
                # to conservatively keep distinct runtime arguments apart.
                key = dumps((fields["in"]["desc"], fields["out"]["desc"]), sort_keys=True)
            classes.append((mapping.physical_bytes // banks, key))
        if classes:
            result[index] = classes
    return result


def _add_cached_reshape_headroom(demand, program, bodies, banks, observation, *, sdk_libraries=None):
    """Retain the existing scratch plan and budget independent SDK owners."""
    alignment = observation.get("dram_alignment_bytes")
    # The qualified reshape estimator supplies the SDK's 16-byte segment padding.
    # The allocator observation may lack alignment on earlier runtime versions.
    if alignment is None:
        alignment = 64
    if type(alignment) is not int or alignment <= 0:
        raise ValueError("Invalid DRAM alignment for cached reshape placement")
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    compiled = {}
    classes = Counter()
    count_shared_maps = sdk_libraries in (RESHAPE_CACHE_LIBRARIES, *DEFERRED_CACHE_CONTRACTS)
    call_count = 0
    for block, completion in bodies:
        # Price each compiled program separately in each body. In particular,
        # this takes no cache credit across the startup-to-recurrent boundary.
        visited_cache_keys = set()
        for call in program["blocks"][block][:completion]:
            if call["kind"] != "submit":
                continue
            module = modules[call["binary_id"]]
            metadata = module["metadata"]
            digest = metadata["sha256"]
            if digest not in compiled:
                if pin(metadata["path"]) != metadata:
                    raise ValueError("Cached reshape sizing lost its compiled descriptor")
                compiled[digest] = _cached_reshape_mapping_classes(read(metadata["path"]), banks, alignment)
            for size, key in compiled[digest].get(call["program"], ()):
                call_count += 1
                if count_shared_maps and key is not None:
                    identity = module["image"]["sha256"], digest, call["program"], key
                    if identity in visited_cache_keys:
                        continue
                    visited_cache_keys.add(identity)
                classes[size] += 1
    if classes:
        demand["cached_reshape_headroom"] = {
            "contract": "INTERLEAVED_TILED_RESHAPE_COMPILED_CALL_BOUND_V1",
            "dram_alignment_bytes": alignment,
            "map_classes": [[size, count] for size, count in sorted(classes.items())],
            "upper_bound_per_bank_bytes": sum(size * count for size, count in classes.items()),
            "compiled_reshape_calls": call_count,
            "shared_calls_proved_by_pinned_SDK_cache": call_count - sum(classes.values()),
        }
    return demand


def refresh_cached_reshape_bound(program, banks, sdk_libraries):
    """Reprice only a proved per-call bound of a reused numerical program."""
    workspace = program.get(FIELD) or {}
    old = workspace.get("cached_reshape_headroom")
    variants = program.get("variant_schedule") or {}
    if (not old or workspace.get("banks") != banks or sdk_libraries not in DEFERRED_CACHE_CONTRACTS
            or variants.get("startup") or not variants.get("cycle")
            or "first" not in program.get("completion_indices", {})
            or old.get("dram_alignment_bytes") != 64
            or old.get("shared_calls_proved_by_pinned_SDK_cache")):
        return program
    bodies = [("first", program["completion_indices"]["first"])]
    bodies.extend((v["block"], v["completion_index"]) for v in variants["cycle"])
    original = _add_cached_reshape_headroom({}, program, bodies, banks, old).get("cached_reshape_headroom")
    fields = ("contract", "map_classes", "dram_alignment_bytes", "upper_bound_per_bank_bytes")
    if not original or any(original[k] != old.get(k) for k in fields):
        return program
    fresh = _add_cached_reshape_headroom({}, program, bodies, banks, old, sdk_libraries=sdk_libraries)
    if fresh["cached_reshape_headroom"]["shared_calls_proved_by_pinned_SDK_cache"] == 0:
        return program
    return dict(program, **{FIELD: dict(workspace, **fresh)})


def _allocation_class(reference, banks, device_bytes):
    descriptor = reference["desc"]
    memory = descriptor["layout"]["memory_desc"]
    if (descriptor.get("mesh_shape") != [1, 1] or descriptor.get("shard_status") != "Unsharded"
            or memory.get("storage_type") != "Device"
            or memory.get("tile_shape") != {"x": 32, "y": 32}
            or memory.get("memory_config") != {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"}
            or len(descriptor["local_shape"]) < 2):
        return None
    page = {"Float32": 4096, "BFloat16": 2048}.get(memory.get("data_type"))
    if page is None:
        return None
    size = device_bytes(reference)
    return (page, size) if size > 0 and size % (4096 * banks) == 0 else None


def _image_allocations(document, banks, device_bytes):
    original = original_module("pure_region_memory_schedule_5225")
    possible_views = original_module("last_use_output_reuse_5258").POTENTIAL_VIEWS
    root = document["programs"][0]
    try:
        nodes, retirements, descriptors, _, cached = original.graph(root)
    except ValueError:
        return None
    operations = root["operations"]
    # Allocator matching is by physical class, so a cache owner excludes
    # every allocation in that class from this submit's temporary arena.
    excluded = {_allocation_class(ref, banks, device_bytes)
                for subprogram in document["programs"][1:] for ref in original.refs(subprogram)}
    end = len(operations)
    last = {identity: retirements.get(identity, end) for identity in descriptors}
    intervals = defaultdict(list)
    for node in reversed(nodes):
        index = node["original"]
        reads, writes = node["reads"], node["writes"]
        if operations[index]["type_type"] in possible_views:
            if len(reads) != 1 or len(writes) != 1:
                return None
            # Count both possible allocations, with the input owner extending
            # to the last use of a potentially borrowing view.
            incoming, outgoing = next(iter(reads)), next(iter(writes))
            last[incoming] = max(last[incoming], last[outgoing])
        for identity in writes:
            allocation = _allocation_class(descriptors[identity], banks, device_bytes)
            if allocation:
                if index in cached:
                    excluded.add(allocation)
                intervals[allocation].append((index, last[identity]))
    return intervals, excluded


def _workspace_for_image(document, banks, device_bytes):
    operations = document["programs"][0]["operations"]
    casts = []
    for operation in operations:
        if operation["type_type"] != "TypecastOp":
            continue
        fields = operation["type"]
        if fields["in"]["desc"]["layout"]["memory_desc"]["data_type"] != "BFloat16":
            continue
        allocation = _allocation_class(fields["out"], banks, device_bytes)
        if allocation and allocation[0] == 4096:
            casts.append(allocation)
    if len(casts) < 2 or len(set(casts)) != 1:
        return None
    allocation = casts[0]
    geometry = _image_allocations(document, banks, device_bytes)
    if geometry is None:
        return None
    intervals, excluded = geometry
    matching = intervals.get(allocation)
    if allocation in excluded or not matching:
        return None
    _, size = allocation
    end = len(operations)
    demand = [0] * (end + 1)
    for begin, release in matching:
        demand[begin] += 1
        demand[release] -= 1
    running = peak = 0
    for delta in demand:
        running += delta
        peak = max(peak, running)
    carried = sum(release == end for _, release in matching)
    return dict(allocation_bytes=size, per_bank_bytes=size // banks,
                slot_count=peak + carried, visible_peak_slots=peak, conservative_carry_slots=carried)


def _explicit_temporary_classes(document, banks, device_bytes):
    """Find explicitly allocated, retired interleaved temporaries in a compiled image."""
    original = original_module("pure_region_memory_schedule_5225")
    possible_views = original_module("last_use_output_reuse_5258").POTENTIAL_VIEWS
    root, *subprograms = document["programs"]
    operations = root["operations"]
    end = len(operations)
    external = {ref["global_id"] for ref in (*root["inputs"], *root["outputs"])}
    excluded = {_allocation_class(ref, banks, device_bytes)
                for program in subprograms for ref in original.refs(program)}
    definitions = {}
    retirements = {}
    last_use = {}
    deallocated = set()
    for index, operation in enumerate(operations):
        kind, fields = operation["type_type"], operation["type"]
        if kind == "DeallocateOp":
            identity = fields["in"]["global_id"]
            if identity in deallocated:
                return {}
            deallocated.add(identity)
            if fields["force"] is False:
                retirements[identity] = index
        elif kind == "EmptyOp":
            output = fields["out"]
            identity = output["global_id"]
            if identity in definitions:
                return {}
            definitions[identity] = index, _allocation_class(output, banks, device_bytes)
        elif kind == "LoadCachedOp":
            excluded.update(_allocation_class(ref, banks, device_bytes) for ref in original.refs(fields))
        if kind != "DeallocateOp":
            for ref in original.refs(fields):
                last_use[ref["global_id"]] = index

    # Even an optional borrowing view extends the original allocation. The
    # analysis takes no credit for aliases or for implicit SDK allocations.
    last = dict(retirements)
    last.update(dict.fromkeys(external, end))
    for operation in reversed(operations):
        kind, fields = operation["type_type"], operation["type"]
        destination = fields.get("optional_output_tensor")
        if kind not in possible_views and destination is None:
            continue
        output = fields.get("out")
        if output is None:
            return {}
        sources = (destination,) if kind not in possible_views else (
            value for key, value in fields.items() if key != "out")
        visible_until = last.get(output["global_id"], end)
        for value in sources:
            for ref in original.refs(value):
                identity = ref["global_id"]
                last[identity] = max(last.get(identity, end), visible_until)

    intervals = defaultdict(list)
    for identity, (begin, allocation) in definitions.items():
        release = last.get(identity, end)
        if (allocation is not None and allocation not in excluded
                and begin <= last_use[identity] < release < end):
            intervals[allocation].append((begin, release))
    peaks = {}
    for allocation, ranges in intervals.items():
        deltas = defaultdict(int)
        for begin, release in ranges:
            deltas[begin] += 1
            deltas[release] -= 1
        active = peak = 0
        for index in sorted(deltas):
            active += deltas[index]
            peak = max(active, peak)
        peaks[allocation] = peak
    return peaks


def _compiled_temporary_workspace(program, bodies_to_prepare, banks, device_bytes):
    """Seed the existing complete metadata walk from both bodies' scratch."""
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    compiled = {}
    bodies = []
    for block, completion in bodies_to_prepare:
        pressure = {}
        for index, operation in enumerate(program["blocks"][block][:completion]):
            if operation["kind"] != "submit" or operation["program"] != 0:
                continue
            binary = operation["binary_id"]
            metadata = modules[binary]
            identity = metadata["sha256"]
            if identity not in compiled:
                if pin(metadata["path"]) != metadata:
                    raise ValueError("Metadata workspace submit changed its compiled descriptor")
                compiled[identity] = _explicit_temporary_classes(read(metadata["path"]), banks, device_bytes)
            for allocation, peak in compiled[identity].items():
                if peak > pressure.get(allocation, (0,))[0]:
                    pressure[allocation] = peak, dict(block=block, event=index, binary=binary, metadata=metadata)
        bodies.append(pressure)
    first, recurring = bodies
    shared = first.keys() & recurring.keys()
    if not shared:
        return None
    page, size = max(shared, key=lambda allocation: (allocation[1], allocation[0]))
    peak = max(body[page, size][0] for body in bodies)
    return dict(allocation_bytes=size, per_bank_bytes=size // banks, slot_count=max(2, peak),
                visible_peak_slots=peak, conservative_carry_slots=0, page_bytes=4096,
                pressure_source="COMPILED_EXPLICIT_RETIRED_TEMPORARIES",
                allocation_page_bytes=page, physical_fit_verified=False,
                sites=[body[page, size][1] for body in bodies])


def _private_classes(document, banks, device_bytes, size, budget):
    geometry = _image_allocations(document, banks, device_bytes)
    if geometry is None:
        return []
    intervals, excluded = geometry
    end = len(document["programs"][0]["operations"])
    classes = sorted((page, count) for (page, count), spans in intervals.items()
                     if count <= size and (page, count) not in excluded
                     and all(stop < end for _, stop in spans))
    # Charge every possible descriptor allocation, without credit for reuse
    # or aliasing, in addition to the seed submits' carried owners.
    demand = sum(count * len(intervals[page, count]) for page, count in classes)
    if (4096, size) not in classes or demand > budget:
        return []
    return [dict(page_bytes=page, allocation_bytes=count) for page, count in classes]


def _gradient_workspace_sites(program, loss_sites, loss, banks, demand):
    """Reuse the arena for private scratch consuming an exact published loss plane."""
    device_bytes = original_module("modular_phase_resource_geometry_001").device_bytes
    size = demand["allocation_bytes"]
    loss_outputs = [port for port, ref in enumerate(loss["programs"][0]["outputs"])
                    if _allocation_class(ref, banks, device_bytes) == (4096, size)]
    if not loss_outputs:
        return []
    metadata = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    available_bytes = size * (demand["slot_count"] - len(loss_sites) * demand["conservative_carry_slots"])
    sites = []
    for site in loss_sites:
        block, loss_event = site["block"], site["event"]
        events = program["blocks"][block]
        roots = {events[loss_event]["outputs"][port] for port in loss_outputs}
        conversions = {}
        for index in range(loss_event + 1, len(events)):
            event = events[index]
            inputs, outputs = event["inputs"], event["outputs"]
            if event["kind"] == "submit" and event["program"] == 0:
                binary = event["binary_id"]
                if any(value in roots or (value in conversions and
                       conversions[value] == (binary, port)) for port, value in enumerate(inputs)):
                    ref = metadata[binary]
                    if pin(ref["path"]) != ref:
                        raise ValueError("Stock metadata gradient consumer has a changed compiler descriptor")
                    classes = _private_classes(read(ref["path"]), banks, device_bytes, size, available_bytes)
                    if classes:
                        sites.append(dict(block=block, event=index, binary=binary, classes=classes))
            roots.difference_update(outputs)
            for value in outputs:
                conversions.pop(value, None)
            if (event["kind"] == "toLayout" and len(inputs) == len(outputs) == 1
                    and inputs[0] in roots):
                layout = program["layouts"][event["layout"]]
                if layout["program"] == 0:
                    conversions[outputs[0]] = layout["binary_id"], layout["port"]
    return sites


def bind_finite_metadata_lifetimes(program):
    """Price the last compile/load body without reserving a future training cycle."""
    from .liveness import backward, before_phi
    from .original_linear_metadata_lifetimes import suffix_keeps
    from .preparation_lifetimes import decode_direct_lifetimes, encode_direct_lifetimes

    if (program[FIELD]["contract"] != COMPLETE_CONTRACT
            or "original_source_completion_retention" in program):
        return program
    explicit = decode_direct_lifetimes(program)
    schedule = explicit["variant_schedule"]
    if schedule["startup"] or len(schedule["cycle"]) != 1:
        raise ValueError("The complete preparation workspace expects both original bodies")
    final, = schedule["cycle"]
    block, completion = final["block"], final["completion_index"]
    instructions = explicit["blocks"][block]
    lifetime = explicit["experimental_compile_load_lifetimes"]
    policy = lifetime["owner_policy"]
    pins = set(explicit["bootstrap_cache_input_cells_retained_through_device_close"])
    # The final prepared body has no terminal numerical export. Its last
    # operation still reads a valid loss descriptor and all cache pins stay live.
    completion_keep = backward(instructions[completion + 1:], pins)
    entry_keep = before_phi(final["entry_bindings"], backward(instructions, pins)) | pins
    if not entry_keep <= set(lifetime["first_completion_keep_cells"]):
        raise ValueError("Finite metadata preparation lost a required incoming owner")
    cuts = [point for point in policy["points"] if point["block"] == block]
    old_controls = [point for point in explicit["pre_backward_completion_retirement"]["points"]
                    if point["block"] == block]
    keeps = suffix_keeps(instructions, pins, pins, old_controls,
                         [point["before_event"] for point in cuts])
    if (not completion_keep <= set(lifetime["variant_completion_keep_cells"][block])
            or any(not set(keeps[point["before_event"]]) <= set(point["keep_cells"])
                   for point in cuts)):
        raise ValueError("Finite metadata ownership differs from the compiled lifetime contract")
    points = [dict(point, keep_cells=keeps[point["before_event"]]) if point["block"] == block else point
              for point in policy["points"]]
    result = dict(explicit, experimental_compile_load_lifetimes=dict(
        lifetime, owner_policy=dict(policy, points=points),
        finite_terminal_metadata=dict(block=block, completion_keep_cells=sorted(completion_keep))))
    return encode_direct_lifetimes(result)


def select(program, *, complete=False, sdk_libraries=None):
    """Size the workspace from its pressure seeds, then route the full verified walk."""
    schedule = program["variant_schedule"]
    if (program.get("direct_placement_scope") is None or program.get("trace_replay") is not False
            or program["device_schedule"]["mode"] != "full_step_resident"
            or schedule["startup"] or len(schedule["cycle"]) != 1
            or program["experimental_owned_forward"]["training_steps"] < 2
            or program.get("experimental_compile_load_lifetimes", {}).get("contract")
            != "COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1"
            or any(key in program for key in ("terminal_evaluation", "evaluation_schedule", "checkpoint_schedule",
                "public_input_transport", "experimental_compiled_workspace_offsets",
                "original_head_loss_owned_region", "original_head_loss_owned_regions"))):
        return None
    original_memory = program.get("original_prelaunch_resource_retirement")
    if not original_memory:
        return None
    if pin(original_memory["path"]) != original_memory:
        raise ValueError("Stock loss metadata workspace lost its original allocator proof")
    resource = read(original_memory["path"])["selection"]
    preflight = resource.get("allocator_preflight")
    if not preflight or pin(preflight["path"]) != preflight:
        return None
    observation = read(preflight["path"])["actual_allocator_observation"]
    banks = observation["bank_count"]
    if type(banks) is not int or banks < 1:
        return None

    blocks = ("first", schedule["cycle"][0]["block"])
    bodies_to_prepare = (("first", program["completion_indices"]["first"]),
                         (blocks[1], schedule["cycle"][0]["completion_index"]))
    device_bytes = original_module("modular_phase_resource_geometry_001").device_bytes
    for group in _loss_modules(program):
        identities = {row["image"]["binary_id"] for _, row in group}
        sites = [dict(block=block, event=index, binary=operation["binary_id"])
                 for block in blocks for index, operation in enumerate(program["blocks"][block])
                 if operation["kind"] == "submit" and operation["binary_id"] in identities]
        if tuple(site["block"] for site in sites) != blocks:
            continue
        metadata = group[0][1]["metadata"]
        if any(row["metadata"] != metadata for _, row in group) or pin(metadata["path"]) != metadata:
            continue
        loss = read(metadata["path"])
        demand = _workspace_for_image(loss, banks, device_bytes)
        if demand:
            if complete:
                return _add_cached_reshape_headroom(
                    dict(demand, contract=COMPLETE_CONTRACT, banks=banks, page_bytes=4096, sites=sites),
                    program, bodies_to_prepare, banks, observation, sdk_libraries=sdk_libraries)
            sites += _gradient_workspace_sites(program, sites, loss, banks, demand)
            return dict(demand, contract=CONTRACT, banks=banks, page_bytes=4096, sites=sites)
    if complete:
        demand = _compiled_temporary_workspace(program, bodies_to_prepare, banks, device_bytes)
        if demand is not None:
            return _add_cached_reshape_headroom(dict(demand, contract=COMPLETE_CONTRACT, banks=banks),
                                                program, bodies_to_prepare, banks, observation,
                                                sdk_libraries=sdk_libraries)
    return None
