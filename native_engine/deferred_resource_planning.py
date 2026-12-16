"""Bridge SDK storage-owner events to the existing interval packer.

The SDK construction observer supplies
actual sizes and retirements; this module does not infer SDK allocations or
invent retirement boundaries. A component trace can establish placement only
for its recorded domain, never completeness or physical fit of a training job.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import lcm
from pathlib import Path

from .segmented_workspace import (
    INTERVAL_PACKERS,
    _original_interval_packer,
    _run_interval_packer,
    verify_segmented_plan,
)
from .structural import pin


@dataclass(frozen=True)
class StorageDomain:
    """One measured, aligned, lockstep allocator domain, in per-bank bytes."""

    name: str
    buffer_type: int
    memory_layout: int
    base_per_bank: int
    capacity_per_bank: int
    bank_count: int
    alignment: int
    allocator_identity: int

    def __post_init__(self):
        fields = (self.buffer_type, self.memory_layout, self.base_per_bank,
                  self.capacity_per_bank, self.bank_count, self.alignment, self.allocator_identity)
        if (any(not isinstance(value, int) or isinstance(value, bool) for value in fields)
                or not self.name or self.allocator_identity <= 0
                or self.base_per_bank < 0 or self.capacity_per_bank <= 0
                or self.bank_count <= 0 or self.alignment <= 0
                or self.base_per_bank % self.alignment
                or self.capacity_per_bank % self.alignment):
            raise ValueError("Invalid measured storage domain")
        if self.buffer_type not in (0, 1) or self.memory_layout != 0:
            raise ValueError("A non-interleaved or unrecognized pool needs its own bank mapping")


def bank_extent(size, unit):
    """BankManager uses FreeListOpt's quantum in both pools, after page alignment."""
    if size <= 0 or unit <= 0:
        raise ValueError("Nonpositive allocator extent or granularity")
    return (size + unit - 1) // unit * unit


def storage_intervals(events, *, domain, allocation_unit=None):
    """Use physical roots once; retain alias/mirror identities without storage."""
    objects = {}
    roots = {}
    retired = set()
    receipts = []
    aliases = []
    live_bytes = peak_bytes = 0
    peak_owners = ()
    live_roots = set()
    end = len(events) + 1

    for at, event in enumerate(events):
        kind = event.get("event")
        identity = event.get("id")
        if not isinstance(identity, int) or isinstance(identity, bool) or identity < 0:
            raise ValueError("Missing actual SDK object identity")
        if kind == "describe":
            if identity in objects or not isinstance(event.get("borrowed"), bool):
                raise ValueError("Duplicate description or missing ownership contract")
            for name in ("bytes", "page_bytes", "alignment", "bytes_per_bank", "offset"):
                value = event.get(name)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ValueError(f"Missing exact SDK resource field: {name}")
            if ((event.get("pool"), event.get("layout"))
                    != (domain.buffer_type, domain.memory_layout)):
                raise ValueError("A resource requires a different physical domain")
            if (event["alignment"] <= 0 or event["alignment"] != domain.alignment
                    or event["bytes_per_bank"] % event["alignment"]):
                raise ValueError("SDK footprint is incompatible with the measured domain")
            if "owner" not in event:
                raise ValueError("Missing physical ownership field")
            parent = event["owner"]
            if parent is not None and (not isinstance(parent, int) or isinstance(parent, bool)):
                raise ValueError("Invalid physical owner identity")
            if parent is None:
                if event.get("allocator_identity") != domain.allocator_identity:
                    raise ValueError("Physical owner belongs to an unknown allocator domain")
                if event["borrowed"] or event["offset"]:
                    raise ValueError("A storage root cannot be borrowed or offset")
                if (bool(event["bytes"]) != bool(event["bytes_per_bank"])
                        or (event["bytes"] and not event["page_bytes"])):
                    raise ValueError("A nonempty root has no physical footprint")
                if event["bytes_per_bank"] * domain.bank_count < event["bytes"]:
                    raise ValueError("Physical bank footprint cannot hold the described storage")
                root = identity
                if event["bytes_per_bank"]:
                    generation = len(roots) + 1
                    # The description remains unrounded for alias checks. Only
                    # roots consume physical storage, including bank padding.
                    unit = domain.alignment if allocation_unit is None else allocation_unit
                    if unit % domain.alignment:
                        raise ValueError("Bank manager granularity violates the tensor alignment")
                    reserved = bank_extent(event["bytes_per_bank"], unit)
                    roots[root] = dict(generation=generation, birth=at, death=end,
                                       bytes_per_bank=reserved, alignment=unit, object_id=root)
                    live_roots.add(root)
                    live_bytes += reserved
                    if live_bytes > peak_bytes:
                        peak_bytes = live_bytes
                        peak_owners = tuple(sorted(live_roots))
                    receipts.append([0, 0, 0, at, 0, 0, generation, None,
                                     reserved, event["bytes"], unit, 0, len(receipts)])
            else:
                if parent not in objects or parent in retired:
                    raise ValueError("Alias or mirror has no live described owner")
                root = objects[parent]["root"]
                if root in retired:
                    raise ValueError("Alias refers to a retired physical owner")
                owner = objects[root]["description"]
                if event["offset"] + event["bytes"] > owner["bytes"]:
                    raise ValueError("Alias extent exceeds its original physical owner")
                if event["bytes_per_bank"] > owner["bytes_per_bank"]:
                    raise ValueError("Alias page geometry exceeds its per-bank physical owner")
                aliases.append(dict(object_id=identity, parent_id=parent, root_id=root,
                                    logical_offset=event["offset"], bytes=event["bytes"],
                                    borrowed=event["borrowed"]))
            objects[identity] = dict(root=root, description=dict(event))
        elif kind == "retire":
            if identity not in objects or identity in retired:
                raise ValueError("Retirement has no unique preceding description")
            retired.add(identity)
            if identity in roots:
                owner = roots[identity]
                owner["death"] = at
                live_roots.remove(identity)
                live_bytes -= owner["bytes_per_bank"]
                receipts.append([1, 0, 0, at, 0, 0, owner["generation"], None,
                                 owner["bytes_per_bank"], 0, owner["alignment"], 0, len(receipts)])
        else:
            raise ValueError(f"Unaccounted SDK resource event: {kind}")
    return dict(
        intervals=list(roots.values()), aliases=aliases,
        snapshot=dict(physical_segments_base_and_per_bank_bytes=[
            [domain.base_per_bank, domain.capacity_per_bank]], allocation_receipts=receipts),
        object_count=len(objects), root_count=len(roots), alias_count=len(aliases),
        peak_per_bank=peak_bytes, peak_owner_ids=list(peak_owners),
        live_at_boundary=sorted(live_roots),
        retirements_inferred=False, addresses_unbound=True,
    )


def collected_storage_events(graph):
    """Validate SDK event composition before projecting its storage lifetimes.

    Keep actual program/upload/controller boundaries in the ownership check;
    filtering to allocations first would hide a use of a retired generation.
    This grants no admission for uncollected CBs, kernels or command storage.
    """
    if (graph.get("scope") != "ACTUAL_SDK_RESOURCE_EVENTS;NOT_COMPLETE_TRAINING_ADMISSION"
            or graph.get("complete_training_program") is not False
            or graph.get("retirements_inferred") is not False):
        raise ValueError("Unknown or overstated SDK collection contract")
    buffers, programs, events = (graph[name] for name in ("buffer_events", "programs", "events"))
    known, descriptions, retired = {}, {}, set()
    next_buffer = next_program = next_upload = 0

    def live_owner(identity):
        if identity not in known or identity in retired or known[identity] in retired:
            raise ValueError("Resource effect uses an unknown or retired physical owner")
        return known[identity]

    def live_roots():
        return sorted(identity for identity, root in known.items()
                      if identity == root and identity not in retired)

    for ordinal, event in enumerate(events):
        if event.get("ordinal") != ordinal:
            raise ValueError("SDK resource event order is incomplete")
        kind = event.get("kind")
        if kind == "buffer":
            if event.get("buffer_event") != next_buffer or next_buffer >= len(buffers):
                raise ValueError("SDK allocation/lifetime event was dropped or reordered")
            buffer = buffers[next_buffer]
            next_buffer += 1
            identity = buffer["id"]
            if buffer["event"] == "describe":
                if identity in known:
                    raise ValueError("SDK physical generation was described twice")
                parent = buffer["owner"]
                known[identity] = identity if parent is None else live_owner(parent)
                descriptions[identity] = buffer
            elif buffer["event"] == "retire":
                if identity not in known or identity in retired:
                    raise ValueError("SDK generation lacks a unique description before retirement")
                retired.add(identity)
            else:
                raise ValueError("Unknown SDK storage event")
        elif kind == "program":
            if event.get("program") != next_program or next_program >= len(programs):
                raise ValueError("SDK program/cache event was dropped or reordered")
            program = programs[next_program]
            next_program += 1
            if (program.get("ordinal") != ordinal or not program.get("operation")
                    or not program.get("canonical_key")):
                raise ValueError("SDK program lost its actual factory/cache identity")
            # Old captures have plain text operation keys. Reflected keys
            # include arbitrary bytes and are encoded losslessly by the collector.
            if "canonical_key_encoding" in program:
                key = program["canonical_key"]
                if program["canonical_key_encoding"] != "hex" or not isinstance(key, str):
                    raise ValueError("Unknown SDK cache key encoding")
                raw = bytes.fromhex(key)
                if raw.hex() != key or not raw.startswith(program["operation"].encode("utf-8")):
                    raise ValueError("SDK program key lost its operation identity")
            resources = {}
            for resource in program["resources"]:
                identity = resource["id"]
                if identity in resources or live_owner(identity) != resource["owner"]:
                    raise ValueError("SDK program resource has inconsistent physical ownership")
                for field in ("context", "device", "bytes", "root_bytes", "offset", "page_bytes",
                              "aligned_page_bytes", "aligned_bytes", "bytes_per_bank", "alignment",
                              "pool", "layout", "bottom_up", "sub_device_id", "shard", "distribution"):
                    if (field not in resource or field not in descriptions[identity]
                            or descriptions[identity][field] != resource[field]):
                        raise ValueError(f"SDK program physical contract changed without a lifetime event: {field}")
                resources[identity] = resource
            for slot in program["typed_slots"]:
                if slot["resource"] not in resources:
                    raise ValueError("SDK typed address slot lacks its live resource contract")
                resource = resources[slot["resource"]]
                offset = slot["offset"]
                kind = slot["kind"]
                if (type(offset) is not int or offset < 0 or type(kind) is not int or kind not in (0, 1, 2)
                        or (kind == 1 and offset != 0)
                        or (kind == 2 and resource["pool"] != 1)
                        or (offset and offset >= resource["bytes_per_bank"])
                        or (kind == 0 and offset and (offset >= resource["page_bytes"]
                             or resource["alignment"] <= 0 or offset % resource["alignment"]))):
                    raise ValueError("Invalid SDK typed address displacement")
            compiled = program.get("compiled_resources")
            if compiled is not None and compiled.get("kernel_binary_owner") is not None:
                owner = compiled["kernel_binary_owner"]
                if live_owner(owner) != owner or descriptions[owner]["bytes"] != compiled["binary_bytes"]:
                    raise ValueError("SDK kernel binary has no matching live physical owner")
        elif kind == "upload":
            if event.get("upload") != next_upload:
                raise ValueError("SDK initializer upload was dropped or reordered")
            next_upload += 1
            live_owner(event["destination"])
        elif kind == "boundary":
            if not event.get("name") or event.get("live_roots") != live_roots():
                raise ValueError("SDK controller boundary changed the live owner set")
        else:
            raise ValueError("Unaccounted SDK resource effect")
    if (next_buffer != len(buffers) or next_program != len(programs)
            or next_upload != graph["upload_count"] or graph["live_roots"] != live_roots()):
        raise ValueError("SDK resource collection is incomplete at its terminal boundary")
    return buffers


def plan_collected_storage(graph, *, domain, directory, packer=None):
    """Apply the existing interval planner to a validated SDK ownership graph."""
    events = collected_storage_events(graph)
    result = plan_storage_intervals(events, domain=domain, directory=directory, packer=packer)
    result["actual_sdk_programs_checked"] = len(graph["programs"])
    result["actual_sdk_compiled_programs_recorded"] = sum(
        program.get("compiled_resources") is not None for program in graph["programs"])
    result["actual_sdk_binary_dependencies_checked"] = sum(
        (program.get("compiled_resources") or {}).get("kernel_binary_owner") is not None
        for program in graph["programs"])
    result["actual_sdk_uploads_checked"] = graph["upload_count"]
    result["snapshot_bytes"] = graph["snapshot_bytes"]
    result["controller_boundaries"] = [event["name"] for event in graph["events"]
                                       if event["kind"] == "boundary"]
    return result


def plan_interleaved_storage(graph, *, dram, l1_receipt, directory, packer=None):
    """Pack a closed interleaved trace, keeping classic static CB intervals clear.

    Validate lifetimes across pools before splitting the event stream. The
    SDK's top-down lockstep L1 bank manager shares its minimum allocation
    granularity with DRAM. Charge each root at that granularity.
    A common CB floor is conservative across programs. A miss against that
    floor cannot establish that the device is too small.
    """
    buffers = collected_storage_events(graph)
    fields = dict(l1_receipt)
    if (fields.pop("allocated_per_bank") != 0
            or fields.pop("largest_free_per_bank") != fields["capacity_per_bank"]):
        raise ValueError("Need the actual free L1 intervals for an occupied or fragmented domain")
    l1 = StorageDomain(**fields)
    if (dram.buffer_type != 0 or l1.buffer_type != 1
            or l1.allocator_identity != dram.allocator_identity):
        raise ValueError("Inconsistent DRAM and L1 allocator descriptors")
    unit = lcm(l1.alignment, dram.alignment)
    end = l1.base_per_bank + l1.capacity_per_bank
    if end % unit:
        raise ValueError("L1 upper address is incompatible with the bank manager")
    floor = l1.base_per_bank
    for program in graph["programs"]:
        compiled = program.get("compiled_resources")
        if not compiled or compiled.get("scope") != "ORIGINAL_COMPILED_CLASSIC_PROGRAM_METADATA":
            raise ValueError("Static L1 placement needs the actual compiled program metadata")
        regions = compiled["static_l1_regions"]
        cores = {tuple(region["core"]) for region in regions}
        if not regions or len(regions) != len(cores) or len(cores) != compiled["active_cores"]:
            raise ValueError("Incomplete per-core L1 regions")
        for region in regions:
            if not region["intervals"]:
                raise ValueError("Missing compiled L1 region")
            for start, stop in region["intervals"]:
                if not l1.base_per_bank <= start < stop <= end:
                    raise ValueError("Compiled L1 interval outside the measured domain")
                floor = max(floor, stop)
    floor = (floor + unit - 1) // unit * unit
    by_pool = {0: [], 1: []}
    pools = {}
    for event in buffers:
        identity = event["id"]
        if event["event"] == "describe":
            pool = event["pool"]
            if (pool not in by_pool or event["layout"] != 0 or event["shard"] is not None
                    or event["distribution"] is not None or event["sub_device_id"] is not None
                    or (event["allocator_identity"] != dram.allocator_identity and
                        (event["owner"] is None or not event["borrowed"]))):
                raise ValueError("Resource needs additional physical mapping or allocator information")
            # A device-local borrowed mirror can reference the local allocator.
            # Only the mesh root is allocated and must belong to this domain.
            if event["owner"] is not None and pools[event["owner"]] != pool:
                raise ValueError("Alias changed physical pool")
            if pool == 1 and event["bottom_up"]:
                raise ValueError("Need the actual top-down L1 bank allocation footprint")
            pools[identity] = pool
        by_pool[pools[identity]].append(event)
    if not any(by_pool.values()) or not graph["programs"]:
        raise ValueError("Expected live storage contracts and compiled programs")
    root = Path(directory)
    root.mkdir()
    dram_plan = plan_storage_intervals(by_pool[0], domain=dram, directory=root/"dram", packer=packer)
    result = dict(scope="INTERLEAVED_STORAGE_ONLY", complete_training_program=False,
                  requires_selection_recheck=True, static_l1_end_per_bank=floor,
                  dram=dram_plan, status="NO_COMBINED_PLACEMENT_PROVEN")
    if end <= floor:
        return result
    # Reuse the original packer. Reflect offsets so that low addresses remain
    # available to the SDK selector, then independently verify the result.
    window = StorageDomain(**dict(fields, base_per_bank=floor, capacity_per_bank=end-floor))
    local = plan_storage_intervals(by_pool[1], domain=window, directory=root/"l1",
                                   packer=packer, _l1_unit=unit)
    result["l1"] = local
    # An execution can use static per-core CBs with every dynamically sized
    # tensor in DRAM. The SDK L1 domain, compiled regions and selector inputs
    # above are still mandatory even when there are no L1 buffer intervals.
    if all(p["status"] == ("RECORDED_DOMAIN_PLACEMENT_VERIFIED" if by_pool[pool]
                           else "NO_PHYSICAL_STORAGE_REQUESTS")
           for pool, p in ((0, dram_plan), (1, local))):
        records = {}
        for plan in (dram_plan, local):
            if plan["status"] == "NO_PHYSICAL_STORAGE_REQUESTS":
                continue
            for owner, offset in zip(plan["intervals"], plan["placement"]["requests"], strict=True):
                records[owner["object_id"]] = dict(
                    id=owner["object_id"], pool=plan["domain"]["buffer_type"],
                    address=plan["domain"]["base_per_bank"] + offset["offset_per_bank"],
                    bytes_per_bank=owner["bytes_per_bank"])
        live = {}
        snapshots = []
        for event in graph["events"]:
            if event["kind"] == "buffer":
                effect = buffers[event["buffer_event"]]
                obj = effect["id"]
                if obj in records:
                    if effect["event"] == "describe":
                        live[obj] = records[obj]
                    else:
                        del live[obj]
            elif event["kind"] == "program":
                index = event["program"]
                program = graph["programs"][index]
                # Serialize only the L1 input needed by the SDK selector.
                # Kernel binary DRAM can be acquired after that selection.
                allocations = [entry for entry in live.values() if entry["pool"] == 1]
                snapshots.append(dict(program=index, allocations=allocations,
                    available_l1=min((x["address"] for x in allocations), default=end)-l1.base_per_bank,
                    cache_hash=program["cache_hash"], factory=program["factory"]))
        result["l1_selection_inputs"] = snapshots
        result["status"] = "INTERLEAVED_STORAGE_VERIFIED_PENDING_SELECTION"
    return result


def fenced_binding_contract(graph, plan):
    """Bind whole interleaved owners at explicit controller completion fences.

    Descriptions and retirements come from the SDK. A fence is a promise made by
    the submitter to drain the recorded prefix before advancing the allocator.
    No retirement may be rounded earlier and no transient may cross a fence by
    assumption. Only the cache's binary owners may outlive the final fence.
    """
    if plan["status"] != "INTERLEAVED_STORAGE_VERIFIED_PENDING_SELECTION":
        raise ValueError("Binding needs a verified placement")
    buffers = collected_storage_events(graph)
    epoch = 0
    lifetimes, roots, owners, cached = {}, {}, {}, set()
    for event in graph["events"]:
        if event["kind"] == "boundary":
            if event["name"] != f"completion/{epoch}":
                raise ValueError("Missing ordered completion promise")
            epoch += 1
        elif event["kind"] == "buffer":
            effect = buffers[event["buffer_event"]]
            key = effect["id"]
            if effect["event"] == "describe":
                owner = effect["owner"]
                roots[key] = key if owner is None else roots[owner]
                if owner is None:
                    owners[key] = effect
                    lifetimes[key] = [epoch, None]
            elif key in owners:
                lifetimes[key][1] = epoch
        elif event["kind"] == "program":
            compiled = graph["programs"][event["program"]]["compiled_resources"]
            if compiled["binary_bytes"]:
                cached.add(compiled["kernel_binary_owner"])
    if not epoch or set(graph["live_roots"]) != cached:
        raise ValueError("Unsealed terminal resources or missing completion")
    for key in cached:
        lifetimes[key][1] = epoch
    if any(stop is None or start >= stop for start,stop in lifetimes.values()):
        raise ValueError("Unfenced transient lifetime requires an explicit completion contract")
    bindings = []
    totals = {}
    for pool in ("dram", "l1"):
        placed = plan[pool]
        domain = placed["domain"]
        if placed["status"] == "NO_PHYSICAL_STORAGE_REQUESTS":
            totals[pool] = dict(peak=0, span=0, bank_padding_bytes=0)
            continue
        if placed["status"] != "RECORDED_DOMAIN_PLACEMENT_VERIFIED":
            raise ValueError("Unknown domain placement")
        extents = []
        padding = 0
        for interval, request in zip(placed["intervals"], placed["placement"]["requests"], strict=True):
            key = interval["object_id"]
            owner = owners[key]
            length = owner["bytes_per_bank"]
            start = domain["base_per_bank"] + request["offset_per_bank"]
            birth, death = lifetimes[key]
            if (owner["pool"] != domain["buffer_type"] or request["bytes_per_bank"] != length
                    or owner["allocator_identity"] != domain["allocator_identity"]
                    or not length or start % owner["alignment"]):
                raise ValueError("Physical owner changed after placement")
            extents.append((start,start+length))
            padding += domain["bank_count"]*length - owner["bytes"]
            bindings.append(dict(generation=key, address=start, birth=birth, death=death,
                                 **{field:owner[field] for field in
                                    ("pool","bytes","page_bytes","bytes_per_bank","alignment","bottom_up")}))
        totals[pool] = dict(peak=placed["peak_per_bank"], bank_padding_bytes=padding,
                            span=max(e for _,e in extents)-min(s for s,_ in extents))
    if {b["generation"] for b in bindings} != set(owners) or len(bindings)!=len(owners):
        raise ValueError("Incomplete set of physical owners")
    return dict(scope="CONTROLLER_FENCED_INTERLEAVED_OWNERS", complete_training_program=False,
                epochs=epoch, cached_generations=sorted(cached), bindings=bindings,
                static_l1_end=plan["static_l1_end_per_bank"], per_bank=totals)


def _contiguous_pressure_order(rows):
    """Order the existing duration packer around the most contested large extents.

    Each live extent contributes its size once per byte requiring contiguous
    placement. Insert a strictly monotone gap after the highest-pressure
    cut. This prioritizes that live set while retaining the original order
    within each group. Birth/death ties, overlap, alignment, fences, the SDK
    allocation order and the numerical schedule cannot change.
    """
    deltas = {}
    for birth, death, size, _ in rows:
        deltas[birth] = deltas.get(birth, 0) + size * size
        deltas[death] = deltas.get(death, 0) - size * size
    pressure = maximum = 0
    cut = None
    for event in sorted(deltas):
        pressure += deltas[event]
        if pressure > maximum:
            maximum, cut = pressure, event
    if pressure or cut is None:
        raise ValueError("Unbalanced physical lifetime intervals")
    gap = max(deltas) + 1
    if 2 * gap > (1 << 64):
        raise ValueError("Interval ordering exceeds the original packer ABI")

    def rank(t):
        return t + gap if t > cut else t

    return cut, [[rank(b), rank(d), size, alignment] for b, d, size, alignment in rows]


def plan_storage_intervals(events, *, domain, directory, packer=None, _l1_unit=None):
    """Feed exact recorded lifetimes to the original packer, with its overlap check.

    `packer` is the original pinned executable, useful for isolated SDK controls.
    Ordinary engine integration can use the existing original-resource scope.
    No result from this function grants complete-program admission.
    """
    if (domain.buffer_type == 1) != (_l1_unit is not None):
        raise ValueError("L1 placement requires verified compiled L1 intervals")
    graph = storage_intervals(events, domain=domain, allocation_unit=_l1_unit)
    output = Path(directory)
    output.mkdir()
    base = dict(scope="RECORDED_STORAGE_DOMAIN_ONLY;NOT_COMPLETE_TRAINING_ADMISSION",
                complete_training_program=False, numerical_program_changed=False,
                domain=vars(domain), **graph)
    if graph["peak_per_bank"] > domain.capacity_per_bank:
        if _l1_unit is not None:
            return dict(base, status="NO_PLACEMENT_ABOVE_SHARED_CB_FLOOR")
        return dict(base, status="VERIFIED_LIVE_BYTES_EXCEED_DOMAIN",
                    deficit_per_bank=graph["peak_per_bank"] - domain.capacity_per_bank)
    if not graph["intervals"]:
        return dict(base, status="NO_PHYSICAL_STORAGE_REQUESTS")
    if packer is None:
        executable, identity = _original_interval_packer()
    else:
        executable = Path(packer).resolve(strict=True)
        identity = pin(executable)
        if identity["sha256"] not in INTERVAL_PACKERS:
            raise ValueError("Original offline interval packer changed")
    rows = [[r["birth"], r["death"], r["bytes_per_bank"], _l1_unit or r["alignment"]]
            for r in graph["intervals"]]
    packed = _run_interval_packer(
        executable, output / "INTERVALS.txt", output / "OFFSETS.txt", domain.capacity_per_bank, rows)
    if packed is None:
        # First preserve all already-working selections. The retry changes
        # only packing priority and never consumes an edited lifetime proof.
        cut, ranked = _contiguous_pressure_order(rows)
        packed = _run_interval_packer(
            executable, output / "RANKED_INTERVALS.txt", output / "RANKED_OFFSETS.txt",
            domain.capacity_per_bank, ranked, duration_only=True)
        base["contiguous_priority_cut"] = cut
    if packed is None:
        return dict(base, status="NO_PLACEMENT_FOUND;NOT_CAPACITY_PROOF", packer=identity)
    positions, order, direction = packed
    if len(positions) != graph["root_count"]:
        raise ValueError("Original packer returned an incomplete assignment")
    if _l1_unit is not None and direction == "low":
        positions = [domain.capacity_per_bank - offset - row["bytes_per_bank"]
                     for row, offset in zip(graph["intervals"], positions, strict=True)]
    if _l1_unit is not None and any(offset % _l1_unit for offset in positions):
        raise ValueError("L1 placement violates bank granularity")
    placement = dict(
        contract="SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1",
        exact_SDK_free_sequence_retained=True,
        segments_per_bank=[domain.capacity_per_bank],
        requests=[dict(generation=row["generation"], bytes_per_bank=row["bytes_per_bank"],
                       alignment=row["alignment"], segment=0, offset_per_bank=offset)
                  for row, offset in zip(graph["intervals"], positions, strict=True)],
    )
    checked = verify_segmented_plan(graph["snapshot"], placement)
    return dict(base, status="RECORDED_DOMAIN_PLACEMENT_VERIFIED", packer=identity,
                placement=placement, order=order, direction=direction,
                reflected_for_l1=_l1_unit is not None and direction == "low",
                independent_overlap_check=checked)


def _private_l1_scope(observation, domain):
    """Prove rounded private views separately from their interleaved L1 parents.

    The controller reserves these parents *before* metadata. Their view
    journal can therefore span multiple DRAM arenas. The allocator owns the
    parents and the controller owns the exact suballocation/free sequence.
    """
    entry = observation["private_L1_workspace"]
    end = observation["private_L1_allocation_receipts"]
    if not entry["enabled"] and not end.get("enabled"):
        if end.get("SDK_allocations_routed") or end.get("allocation_receipts"):
            raise ValueError("L1 receipts without an arena")
        return None
    if not entry["enabled"] or not end["enabled"] or entry["memory_domain"] != end["memory_domain"]:
        raise ValueError("Changed private arena ownership")
    if end["memory_domain"] != "L1":
        raise ValueError("Unverified private L1 domain")
    key = "physical_segments_base_and_per_core_bytes"
    spans = end[key]
    rows = end["allocation_receipts"]
    if (not spans or spans != entry[key] or entry["actual_L1_banks"] != domain["banks"]
            or end["reserved_global_bytes"] != entry["reserved_global_bytes"]
            or entry["SDK_allocations_routed"] or entry["allocation_receipts"]
            or not end["real_MeshBuffer_roots_retained_until_terminal_close"]
            or sum(n for a,n in spans)*domain["banks"] != end["reserved_global_bytes"]
            or any(a < domain["base"] or a+n > domain["base"]+domain["capacity"] or n <= 0
                   or a % domain["alignment"] or n % domain["alignment"] for a,n in spans)):
        raise ValueError("Changed private L1 roots")
    # The private arena uses the same allocation/retirement/cell-binding
    # receipt format as DRAM. Check every binding in generation order before
    # projecting the journal onto the SDK allocation/free stream.
    from .segmented_workspace import complete_workspace_placement

    snapshot = dict(end, physical_segments_base_and_per_bank_bytes=spans)
    requests = []
    for row in rows:
        kind, gen, addr, size, extent, align, idx = row[0], *row[6:12]
        if kind == 0:
            if (not 0 <= idx < len(spans) or not 0 < extent <= size
                    or align <= 0 or addr % align or size % align):
                raise ValueError("Invalid private L1 view")
            requests.append(dict(generation=gen, segment=idx, bytes_per_bank=size,
                                 alignment=align, offset_per_bank=addr-spans[idx][0]))
        elif kind == 2 and (gen <= 0 or not 0 <= idx < len(spans)
                           or size <= 0 or size != extent or align <= 0 or addr % align):
            raise ValueError("Unowned or misaligned private L1 cell")
    demand = complete_workspace_placement(snapshot, place=False)
    plan = dict(contract="SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1", exact_SDK_free_sequence_retained=True,
                segments_per_bank=[n for a,n in spans], requests=requests)
    proof = verify_segmented_plan(snapshot, plan)
    if (proof["requests"] != demand["requests"]
            or proof["final_live_per_bank"] != demand["final_live_per_bank"]
            or proof["peak_per_bank"] != demand["peak_per_bank"]
            or proof["peak_per_bank"] * domain["banks"] != end["peak_live_routed_bytes"]):
        raise ValueError("Incomplete private L1 view proof")
    return dict(journal=end, proof=proof)


def verify_recorded_placement(observation, stream, domains, metadata=()):
    """Verify an exact SDK recording before binding to its physical counterpart.

    Separate interleaved storage roots from borrowed workspace allocations by
    cross-checking each latter operation against its actual arena generation.
    The first version deliberately declines unclassified storage, global CBs,
    fragmented startup domains and non-interleaved private pools. No capacity conclusion
    follows from a decline. This is only an admission to *prepare* the device.
    """
    if (observation.get("contract") != "SDK_MOCK_ENCODED_PRELAUNCH_ONLY"
            or observation["status"] != "MOCK_RECORDING_ONLY" or not observation["device_closed"]
            or observation["physical_devices_opened"] or observation["admission"]
            or observation["completed_updates"] or not observation["physical_data_checks_pending"]):
        raise ValueError("Need an uncommitted record-only controller observation")
    workspace = observation["physical_workspace"]
    segments = workspace["physical_segments_base_and_per_bank_bytes"]
    receipts = workspace["allocation_receipts"]
    private = _private_l1_scope(observation, domains["l1"])
    if not segments:
        raise ValueError("Unverified physical workspace domains")
    if any(row[0] not in (0,1,2) for row in receipts):
        raise ValueError("Unknown workspace receipt")
    requests = [dict(generation=row[6], segment=row[11], bytes_per_bank=row[8],
                     alignment=row[10], offset_per_bank=row[7]-segments[row[11]][0])
                for row in receipts if row[0] == 0]
    offsets = dict(contract="SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1",
                   exact_SDK_free_sequence_retained=True,
                   segments_per_bank=[size for _,size in segments], requests=requests)
    workspace_proof = verify_segmented_plan(workspace, offsets)
    dram, l1 = domains["dram"], domains["l1"]
    if (workspace_proof["peak_per_bank"]*dram["banks"] !=
            workspace["peak_live_routed_workspace_bytes_NOT_total_device_peak"]
            or sum(offsets["segments_per_bank"])*dram["banks"] != workspace["reserved_global_bytes"]):
        raise ValueError("Routed physical totals changed")
    phases = []
    for snapshot in metadata:
        spans = snapshot["physical_segments_base_and_per_bank_bytes"]
        rows = snapshot["allocation_receipts"]
        phase = dict(offsets, segments_per_bank=[n for _, n in spans],
                     requests=[dict(generation=r[6], segment=r[11], bytes_per_bank=r[8],
                                    alignment=r[10], offset_per_bank=r[7]-spans[r[11]][0])
                               for r in rows if r[0]==0])
        checked = verify_segmented_plan(snapshot, phase)
        if (not phase["requests"] or checked["final_live_per_bank"]
                or checked["peak_per_bank"]*dram["banks"] != snapshot["peak_live_routed_workspace_bytes_NOT_total_device_peak"]
                or sum(phase["segments_per_bank"])*dram["banks"] != snapshot["reserved_global_bytes"]):
            raise ValueError("Metadata workspace was not fully accounted for and drained")
        phases.append(dict(workspace=phase, segments=spans, receipts=rows))
    phase_index = 0
    spans = []
    actions = iter(())
    base, capacity, banks = dram["base"], dram["capacity"], dram["banks"]
    l1_floor = l1["base"]
    roots, owners, active, parents, root_events, root_requests = [], {}, set(), {}, [], []
    alias_generations = {}
    commands, recorded, sealed = [], [], False
    cb_count = empty_cb_count = padding = retire_count = 0
    live = peak = peak_padding = 0
    l1_live = l1_peak = simultaneous = 0
    l1_low = l1["base"] + l1["capacity"]
    l1_spans = private["journal"]["physical_segments_base_and_per_core_bytes"] if private else []
    l1_actions = (row for row in private["journal"]["allocation_receipts"] if row[0] != 2) if private else iter(())
    l1_parents, l1_aliases = {}, {}
    first_device = None
    command_rows = observation["actual_region_command_bytes"]
    last_allocation = None
    previous_event = None
    def enter_arena(physical, rows):
        nonlocal spans, actions
        if parents or alias_generations or next(actions, None) is not None:
            raise ValueError("Overlapping arena ownership")
        spans = physical
        for idx, (addr, extent) in enumerate(spans):
            match, = [k for k in active if owners[k] and owners[k]["pool"] == 0 and owners[k]["address"] == addr
                      and owners[k]["per_bank"] == extent]
            parents[idx] = match
        if len(set(parents.values())) != len(spans):
            raise ValueError("Duplicate arena root")
        actions = iter(row for row in rows if row[0]!=2)

    for index, row in enumerate(stream):
        if row["seq"]!=index:
            raise ValueError("Missing SDK event")
        kind = row["op"]
        if sealed:
            if kind not in ("end_cb", "retire"):
                raise ValueError("Operation after replay boundary")
            continue
        if kind=="stage":
            name = row["name"]
            if name == "recording_workspace_begin":
                # The final metadata walk can consume allocations from the
                # recording arena before any command region is opened.
                if recorded or parents or phase_index != len(phases):
                    raise ValueError("Out-of-order recording workspace binding")
                enter_arena(segments, receipts)
            elif name.startswith("record/"):
                if not recorded:
                    if phase_index != len(phases):
                        raise ValueError("Incomplete metadata preparation")
                    if not parents:  # Older journals with no pre-recording views.
                        enter_arena(segments, receipts)
                recorded.append(name[7:])
            elif name.startswith("metadata_begin/"):
                if recorded or name != f"metadata_begin/{phase_index+1}" or phase_index >= len(phases):
                    raise ValueError("Out-of-order metadata allocation scope")
                enter_arena(phases[phase_index]["segments"], phases[phase_index]["receipts"])
            elif name.startswith("metadata_end/"):
                if (name != f"metadata_end/{phase_index+1}" or not parents or recorded
                        or alias_generations or next(actions, None) is not None):
                    raise ValueError("Metadata boundary still has live aliases or incomplete receipts")
                phase_index += 1
                parents.clear()
                spans = []
            elif name.startswith("trace_sealed/"):
                command = command_rows[len(commands)]
                if (name[13:] != command["block"] or previous_event!="allocate"
                        or last_allocation is None or last_allocation["bottom_up"]
                        or last_allocation["bytes"]!=command["command_bytes"]):
                    raise ValueError("Command storage has no corresponding physical owner")
                commands.append(command)
            elif name=="before_first_replay":
                sealed=True
        elif kind=="cb":
            if (row["global"] or not isinstance(row["cores"], list) or row["bytes"]<=0
                    or row["address"]<l1["base"] or row["address"]%l1["alignment"]):
                raise ValueError("Unaccounted circular buffer")
            x,y=domains["grid"]
            if any(not (0<=a<=c<x and 0<=b<=d<y) for a,b,c,d in row["cores"]):
                raise ValueError("CB outside worker grid")
            # ProgramImpl reports the descriptor even when no core ranges
            # intersect an allocator. Keep its entire extent in the common floor.
            empty_cb_count+=int(not row["cores"])
            cb_count+=1
            l1_floor=max(l1_floor,row["address"]+row["bytes"])
        elif kind=="allocate":
            if first_device is None:
                first_device=row["device"]
            pool = row["pool"]
            domain = l1 if pool == 1 else dram
            if (row["device"] != first_device or row["id"] in owners or row["layout"] or pool not in (0, 1)
                    or row["alignment"]!=domain["alignment"] or row["address"]%domain["alignment"]
                    or row["bytes"]<=0 or row["page"]<=0 or row["bytes"]%row["page"]):
                raise ValueError("Unaccounted physical owner, layout or domain")
            size = row["per_bank"]
            address = row["address"]
            aligned_page = (row["page"]+row["alignment"]-1)//row["alignment"]*row["alignment"]
            width = domain["banks"]
            if (row["bytes"]//row["page"]+width-1)//width*aligned_page != size:
                raise ValueError("Page and bank size disagree")
            last_allocation = None
            active.add(row["id"])
            arena, holders = (l1_spans, l1_parents) if pool else (spans, parents)
            parent = next((i for i,(a,n) in enumerate(arena)
                           if i in holders and holders[i] in active and a<=address<a+n), None)
            if parent is not None:
                ref = next(l1_actions if pool else actions, None)
                if not ref or (ref[0],ref[7],ref[9],ref[11])!=(0,address,size,parent):
                    raise ValueError("Unproved workspace suballocation")
                if pool:
                    l1_aliases[row["id"]] = ref[6]
                else:
                    alias_generations[row["id"]]=ref[6]
                owners[row["id"]]=None
            else:
                generation=len(roots)+1
                owner={k:row[k] for k in ("pool","bytes","page","alignment","address","per_bank","bottom_up")}
                roots.append(owner)
                owners[row["id"]]=owner
                last_allocation=owner
                # Views already have their own arena offsets. Only actual
                # allocator roots acquire FreeListOpt's minimum allocation.
                quantum = dram["alignment"]
                if (quantum % domain["alignment"] or address % quantum
                        or (pool and row["bottom_up"])):
                    raise ValueError("Invalid bank alignment or L1 direction")
                reserved = bank_extent(size, quantum)
                root_events.append([0,0,0,index,0,0,generation,address,reserved,row["bytes"],quantum])
                root_requests.append(dict(generation=generation,segment=pool,bytes_per_bank=reserved,
                                          alignment=quantum,offset_per_bank=address-domain["base"]))
                if pool:
                    if [address, size] in l1_spans:
                        l1_parents[l1_spans.index([address, size])] = row["id"]
                    l1_low = min(l1_low, address)
                    l1_live += reserved
                    l1_peak = max(l1_peak, l1_live)
                else:
                    live+=size
                    padding+=banks*size-row["bytes"]
                    if live>peak:
                        peak,peak_padding=live,padding
                simultaneous = max(simultaneous,live+l1_live)
                owner["generation"]=generation
        elif kind=="retire":
            key=row["id"]
            if key not in active:
                raise ValueError("Retirement without a unique live generation")
            active.remove(key)
            owner=owners[key]
            if owner is None:
                ref=next(l1_actions if key in l1_aliases else actions,None)
                aliases = l1_aliases if key in l1_aliases else alias_generations
                if not ref or (ref[0],ref[6],ref[7])!=(1,aliases.pop(key),row["address"]):
                    raise ValueError("Unmatched workspace retirement")
            else:
                if key in parents.values() or key in l1_parents.values() or row["address"]!=owner["address"]:
                    raise ValueError("Premature root retirement or changed address")
                owner["death"]=len(roots)
                root_events.append([1,0,0,index,0,0,owner["generation"]])
                if owner["pool"]:
                    l1_live -= bank_extent(owner["per_bank"], dram["alignment"])
                else:
                    live-=owner["per_bank"]
                    padding-=banks*owner["per_bank"]-owner["bytes"]
                retire_count+=1
        elif kind!="end_cb":
            raise ValueError("Unknown recording event")
        previous_event=kind
    if (not sealed or not commands or commands!=command_rows or not cb_count or len(parents)!=len(segments)
            or len(recorded)!=observation["recorded_bodies"] or next(actions,None) is not None
            or l1_floor>l1_low or len(l1_parents)!=len(l1_spans) or next(l1_actions,None) is not None
            or sum(c["command_bytes"] for c in commands)!=observation["command_buffer_bytes"]
            or observation["command_buffer_bytes"]>=2**32):
        raise ValueError("Incomplete replay boundary or unsupported placement")
    counts=observation["passive_allocator_observation"]
    if (not counts["enabled"] or counts["original_allocation_samples"]!=len(roots)
            or counts["routed_arena_view_allocations_NOT_new_physical_owners"]!=len(requests)+sum(
                len(phase["workspace"]["requests"]) for phase in phases)+(private["proof"]["requests"] if private else 0)
            or counts["original_failed_allocations"] or counts["maximum_observed_registered_mesh_DRAM_allocated_bytes"]!=peak*banks):
        raise ValueError("All-thread allocator and graph inventories differ")
    for owner in roots:
        owner.setdefault("death",len(roots)+1)
    physical_proof=verify_segmented_plan(
        dict(physical_segments_base_and_per_bank_bytes=[[base,capacity],[l1["base"],l1["capacity"]]],
             allocation_receipts=root_events),
        dict(offsets,segments_per_bank=[capacity,l1["capacity"]],requests=root_requests))
    if physical_proof["peak_per_bank"] != simultaneous or physical_proof["final_live_per_bank"]!=live+l1_live:
        raise ValueError("Owner proof did not reproduce the physical peak")
    return dict(contract="INTERLEAVED_RECORDING_PLACEMENT_V1",domains=domains,
                roots=roots,receipts=receipts,workspace=offsets,segments=segments,commands=commands,
                l1_floor=l1_floor,peak_per_bank=[peak,l1_peak],private_l1=private,cb_count=cb_count,empty_core_cbs=empty_cb_count,
                recording_retirements=retire_count,peak_bank_padding_bytes=peak_padding,
                workspace_proof=workspace_proof,root_proof=physical_proof,
                recorded_blocks=recorded,metadata=phases,physical_admission=False)


def _encoded_regions(observation):
    return [(item["block"], item["command_bytes"]) for item in observation["actual_region_command_bytes"]]


def recording_demand(observation, policy, domains, metadata, events, *, place=True):
    """Price both phases before proposing addresses. Only bound replay can approve."""
    from .segmented_workspace import complete_workspace_placement

    if (observation["contract"] != "SDK_MOCK_SYMBOLIC_DEMAND_ONLY"
            or observation["status"] != "MOCK_RECORDING_ONLY" or not observation["device_closed"]
            or observation["device_close_failure_owners_quarantined"] or observation["physical_devices_opened"]
            or observation["completed_updates"] or observation["admission"]
            or not observation["physical_transfer_proof_pending"]
            or not observation["symbolic_addresses_are_not_storage"]
            or policy["training_steps"] != observation["observed_planned_steps"]):
        raise ValueError("Only clean, unexecuted demand collections can be planned")
    banks = domains["dram"]["banks"]
    phases = []
    last_segments = None
    for snapshot in metadata:
        last_segments = snapshot["physical_segments_base_and_per_bank_bytes"]
        phase = complete_workspace_placement(snapshot, place=place)
        if phase["final_live_per_bank"] or phase["requests"] != phase["retirements"]:
            raise ValueError("Metadata scope did not drain")
        phases.append(phase)
    recording = complete_workspace_placement(observation["physical_workspace"], place=place)
    private = _private_l1_scope(observation, domains["l1"])
    views = sum(x["requests"] for x in [*phases, recording]) + (private["proof"]["requests"] if private else 0)
    raw = observation["passive_allocator_observation"]
    tables = _encoded_regions(observation)
    if (not raw["enabled"] or raw["original_failed_allocations"] or
            raw["routed_arena_view_allocations_NOT_new_physical_owners"] != views):
        raise ValueError("Incomplete SDK owner envelope")
    count = cb = 0
    floor = domains["l1"]["base"]
    blocks, seals = [], []
    closed = False
    unsupported = set()
    last_metadata_end = None
    shared_final_arena = False
    for seq, row in enumerate(events):
        if row["seq"] != seq:
            raise ValueError("SDK sequence gap")
        kind = row["op"]
        if closed and kind not in ("retire", "end_cb"):
            raise ValueError("New resources after terminal boundary")
        if kind == "allocate":
            count += 1
            if row["pool"] not in (0, 1) or row["layout"] != 0:
                unsupported.add("non-interleaved or unsupported SDK roots")
        elif kind == "stage":
            name = row["name"]
            if name == f"metadata_end/{len(phases)}":
                last_metadata_end = seq
            elif name == "recording_workspace_begin":
                # Automatic final-L1 preparation drains routed allocations
                # inside the already reserved recording roots. No alloc/free
                # (including a same-address reallocation) may intervene.
                shared_final_arena = (last_metadata_end == seq - 1 and bool(last_segments)
                                      and last_segments == observation["physical_workspace"][
                                          "physical_segments_base_and_per_bank_bytes"])
            if name.startswith("record/"):
                blocks.append(name[7:])
            elif name.startswith("trace_sealed/"):
                seals.append(name[13:])
            elif name == "before_first_replay":
                closed = True
        elif kind == "cb":
            cb += 1
            if row["global"]:
                unsupported.add("global circular buffer")
            floor = max(floor, row["address"] + row["bytes"])
        elif kind not in ("retire", "end_cb"):
            raise ValueError("Unknown SDK event")
    if (not closed or not blocks or not cb or count != raw["original_allocation_samples"] + views
            or len(blocks) != observation["recorded_bodies"] or seals != [b for b, _ in tables]
            or any(n <= 0 for _, n in tables)
            or sum(n for _, n in tables) != observation["command_buffer_bytes"]):
        raise ValueError("Truncated command sequence or resource envelope")
    if private and any(a < floor for a, _ in private["journal"]["physical_segments_base_and_per_core_bytes"]):
        unsupported.add("private L1 overlaps circular buffers")
    if floor > domains["l1"]["base"] + domains["l1"]["capacity"]:
        unsupported.add("CB range exceeds L1")
    total = pending = 0
    for row in observation["actual_region_command_bytes"]:
        n = row["command_bytes"]
        storage = row.get("unbound_storage")
        if storage:
            page = storage["page_bytes"]
            raw_size = storage["unpadded_bytes"]
            if (not storage["deferred_storage"] or storage["pool"] != "DRAM" or storage["banks"] != banks
                    or storage["alignment_bytes"] != domains["dram"]["alignment"]
                    or page <= 0 or raw_size <= 0 or n != storage["padded_bytes"]
                    or (raw_size + page - 1) // page * page != n
                    or (n // page + banks - 1) // banks * page != storage["required_per_bank"]):
                raise ValueError("Invalid SDK descriptor extent")
            pending += n
            total += banks * storage["required_per_bank"]
        else:
            total += n
    if pending != observation.get("command_storage_pending_bytes", 0):
        raise ValueError("Command owners differ from encoded storage")
    unit = banks * 4096
    reserved = (policy["command_storage_bound_bytes"] + unit - 1) // unit * unit
    necessary = (total + unit - 1) // unit * unit
    # A smaller placeholder alone need not create a usable segment. This
    # optimistic ceiling is only a lower bound on the extra live demand.
    remaining = (reserved - necessary) // banks + recording["capacity_per_bank"]
    shortfall = max(0, recording["peak_per_bank"] - remaining)
    # Early metadata uses independent roots. Only the last drained walk
    # can instead be a second use of the recording arena.
    metadata_shortfall = max([0, *(m["peak_per_bank"] - m["capacity_per_bank"] for m in phases)])
    over_counter = observation["command_buffer_bytes"] >= 2**32
    decision = "BOUND_RECORDING_REQUIRED"
    if over_counter:
        decision = "SDK_COUNTER_CONTRACT_EXCEEDED"
    elif shortfall:
        decision = "CHANGE_LIFETIMES_OR_DOMAIN_REQUIRED"
    elif necessary > reserved or recording["peak_per_bank"] > recording["capacity_per_bank"]:
        decision = "COMMAND_AND_ARENA_REBIND_REQUIRED"
    elif unsupported:
        decision = "UNSUPPORTED_PHYSICAL_CONTRACT"
    elif metadata_shortfall:
        if (shared_final_arena and all(m["peak_per_bank"] <= m["capacity_per_bank"] for m in phases[:-1])
                and phases[-1]["peak_per_bank"] <= remaining):
            phases[-1]["shares_recording_arena"] = True
            decision = "COMMAND_AND_ARENA_REBIND_REQUIRED"
        else:
            decision = "CHANGE_METADATA_LIFETIMES_REQUIRED"
    elif any(phase["status"] != "INTERVALS_VERIFIED_PENDING_BOUND_RECORDING"
             for phase in [*phases, recording]):
        decision = "WORKSPACE_PROOF_REQUIRED"
    return dict(contract="UNBOUND_RECORDED_DEMAND_V1", decision=decision, physical_admission=False,
                recording=recording, metadata=phases, domains=domains, private_l1=private, cb_count=cb, l1_floor=floor,
                sdk_allocations=count-views, views=views, recorded_blocks=blocks, unsupported=sorted(unsupported),
                commands=[dict(block=b, command_bytes=n) for b, n in tables],
                command_bytes=observation["command_buffer_bytes"], pending_bytes=pending,
                command_reserved_bytes=reserved, command_required_bytes=necessary, counter_exceeded=over_counter,
                metadata_shortfall_per_bank=metadata_shortfall,
                min_extra_per_bank_with_same_other_owners=shortfall)


def compare_bound_demand(proposal, bound, metadata):
    """Require the same owners, aliases and retirements, permitting relocation."""
    from .segmented_workspace import complete_workspace_placement
    if proposal["contract"] != "UNBOUND_RECORDED_DEMAND_V1" or proposal["physical_admission"]:
        raise ValueError("Invalid recording proposal")
    phases = [*metadata, bound["physical_workspace"]]
    expected = [*proposal["metadata"], proposal["recording"]]
    if (proposal.get("private_l1") != _private_l1_scope(bound, proposal["domains"]["l1"])
            or proposal["commands"] != [dict(block=b, command_bytes=n) for b, n in _encoded_regions(bound)]
            or proposal["command_bytes"] != bound["command_buffer_bytes"]
            or len(expected) != len(phases)):
        raise ValueError("Command scope or metadata phase count changed")
    for forecast, actual in zip(expected, phases, strict=True):
        measured = complete_workspace_placement(actual, place=False)
        for field in ("requests", "retirements", "demand_sha256", "peak_per_bank", "final_live_per_bank"):
            if forecast[field] != measured[field]:
                raise ValueError("Bound workspace changed " + field)
    return dict(matched_events=sum(len(phase["allocation_receipts"]) for phase in phases),
                matched_commands=len(proposal["commands"]), matched_phases=len(expected))
