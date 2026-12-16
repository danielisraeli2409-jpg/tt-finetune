"""Expose the original lifetime placement replay through the fixed-offset ABI."""

from bisect import bisect_left
from inspect import getfile
from math import lcm
from pathlib import Path
import subprocess
import tempfile

from .structural import pin
from .workspace_placement_replay import replay


# The second tool uses the same authenticated source, sorting and gap
# policy. Only lookup of occupied ranges changes. Keep the original valid.
INTERVAL_PACKERS = frozenset({
    "34671c28f4dbc4db3549ed63ddb6df5a3d1c49228f757893dd665cbd9fb88e7d",
    "5445e38992f9ca5ce1234c2a0d61ab58df03e7a02fbc4726b66ff0419a27cc8e",
})


def verify_segmented_plan(snapshot, placement, failed=None):
    """Independently check placements against the observed allocation/free order."""
    capacities = [size for _, size in snapshot["physical_segments_base_and_per_bank_bytes"]]
    if (placement["contract"] != "SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1"
            or placement["exact_SDK_free_sequence_retained"] is not True
            or placement["segments_per_bank"] != capacities):
        raise ValueError("Workspace placement differs from the recorded roots")
    ordered = [[] for _ in capacities]
    requests = iter(placement["requests"])
    live = {}
    count = used = peak = 0

    def place(generation, size, alignment):
        nonlocal count, used, peak
        request = next(requests)
        count += 1
        segment, offset = request["segment"], request["offset_per_bank"]
        if ((request["generation"], request["bytes_per_bank"], request["alignment"])
                != (generation, size, alignment) or generation != count
                or not 0 <= segment < len(capacities) or size <= 0 or alignment <= 0
                or offset < 0 or offset % alignment or offset + size > capacities[segment]):
            raise ValueError("Workspace request differs from its observed generation or root")
        spans = ordered[segment]
        entry = (offset, size, generation)
        index = bisect_left(spans, entry)
        if ((index and spans[index - 1][0] + spans[index - 1][1] > offset)
                or (index < len(spans) and offset + size > spans[index][0])):
            raise ValueError("Workspace placement overlaps a live allocation")
        spans.insert(index, entry)
        live[generation] = segment, entry
        used += size
        peak = max(peak, used)

    for row in snapshot["allocation_receipts"]:
        kind, generation = row[0], row[6]
        if kind == 0:
            place(generation, row[8], row[10])
        elif kind == 1:
            segment, entry = live.pop(generation)
            spans = ordered[segment]
            index = bisect_left(spans, entry)
            if index == len(spans) or spans[index] != entry:
                raise ValueError("Lost live generation at retirement")
            spans.pop(index)
            used -= entry[1]
    # Complete deferred-resource traces have no failed terminal allocation.
    # Keep the original prefix-check behavior when a failed request is supplied.
    if failed is not None:
        place(count + 1, failed["bytes_per_bank"], failed["alignment"])
    if next(requests, None) is not None:
        raise ValueError("Workspace placement includes unobserved requests")
    return dict(requests=count, peak_per_bank=peak, final_live_per_bank=used,
                actual_retire_event_order_preserved=True, no_overlapping_live_intervals=True)


def _original_interval_packer():
    from .original_optimizer_loader import original_module

    main = original_module("compile_offline_intervals10065").main
    packer = Path(getfile(main)).with_name("pack_interval_offsets10064")
    identity = pin(packer)
    if identity["sha256"] != "34671c28f4dbc4db3549ed63ddb6df5a3d1c49228f757893dd665cbd9fb88e7d":
        raise ValueError("Original offline workspace packer changed")
    return packer, identity


def _recorded_allocation_intervals(events, final_generation, final_request):
    end = len(events) + 2
    intervals = {}
    for index, row in enumerate(events):
        if row[0] == 0:
            intervals[row[6]] = [index, end, row[8], row[10]]
        elif row[0] == 1:
            intervals[row[6]][1] = index
    intervals[final_generation] = [end - 1, end, final_request["bytes_per_bank"],
                                   final_request["alignment"]]
    return intervals


def _run_interval_packer(packer, input_path, output_path, capacity, rows, *, duration_only=False):
    with input_path.open("w") as stream:
        stream.write(f"{capacity} {len(rows)}\n")
        for interval in rows:
            stream.write(" ".join(map(str, interval)) + "\n")
    orders = (("size", "low"), ("size", "high"), ("area", "low"), ("duration", "low"))
    for order, direction in ((("duration", "low"),) if duration_only else orders):
        result = subprocess.run(
            [str(packer), str(input_path), str(output_path), order, direction],
            capture_output=True, text=True, timeout=180,
        )
        if result.returncode == 1:
            continue
        result.check_returncode()
        positions = [int(word) for word in output_path.read_text().splitlines()]
        return positions, order, direction
    return None


def _pack_observed_segment(snapshot, failed, *, projected_offsets=None):
    """Repack one observed root using the original allocator or replayed assignment."""
    packer, identity = _original_interval_packer()
    spans = snapshot["physical_segments_base_and_per_bank_bytes"]
    events = snapshot["allocation_receipts"]
    end = len(events) + 2
    offsets = {}
    for row in events:
        kind, generation, address, size, alignment, segment = (
            row[0], row[6], row[7], row[8], row[10], row[11])
        if kind == 0:
            if projected_offsets is None:
                offsets[generation] = dict(generation=generation, segment=segment,
                                           offset_per_bank=address - spans[segment][0],
                                           bytes_per_bank=size, alignment=alignment)
            else:
                offsets[generation] = projected_offsets[generation - 1]
    next_generation = len(offsets) + 1
    size, alignment = failed["bytes_per_bank"], failed["alignment"]
    intervals = _recorded_allocation_intervals(events, next_generation, failed)
    with tempfile.TemporaryDirectory(prefix="native-observed-segment-") as directory:
        input_path = Path(directory) / "INTERVALS.txt"
        output_path = Path(directory) / "OFFSETS.txt"
        for segment, (_, capacity) in sorted(enumerate(spans), key=lambda row: -row[1][1]):
            if capacity < size:
                continue
            generations = [g for g, row in offsets.items() if row["segment"] == segment]
            rows = [intervals[g] for g in generations + [next_generation]]
            if sum(interval[2] for interval in rows if interval[1] == end) > capacity:
                continue
            packed = _run_interval_packer(packer, input_path, output_path, capacity, rows)
            if packed is not None:
                positions, order, direction = packed
                offsets[next_generation] = dict(generation=next_generation, segment=segment,
                                                bytes_per_bank=size, alignment=alignment)
                for generation, position in zip(generations + [next_generation], positions, strict=True):
                    offsets[generation]["offset_per_bank"] = position
                return list(offsets.values()), dict(segment=segment, order=order,
                                                     direction=direction, packer=identity)
    return None


def _rebind_overflow_to_unused_suffix(snapshot, request, original, capacities):
    """Repack out-of-bounds intervals in an unused suffix of a measured owning root."""
    if len(capacities) != len(original["segments_per_bank"]):
        return None
    rows = [dict(row) for row in original["requests"]]
    overflow = []
    occupied_end = [0] * len(capacities)
    for row in rows:
        segment = row["segment"]
        end = row["offset_per_bank"] + row["bytes_per_bank"]
        if end > capacities[segment]:
            overflow.append(row)
        else:
            occupied_end[segment] = max(occupied_end[segment], end)
    if not overflow:
        return None
    alignment = lcm(*(row["alignment"] for row in overflow))
    starts = [(end + alignment - 1) // alignment * alignment for end in occupied_end]
    destination = max(range(len(capacities)), key=lambda index: capacities[index] - starts[index])
    start = starts[destination]
    free = capacities[destination] - start
    if free < max(row["bytes_per_bank"] for row in overflow):
        return None
    intervals = _recorded_allocation_intervals(snapshot["allocation_receipts"], len(rows), request)
    packer, _ = _original_interval_packer()
    with tempfile.TemporaryDirectory(prefix="native-observed-suffix-") as directory:
        input_path, output_path = Path(directory) / "INTERVALS.txt", Path(directory) / "OFFSETS.txt"
        packed = _run_interval_packer(packer, input_path, output_path, free,
                                      [intervals[row["generation"]] for row in overflow])
        if packed is None:
            return None
        positions, _, _ = packed
    for row, offset in zip(overflow, positions, strict=True):
        row.update(segment=destination, offset_per_bank=start + offset)
    return rows


def _original_lifetime_placement(snapshot, request, *, allow_observed_repack):
    from .original_optimizer_loader import original_module

    original_lifetime_replay = original_module("replay_workspace_lifetime_placement10021").replay

    births, deaths = {}, {}
    for index, row in enumerate(snapshot["allocation_receipts"]):
        if row[0] == 0:
            births[row[6]] = index
        elif row[0] == 1:
            deaths[row[6]] = index
    lifetimes = sorted(deaths[generation] - births[generation] for generation in deaths)
    if not lifetimes:
        return None
    thresholds = sorted({0, *(lifetimes[int((len(lifetimes) - 1) * fraction)]
                              for fraction in (.5, .75, .9, .95))})
    observed_count = snapshot["SDK_allocations_routed"]
    complete_prefixes = []
    selected = None
    for threshold in thresholds:
        for long_high in (False, True):
            directions = {generation: ((generation not in deaths
                           or deaths[generation] - start > threshold) == long_high)
                          for generation, start in births.items()}
            result = original_lifetime_replay(snapshot, request, directions)
            if result["fits"]:
                if selected is None or result["largest_per_bank"] > selected[0]:
                    selected = result["largest_per_bank"], directions, threshold, long_high
            elif result["source_requests_completed"] == observed_count:
                complete_prefixes.append((threshold, long_high))
    solver = {}
    if selected is None:
        if not allow_observed_repack:
            return None
        offline = _pack_observed_segment(snapshot, request)
        # A complete replay can move live allocations between roots, leaving
        # enough volume for the existing interval packer in one physical root.
        # Use the observed events for every lifetime and for the final check.
        for threshold, long_high in complete_prefixes:
            if offline is not None:
                break
            directions = {generation: ((generation not in deaths
                           or deaths[generation] - start > threshold) == long_high)
                          for generation, start in births.items()}
            projected = []
            replay(snapshot, request, directions, offsets=projected)
            if len(projected) != observed_count:
                raise ValueError("Replayed placement differs from the original complete prefix")
            offline = _pack_observed_segment(snapshot, request, projected_offsets=projected)
            if offline is not None:
                solver.update(original_rebalanced_lifetime_threshold_receipts=threshold,
                              rebalanced_long_lived_high=long_high)
        if offline is None:
            return None
        offsets, details = offline
        solver["original_single_root_repack"] = details
    else:
        _, directions, threshold, long_high = selected
        offsets = []
        projection = replay(snapshot, request, directions, offsets=offsets)
        if not projection["fits"] or len(offsets) != observed_count + 1:
            raise ValueError("Exported offsets differ from the original successful replay")
        solver.update(original_lifetime_threshold_receipts=threshold, long_lived_high=long_high)
    return offsets, solver


def complete_workspace_placement(snapshot, *, place=True):
    """Place the complete owner stream. Symbolic keys are never physical offsets."""
    import hashlib
    import struct
    rows = snapshot["allocation_receipts"]
    capacities = [n for _, n in snapshot["physical_segments_base_and_per_bank_bytes"]]
    if not capacities or any(n <= 0 for n in capacities):
        raise ValueError("Missing workspace segment capacity")
    signed = hashlib.sha256()
    peak = used = peak_index = last_index = count = retired = 0
    live = {}
    for i, row in enumerate(rows):
        kind, block, step, event, binary, cell, owner, key, size, requested, align, segment, epoch = row
        displacement = 0
        if kind == 0:
            count += 1
            if (owner != count or not 0 < requested <= size or align <= 0
                    or size != ((requested + align - 1) // align) * align):
                raise ValueError("Invalid size, alignment or allocation generation")
            last_index = i
            live[owner] = row
            used += size
            if used > peak:
                peak, peak_index = used, i
        elif kind == 1:
            prior = live.pop(owner, None)
            if not prior or prior[7:10] != row[7:10] or prior[11] != segment or prior[12] > epoch:
                raise ValueError("Retirement changed its live physical owner")
            retired += 1
            used -= size
        elif kind == 2:
            if owner:
                prior = live.get(owner)
                if (not prior or prior[11] != segment or prior[12] > epoch or key < prior[7]
                        or key - prior[7] + size > prior[8]):
                    raise ValueError("Cell binding escapes a live owner")
                displacement = key - prior[7]
        else:
            raise ValueError("Unknown workspace operation")
        signed.update(struct.pack("<12Q", *row[:7], displacement, size, requested, align, epoch))
    if count != snapshot["SDK_allocations_routed"] or retired != snapshot["SDK_logical_retirements"]:
        raise ValueError("Truncated workspace")
    summary = dict(demand_sha256=signed.hexdigest(), requests=count, retirements=retired,
                   peak_per_bank=peak, capacity_per_bank=sum(capacities), segments=capacities,
                   final_live_per_bank=used, physical_admission=False)
    if not count:
        return dict(summary, status="EMPTY")
    active = {}
    for row in rows[:peak_index+1]:
        if row[0] == 0:
            active[row[6]] = row
        elif row[0] == 1:
            del active[row[6]]
    summary.update(peak_at=rows[peak_index][:7], peak_live_count=len(active),
                   largest_live_owners=[dict(generation=r[6], block=r[1], step=r[2], event=r[3],
                                             binary=r[4], size=r[8], epoch=r[12])
                                        for r in sorted(active.values(), key=lambda r:-r[8])[:16]])
    if peak > sum(capacities):
        return dict(summary, status="LIVE_DEMAND_EXCEEDS_CURRENT_ARENA",
                    deficit_per_bank=peak-sum(capacities))
    if not place:
        return dict(summary, status="DEMAND_ONLY")
    # The existing multi-segment replay ABI takes its last request separately.
    # Retirements after the last allocation cannot make an earlier span legal.
    # They are still verified against the full sequence below.
    last = rows[last_index]
    prefix = dict(snapshot, SDK_allocations_routed=count-1, allocation_receipts=rows[:last_index])
    request = dict(bytes_per_bank=last[8], alignment=last[10])
    result = _original_lifetime_placement(prefix, request, allow_observed_repack=False)
    if result is None and len(capacities) == 1:
        # An online direction policy can fragment a single span despite a
        # legal offline packing. Feed true births and deaths, including the
        # final allocation, to the original packer without any mock offsets.
        packer, identity = _original_interval_packer()
        intervals = {}
        for index, row in enumerate(rows):
            if row[0] == 0:
                intervals[row[6]] = [index, len(rows)+1, row[8], row[10]]
            elif row[0] == 1:
                intervals[row[6]][1] = index
        with tempfile.TemporaryDirectory(prefix="complete-intervals-") as name:
            root = Path(name)
            packed = _run_interval_packer(packer, root/"INPUT", root/"OFFSETS", capacities[0], list(intervals.values()))
        if packed is not None:
            positions, order, direction = packed
            offsets = [dict(generation=key, segment=0, bytes_per_bank=row[2], alignment=row[3],
                            offset_per_bank=offset)
                       for (key,row),offset in zip(intervals.items(),positions,strict=True)]
            result = offsets, dict(original_single_root_repack=dict(
                segment=0, order=order, direction=direction, packer=identity))
    if result is None:
        return dict(summary, status="NO_INTERVAL_PLACEMENT_FOUND")
    offsets, solver = result
    placement = dict(contract="SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1",
                     exact_SDK_free_sequence_retained=True, segments_per_bank=capacities,
                     requests=offsets)
    verified = verify_segmented_plan(snapshot, placement)
    if verified["peak_per_bank"] != peak or verified["final_live_per_bank"] != used:
        raise ValueError("Workspace interval proof changed peak or terminal ownership")
    return dict(summary, status="INTERVALS_VERIFIED_PENDING_BOUND_RECORDING",
                placement=placement, solver=solver, verification=verified)


def original_segmented_placement(snapshot, request, previous):
    """Reuse the original lifetime direction policies with actual segment extents."""
    from .check_actual_workspace_offsets10057 import check_actual
    from .original_optimizer_loader import original_module

    original_replay = original_module("replay_workspace_placement9802").replay
    original_lifetime_replay = original_module("replay_workspace_lifetime_placement10021").replay

    if previous is None:
        baseline = original_replay(snapshot, request, "high")
        if (baseline["fits"] or not baseline["all_original_saved_addresses_exact"]
                or baseline["source_requests_completed"] != snapshot["SDK_allocations_routed"]):
            return None
    else:
        baseline = check_actual(snapshot, previous)

    result = _original_lifetime_placement(snapshot, request, allow_observed_repack=True)
    if result is None:
        return None
    offsets, solver = result
    placement = dict(
        contract="SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1",
        requests=offsets,
        segments_per_bank=[size for _, size in snapshot["physical_segments_base_and_per_bank_bytes"]],
        exact_SDK_free_sequence_retained=True,
        unknown_future_requests="ORIGINAL_HIGH_BEST_FIT",
    )
    checked = verify_segmented_plan(snapshot, placement, request)
    sources = [pin(getfile(source)) for source in (
        original_replay, original_lifetime_replay, replay, check_actual)]
    if "original_single_root_repack" in solver:
        sources.append(solver["original_single_root_repack"]["packer"])
    return placement, dict(baseline=baseline, independent_segment_overlap_check=checked,
                           sources=sources, **solver)


def reproject_original_intervals(snapshot, request, original):
    """Bind recorded allocation lifetimes to the invocation's owning roots."""
    capacities = [size for _, size in snapshot["physical_segments_base_and_per_bank_bytes"]]
    rebound = dict(original, segments_per_bank=capacities)
    if all(0 <= row["segment"] < len(capacities)
           and row["offset_per_bank"] + row["bytes_per_bank"] <= capacities[row["segment"]]
           for row in original["requests"]):
        return rebound
    placement = _original_lifetime_placement(snapshot, request, allow_observed_repack=False)
    if placement is None:
        offsets = _rebind_overflow_to_unused_suffix(snapshot, request, original, capacities)
        return None if offsets is None else dict(rebound, requests=offsets)
    offsets, _ = placement
    return dict(rebound, requests=offsets)
