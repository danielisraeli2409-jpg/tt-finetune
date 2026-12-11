"""Bind direct compiler ports to the original shared BF16 loss layout."""

from bisect import bisect_left
from collections import defaultdict
from copy import deepcopy
from inspect import getfile
from pathlib import Path

from .bf16_shared_slice_layout import _protected_cells, _slice_port, link, report_dependencies
from .liveness import compile_liveness, simulate
from .optimization import PACKED_WINDOW_CONTRACT, pin, read, save
from .original_optimizer_loader import original_module
from .planning import _ordered_blocks_identity, verify_direct_placement


PASS = "original_direct_bf16_shared_slice_layout"
SHARED_BACKWARD_LAYOUT = "ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1"


def standalone_window_transport(program):
    return ("direct_phased_input_completion" not in program
            and program.get("layout_transport_contract") == PACKED_WINDOW_CONTRACT
            and program.get("original_packed_window_transport", {}).get("contract")
                == "SOURCE_VERIFIED_ALIGNED_PACKED_WINDOW_TRANSPORT_V1")


def _candidates(program, documents):
    ports = {binary: match[0]["port"] for binary, document in documents.items()
             if (match := _slice_port(document["programs"][0])) is not None}
    if not ports:
        return []
    layouts = {row["label"]: row for row in program["layouts"]}
    protected = _protected_cells(program)
    bodies = program["direct_physical_boundaries"]["phase_partitions"]
    pairs = []
    for block, phases in bodies.items():
        loss, = (part for part in phases if part["phase"] == "head_loss_and_top_gradient")
        ops = program["blocks"][block]
        writers, uses = defaultdict(list), defaultdict(list)
        for index, event in enumerate(ops):
            for cell in event["outputs"]:
                writers[cell].append(index)
            for cell in event["inputs"]:
                uses[cell].append(index)
        groups = defaultdict(list)
        for index in range(loss["start_event"], loss["end_event_exclusive"]):
            event = ops[index]
            binary = event.get("binary_id")
            if event["kind"] != "submit" or event["program"] != 0 or binary not in ports:
                continue
            port = ports[binary]
            output = event["inputs"][port]
            if (output in protected or len(writers[output]) != 1 or uses[output] != [index]):
                continue
            conversion, = writers[output]
            convert = ops[conversion]
            if (not loss["start_event"] <= conversion < index or convert["kind"] != "toLayout"
                    or convert["retain_option"] != 1 or len(convert["inputs"]) != 1
                    or convert["outputs"] != [output]):
                continue
            if ({key: value for key, value in layouts[convert["layout"]].items() if key != "label"}
                    != dict(binary_id=binary, program=0, port=port)):
                continue
            groups[convert["inputs"][0]].append((conversion, output))
        for incoming, sites in groups.items():
            (first, keeper), *duplicates = sorted(sites)
            pairs.extend(dict(block=block, producer_event=first, producer_cell=keeper,
                consumer_event=index, consumer_input=incoming, consumer_output=cell,
                retain_option=1) for index, cell in duplicates)
    return pairs


def _rebind_program(program, pairs, *, directory):
    result = deepcopy(program)
    owner = result["experimental_owned_forward"]
    phase = owner["phase_plan"]
    if pin(phase["path"]) != phase:
        raise ValueError("Direct shared slice lost its sealed phase plan")
    phase_plan = read(phase["path"])
    partitions = result["direct_physical_boundaries"]["phase_partitions"]
    if phase_plan["phase_partitions"] != partitions:
        raise ValueError("Direct shared slice does not match its numerical phase boundaries")
    by_block = defaultdict(dict)
    for pair in pairs:
        by_block[pair["block"]][pair["consumer_event"]] = pair
    cycle, = result["variant_schedule"]["cycle"]
    for block, duplicates in by_block.items():
        removed = sorted(duplicates)
        remap = lambda index: index - bisect_left(removed, index)
        substitutions = {row["consumer_output"]: row["producer_cell"] for row in duplicates.values()}
        if len(removed) != len(substitutions) or substitutions.keys() & substitutions.values():
            raise ValueError("Direct shared slice requires distinct, non-recursive view substitutions")
        result["blocks"][block] = [
            dict(event, inputs=[substitutions.get(cell, cell) for cell in event["inputs"]])
            for index, event in enumerate(result["blocks"][block]) if index not in duplicates
        ]
        for part in partitions[block]:
            for key in ("start_event", "end_event_exclusive"):
                part[key] = remap(part[key])
            if part["start_event"] >= part["end_event_exclusive"]:
                raise ValueError("Direct shared slice removed a complete numerical phase")
        if block == "first":
            result["completion_indices"][block] = remap(result["completion_indices"][block])
            owner["end_event_exclusive"] = remap(owner["end_event_exclusive"])
        elif cycle["block"] == block:
            cycle["completion_index"] = remap(cycle["completion_index"])
        else:
            raise ValueError("Direct shared slice can only change the bound recurring bodies")
    result = compile_liveness(result)
    if result["completion_keep_cells"] != program["completion_keep_cells"] or (
            result["variant_schedule"]["cycle"][0]["completion_keep_cells"]
            != program["variant_schedule"]["cycle"][0]["completion_keep_cells"]):
        raise ValueError("Direct shared slice changed completed-update ownership")
    phase_path = directory / "PHASE_PLAN.json"
    save(phase_path, dict(phase_plan, phase_partitions=partitions))
    result["experimental_owned_forward"]["phase_plan"] = pin(phase_path)
    result["direct_placement_scope"].update(
        variant_schedule_sha256=_ordered_blocks_identity(result["variant_schedule"]),
        phase_partitions_sha256=_ordered_blocks_identity(partitions))
    return _verify_placement(result)


def _verify_placement(program):
    phases = program["direct_physical_boundaries"]["phase_partitions"]
    blocks = {name: program["blocks"][name] for name in phases}
    scope = program["direct_placement_scope"]
    scope["ordered_blocks_sha256"] = _ordered_blocks_identity(blocks)
    verify_direct_placement(program, phases, blocks)
    for updates in (5, 24):
        simulate(program, updates)
    return program


def candidate_pairs(program):
    """Identify caller conversions for the original shared BF16 loss transport."""
    schedule = program["variant_schedule"]
    if (program.get("schema") != "experimental_compact_training_program_variants_v3"
            or program.get("trace_replay") is not False
            or program.get("no_physical_alias_or_readonly_credit") is not True
            or (program.get("layout_transport_contract") != SHARED_BACKWARD_LAYOUT
                and not standalone_window_transport(program))
            or "direct_placement_scope" not in program or schedule["startup"] or len(schedule["cycle"]) != 1
            or program["owner_completion_retirement"]["points"]
            or any(key in program for key in ("device_schedule", "input_window_variants",
                   "geometry_variants", "source_execution_variants", "pre_backward_completion_retirement",
                   "experimental_compile_load_lifetimes", "terminal_evaluation", "evaluation_schedule",
                   "checkpoint_schedule"))):
        return []
    bodies = program["direct_physical_boundaries"]["phase_partitions"]
    loss_images = {
        event["binary_id"] for block, phases in bodies.items()
        for part in phases if part["phase"] == "head_loss_and_top_gradient"
        for event in program["blocks"][block][part["start_event"]:part["end_event_exclusive"]]
        if event["kind"] == "submit" and event["program"] == 0
    }
    documents = {module["image"]["binary_id"]: read(module["metadata"]["path"])
                 for module in program["modules"] if module["image"]["binary_id"] in loss_images}
    return _candidates(program, documents)


def independent_outer_layout_pairs(program, pairs):
    """Leave shared loss conversions to their original complete-group linker."""
    protected = {(row["block"], row[event]) for row in candidate_pairs(program)
                 for event in ("producer_event", "consumer_event")}
    return [row for row in pairs if all((row["block"], row[event]) not in protected
                                      for event in ("producer_event", "consumer_event"))]


def prepare(program, *, source_root, directory, metadata_helper):
    """Reuse the original no-write proof, then call the original binary linker."""
    pairs = candidate_pairs(program)
    if not pairs:
        return None

    original = original_module('prepare_outer_layout_generation_reuse10914')
    exact_docs, guard = original.exact_docs, original.guard
    from .cached_destination_census import immutable_caller_metadata, opaque_cached_destinations
    from .outer_layout_proof import indexed_guard

    exact = exact_docs(program)
    check = indexed_guard(guard)
    with immutable_caller_metadata(), opaque_cached_destinations():
        positive = check(program, exact, pairs)
        if positive["rejected_producer_keys"]:
            return None
        negative = check(program, exact, pairs, negative=True)
    if (not negative["injected"] or not negative["rejected_producer_keys"]
            or not positive["checks"] or not all(row["same_original_value"] for row in positive["checks"])):
        raise ValueError("Direct shared slice lost the original signed generation proof")

    directory = Path(directory)
    directory.mkdir()
    normalized = _rebind_program(program, pairs, directory=directory)
    result, report = link(normalized, directory / "link", source_root=source_root,
                          metadata_helper=metadata_helper, logical_direct=True)
    if report is None:
        return None
    selection = read(report)["decision"]
    retained = {(group["block"], group["row_owner"]) for group in selection["groups"]}
    if not {(row["block"], row["producer_cell"]) for row in pairs} <= retained:
        raise ValueError("Direct shared slice must bind every coalesced row generation")
    # The original compact runtime also checks this layout flag separately
    # from the direct compiler receipt before it loads any executable.
    result = _verify_placement(dict(result, experimental_layout_transport=True))
    report = pin(report)
    dependencies = [report, pin(getfile(guard)), pin(getfile(exact_docs)),
                    result["experimental_owned_forward"]["phase_plan"]]
    dependencies.extend(dict(path=path, sha256=digest)
                        for path, digest in report_dependencies(report).items())
    receipt = directory / "DIRECT_SHARED_SLICE.json"
    save(receipt, dict(contract=PASS, pairs=pairs, positive=positive, negative=negative,
        original_link=report, implementation_dependencies=dependencies))
    return result, receipt


def verify(receipt):
    """Check the signed original splice and its exact caller write proof."""
    value = read(receipt["path"])
    if (pin(receipt["path"]) != receipt or value["contract"] != PASS
            or not value["pairs"] or value["positive"]["rejected_producer_keys"]
            or not value["negative"]["injected"] or not value["negative"]["rejected_producer_keys"]
            or not all(pin(item["path"]) == item for item in value["implementation_dependencies"])):
        raise ValueError("Direct shared BF16 layout proof changed")
    report_dependencies(value["original_link"])
    return True
