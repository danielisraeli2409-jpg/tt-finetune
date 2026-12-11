"""Reconnect verified original layout generations to the paged Direct schedule."""

from .original_optimizer_loader import original_module

from collections import Counter
from pathlib import Path

from .structural import module_documents, pin, read

PROOF = "original_direct_paged_layout_reuse"
CONTRACT = "ORIGINAL_PAGED_DIRECT_CALLER_LAYOUT_REUSE_V2"


def _drams(ports, tile):
    layout = dict(storage_type="Device", data_type="Float32", tile_shape={"x": tile, "y": tile},
                  memory_config=dict(buffer_type="DRAM", tensor_memory_layout="Interleaved"))
    return all(port["layout"]["memory_desc"] == layout and port["mesh_shape"] == [1, 1]
               and port["shard_status"] == "Unsharded" for port in ports)


def _nll_shared_ports(root):
    """Identify the three invariant public inputs of the original tiled NLL VJP."""
    inputs, outputs = root["inputs"], root["outputs"]
    if root["private"] or len(inputs) != 4 or len(outputs) != 2 or outputs[1] != inputs[1]:
        return ()
    count, seed, metadata, probability = inputs
    if outputs[0]["global_id"] in {port["global_id"] for port in inputs}:
        return ()
    shapes = [port["desc"]["shape"] for port in inputs]
    if shapes[0] or any(len(shape) != 2 for shape in shapes[1:]):
        return ()
    rows, width = shapes[1]
    if not 0 < rows <= shapes[2][0] or not 0 < rows <= shapes[3][0] or shapes[3][1] != width:
        return ()
    for port, dtype, tile in zip(inputs, ("BFloat16", "BFloat16", "Int32", "BFloat16"),
                                 (1, 32, 1, 1), strict=True):
        desc = port["desc"]
        expected = dict(storage_type="Device", data_type=dtype, tile_shape=dict(x=tile, y=tile),
                        memory_config=dict(buffer_type="DRAM", tensor_memory_layout="Interleaved"))
        if (desc["layout"]["memory_desc"] != expected or desc["mesh_shape"] != [1, 1]
                or desc["shard_status"] != "Unsharded"):
            return ()
    operations = root["operations"]
    if any(op["type_type"] == "DeallocateOp" and op["type"]["force"] for op in operations):
        return ()
    active = [op for op in operations if op["type_type"] != "DeallocateOp"]
    if tuple(op["type_type"] for op in active) != (
            "GetDeviceOp", "FullOp", "FullOp", "SliceOp", "ToLayoutOp", "GenericOp",
            "ToLayoutOp", "EltwiseBinaryOp", "EltwiseTernaryWhereOp", "ReshapeOp",
            "EltwiseBinaryOp", "ToLayoutOp", "SliceOp", "ReductionOp", "EltwiseBinaryOp",
            "EltwiseBinaryOp"):
        return ()
    (_, zero, one, label_rows, label_layout, make_seed, count_layout, nonzero, safe_count,
     scalar_matrix, divide, probability_layout, probability_rows, row_sum, multiply, gradient) = (
        op["type"] for op in active)
    if not (label_rows["in"] == metadata and label_layout["in"] == label_rows["out"]
            and make_seed["program_type"] == "ProgramDescriptor" and not make_seed["additional_args"]
            and not make_seed["additional_args_type"] and make_seed["io_tensors"] == [label_layout["out"], seed]
            and count_layout["in"] == count and nonzero["type"] == "NotEqual"
            and nonzero["lhs"] == count_layout["out"] and nonzero["rhs"] == zero["out"]
            and safe_count["first"] == nonzero["out"] and safe_count["second"] == count_layout["out"]
            and safe_count["third"] == one["out"] and scalar_matrix["in"] == safe_count["out"]
            and divide["type"] == "Divide" and divide["lhs"] == seed and divide["rhs"] == scalar_matrix["out"]
            and probability_layout["in"] == probability and probability_rows["in"] == probability_layout["out"]
            and probability_rows["params"]["begins"][0] == label_rows["params"]["begins"][0]
            and row_sum["type"] == "Sum" and row_sum["dim_arg"] == [1] and row_sum["keep_dim"]
            and row_sum["in"] == divide["out"] and multiply["type"] == "Multiply"
            and multiply["lhs"] == probability_rows["out"] and multiply["rhs"] == row_sum["out"]
            and gradient["type"] == "Subtract" and gradient["lhs"] == divide["out"]
            and gradient["rhs"] == multiply["out"] and gradient["out"] == outputs[0]):
        return ()
    return (0, 2, 3)


def _head_pairs(name, instructions, part, docs, target):
    """Reconnect identical NLL caller transports while retaining distinct DPS seeds."""
    pairs = []
    written = {}
    converted = {}
    start, end = part["start_event"], part["end_event_exclusive"]
    for index, event in enumerate(instructions[:end]):
        if (index >= start and event["kind"] == "submit"
                and len(event["inputs"]) == 4 and len(set(event["inputs"])) == 4
                and len(event["outputs"]) == len(set(event["outputs"])) == 2
                and not set(event["inputs"]).intersection(event["outputs"])):
            root = docs[event["binary_id"]]["programs"][event["program"]]
            for port in _nll_shared_ports(root):
                site = written.get(event["inputs"][port])
                if site is None:
                    continue
                at, edge = site
                if (at < start or edge["kind"] != "toLayout" or edge["retain_option"] != 1
                        or target(edge) != root["inputs"][port]["desc"]):
                    continue
                source, = edge["inputs"]
                source_site = written.get(source)
                if source_site is None or source_site[0] >= at or source_site[1]["kind"] != "submit":
                    continue
                producer = source_site[1]
                source_desc = docs[producer["binary_id"]]["programs"][producer["program"]]["outputs"][
                    producer["outputs"].index(source)]["desc"]
                desc = target(edge)
                if (any(source_desc.get(key) != desc.get(key) for key in
                        ("shape", "local_shape", "mesh_shape", "shard_status"))
                        or source_desc["layout"]["memory_desc"]["data_type"] !=
                            desc["layout"]["memory_desc"]["data_type"]):
                    continue
                earlier, prior = converted.setdefault((port, source, source_site[0]), site)
                if earlier < at and target(prior) == desc:
                    pairs.append(dict(block=name, producer_event=earlier, consumer_event=at,
                                      producer_cell=prior["outputs"][0], consumer_input=source,
                                      consumer_output=edge["outputs"][0], retain_option=1))
        written.update((cell, (index, event)) for cell in event["outputs"])
    return sorted(pairs, key=lambda row: row["consumer_event"])


def typed_candidates(program, docs):
    """Select repeated original head or backward caller layout generations."""
    PURE_TRANSPORT = original_module('caller_value_generations_5927').PURE_TRANSPORT

    layouts = {row["label"]: row for row in program["layouts"]}

    def target(event):
        row = layouts[event["layout"]]
        return docs[row["binary_id"]]["programs"][row["program"]]["inputs"][row["port"]]["desc"]

    pairs = []
    for name, parts in program["direct_physical_boundaries"]["phase_partitions"].items():
        head, = [row for row in parts if row["phase"] == "head_loss_and_top_gradient"]
        pairs.extend(_head_pairs(name, program["blocks"][name], head, docs, target))
        backward, = [row for row in parts if row["phase"] == "backward_with_rematerialization"]
        start, end = backward["start_event"], backward["end_event_exclusive"]
        written = {}
        converted = {}
        for index, event in enumerate(program["blocks"][name][:end]):
            if index >= start and event["kind"] == "submit" and event["inputs"]:
                root = docs[event["binary_id"]]["programs"][event["program"]]
                ports = [port["desc"] for port in root["inputs"]]
                operations = tuple(row["type_type"] for row in root["operations"])
                if (len(ports) > 1 and operations[:3] == ("ToLayoutOp", "DeallocateOp", "SliceOp")
                        and all(kind in PURE_TRANSPORT for kind in operations)
                        and all(port == ports[0] for port in ports)
                        and _drams(ports, 1)):
                    sites = [written.get(cell) for cell in event["inputs"]]
                    if all(site is not None and site[0] >= start and site[1]["kind"] == "toLayout"
                           and site[1]["retain_option"] == 1 for site in sites):
                        source_cells = tuple(edge["inputs"][0] for _, edge in sites)
                        source_sites = [written.get(cell) for cell in source_cells]
                        if (len(set(source_cells)) == len(sites)
                                and all(site is not None and site[1]["kind"] == "submit" for site in source_sites)
                                and len({site[0] for site in source_sites}) == 1):
                            source_index, producer = source_sites[0]
                            result = docs[producer["binary_id"]]["programs"][producer["program"]]["outputs"]
                            origins = [result[producer["outputs"].index(cell)]["desc"] for cell in source_cells]
                            if (_drams(origins, 32)
                                    and all(source["shape"] == destination["shape"]
                                            and source["local_shape"] == destination["local_shape"]
                                            for source, destination in zip(origins, ports, strict=True))
                                    and all(target(edge) == port for (_, edge), port in zip(sites, ports, strict=True))):
                                key = source_index, source_cells
                                first = converted.setdefault(key, sites)
                                if first != sites and all(a < b and target(x) == target(y)
                                                         for (a, x), (b, y) in zip(first, sites, strict=True)):
                                    for (a, x), (b, y) in zip(first, sites, strict=True):
                                        pairs.append(dict(block=name, producer_event=a, consumer_event=b,
                                            producer_cell=x["outputs"][0], consumer_input=y["inputs"][0],
                                            consumer_output=y["outputs"][0], retain_option=1))
            written.update((cell, (index, event)) for cell in event["outputs"])
    return pairs


def _safe(selection, result):
    rejected = {tuple(key) for key in result["rejected_producer_keys"]}
    return [pair for pair in selection if (pair["block"], pair["producer_event"]) not in rejected]


def _checks(program, pairs, positive):
    """Confirm each selected original check exists in every original recurrence scope."""
    schedule = original_module('source_variant_schedule10911').schedule

    expected = Counter((epoch, block, row["consumer_event"])
                       for epoch, (block, _) in enumerate(schedule(program, 3))
                       for row in pairs if row["block"] == block)
    actual = Counter((row["epoch"], row["block"], row["event"]) for row in positive["checks"])
    if (actual != expected or positive["rejected_producer_keys"] or positive["injected"]
            or not positive["protected_through_entire_block"]
            or not positive["three_evolving_cycles_checked"]
            or not all(row["same_original_value"] for row in positive["checks"])):
        raise ValueError("Original paged layouts lack their complete caller generation proof")


def _negative(pairs, negative):
    owners = {(row["block"], row["producer_event"]) for row in pairs}
    rejected = {tuple(key) for key in negative["rejected_producer_keys"]}
    if negative["injected"] is not True or not rejected or not rejected <= owners:
        raise ValueError("Original paged layout reuse accepted its injected writer")


def _plan(program, pairs):
    transform = original_module('prepare_outer_layout_generation_reuse10914').transform
    from .direct_placement import bind_optimized_phases

    return bind_optimized_phases(program, transform(program, pairs), rederive_completion=True)


def prepare(program, *, directory):
    """Run the original full writer guard for every eligible repeated caller layout."""
    from .cached_destination_census import immutable_caller_metadata, opaque_cached_destinations
    from .optimization import checked_reference, save
    from .original_direct_paged import BINDING
    from .outer_layout_proof import indexed_guard
    activate = original_module('pure_tiled_writer_contract10630').activate

    if (BINDING not in program or "device_schedule" in program or PROOF in program
            or program.get("trace_replay") is not False):
        return program
    pairs = typed_candidates(program, module_documents(program))
    if not pairs:
        return program
    activate()
    original = original_module('prepare_outer_layout_generation_reuse10914')
    exact_docs, guard, transform = original.exact_docs, original.guard, original.transform

    docs = exact_docs(program)
    validate = indexed_guard(guard)
    with immutable_caller_metadata(), opaque_cached_destinations():
        census = validate(program, docs, pairs)
        selected = _safe(pairs, census)
        if not selected:
            return program
        positive = census if selected == pairs else validate(program, docs, selected)
        _checks(program, selected, positive)
        negative = validate(program, docs, selected, negative=True)
    _negative(selected, negative)
    result = _plan(program, selected)
    composition = checked_reference(program["original_optimization_composition"])
    logical = read(checked_reference(read(composition["path"])["output"])["path"])["program"]
    checked_reference(logical)
    directory.mkdir()
    receipt = directory / "ORIGINAL_PAGED_LAYOUT_REUSE.json"
    save(receipt, dict(contract=CONTRACT, logical_parent=logical, original_composition=composition,
        candidates=len(pairs), pairs=selected, positive=positive, negative=negative,
        original_writer=pin(Path(guard.__code__.co_filename)),
        original_transform=pin(Path(transform.__code__.co_filename)),
        phase_plan=program["experimental_owned_forward"]["phase_plan"],
        post_reuse_scope=result["direct_placement_scope"]))
    return dict(result, **{PROOF: pin(receipt)})


def verify(program):
    """Replay the unchanged original transform against the sealed logical plan."""
    from .optimization import checked_reference
    original = original_module('prepare_outer_layout_generation_reuse10914')
    guard, transform = original.guard, original.transform

    item = checked_reference(program[PROOF])
    receipt = read(item["path"])
    if (receipt["contract"] != CONTRACT
            or receipt["original_composition"] != program["original_optimization_composition"]
            or receipt["original_writer"] != pin(Path(guard.__code__.co_filename))
            or receipt["original_transform"] != pin(Path(transform.__code__.co_filename))
            or receipt["phase_plan"] != program["experimental_owned_forward"]["phase_plan"]
            or receipt["post_reuse_scope"] != program["direct_placement_scope"]):
        raise ValueError("Original paged layout rebind changed its compiler proof")
    composition = checked_reference(receipt["original_composition"])
    logical = read(checked_reference(read(composition["path"])["output"])["path"])["program"]
    if logical != receipt["logical_parent"]:
        raise ValueError("Original paged layout rebind changed its exact input")
    source = read(checked_reference(logical)["path"])
    source["original_optimization_composition"] = composition
    candidates = typed_candidates(source, module_documents(source))
    pairs = receipt["pairs"]
    fields = ("block", "producer_event", "consumer_event", "producer_cell",
              "consumer_input", "consumer_output", "retain_option")
    supported = {tuple(row[field] for field in fields) for row in candidates}
    actual = {tuple(row[field] for field in fields) for row in pairs}
    if not pairs or len(actual) != len(pairs) or not actual <= supported or len(candidates) != receipt["candidates"]:
        raise ValueError("Original paged layout rebind changed its structural eligibility")
    _checks(source, pairs, receipt["positive"])
    _negative(pairs, receipt["negative"])
    result = _plan(source, pairs)
    fields = ("blocks", "layouts", "modules", "initializers", "ports", "variant_schedule",
              "completion_keep_cells", "direct_physical_boundaries", "direct_placement_scope",
              "experimental_device_prefix_initializers")
    if any(result.get(name) != program.get(name) for name in fields):
        raise ValueError("Original paged layout rebind differs from its verified output")
    return source, (item, logical, composition, receipt["phase_plan"],
                    receipt["original_writer"], receipt["original_transform"])


def proof_dependencies(program):
    """Pin the immutable reuse proof and the existing original compiler parents."""
    from .optimization import checked_reference
    from .original_direct_paged import BINDING

    if BINDING not in program:
        raise ValueError("Original paged layout reuse requires the verified paged scope")
    identity = checked_reference(program[PROOF])
    proof = read(identity["path"])
    if proof["contract"] != CONTRACT or proof["original_composition"] != program["original_optimization_composition"]:
        raise ValueError("Original paged layout receipt lost its original compiler composition")
    pins = (proof["logical_parent"], proof["original_composition"], proof["phase_plan"],
            proof["original_writer"], proof["original_transform"])
    return identity, *(checked_reference(item) for item in pins)
