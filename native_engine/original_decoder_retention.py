"""Restore the original retained decoder prefix with current generation proofs."""

from .original_optimizer_loader import original_module

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from inspect import getfile
import json
from pathlib import Path
import re
import subprocess

from .optimization import checked_reference, pin, read, save


PASS_NAME = "original_memory_planned_decoder_retention"
DIRECT_PASS_NAME = "original_memory_planned_direct_decoder_retention"
AUTHORITY = Path(__file__).parent / "resources/original-decoder-retention.json"
COST_PROBLEM = AUTHORITY.with_name("original-decoder-retention-cost-problem.json")
PLACEMENT_INPUTS = AUTHORITY.with_name("original-decoder-retention-placement-inputs.json")
ABSOLUTE_INCLUDE = re.compile(r'(?m)^\s*#\s*include\s+"(/[^"\n]+)"')


def _signed_operation(operation, header_inputs):
    signed = {key: value for key, value in operation.items()
              if key not in ("debug_info", "loc_info")}
    if operation["type_type"] != "GenericOp":
        return signed

    def signed_include(match):
        path = match[1]
        if path not in header_inputs:
            header_inputs[path] = pin(path)
        return match[0].replace(path, f'__tt_signed_include_{header_inputs[path]["sha256"]}')

    payload = operation["type"]
    descriptor = payload["program"]
    kernels = [dict(kernel, source=ABSOLUTE_INCLUDE.sub(signed_include, kernel["source"]))
               if "source" in kernel else kernel for kernel in descriptor["kernels"]]
    return dict(signed, type=dict(payload, program=dict(descriptor, kernels=kernels)))


def _signed_program(document, header_inputs):
    programs = [dict(root, operations=[_signed_operation(operation, header_inputs)
                     for operation in root["operations"]]) for root in document["programs"]]
    return json.dumps([document["schema_hash"], programs], sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def _same_signed_program(left, right, header_inputs):
    """Compare the bound executable metadata and ignore operation source locations."""
    return _signed_program(left, header_inputs) == _signed_program(right, header_inputs)


def signed_program_identity(document, header_inputs):
    return sha256(_signed_program(document, header_inputs)).hexdigest()


def _read_dependency(item, dependencies):
    dependency = checked_reference(item)
    dependencies[dependency["path"]] = dependency
    return read(dependency["path"])


def _measured_decision(policy_identity, problem_sha256, dependencies):
    """Replay the complete measured inputs through the shared retention solver."""
    from tt_finetune.runtime.global_memory_dataflow_planner import Choice, Hold, Resources, plan
    from prepare_global_retention_plan_5071 import lower

    policy = _read_dependency(policy_identity, dependencies)
    problem = _read_dependency(
        dict(path=str(COST_PROBLEM), sha256=problem_sha256), dependencies)
    if (problem["schema"] != "ORIGINAL_MEASURED_RETENTION_COST_INPUTS_V1"
            or problem["first_policy_sha256"] != policy_identity["sha256"]):
        raise ValueError("Original retention inputs do not bind the measured policy")
    for role in ("original_input_builder", "original_solver", "original_resources"):
        identity = checked_reference(problem[role])
        if role == "original_input_builder" and pin(getfile(lower))["sha256"] != identity["sha256"]:
            raise ValueError("Original retention planner implementation changed")
        dependencies[identity["path"]] = identity
    for implementation in (plan, Resources):
        current = pin(getfile(implementation))
        dependencies[current["path"]] = current

    options = [
        Choice(**dict(row, holds=tuple(Hold(**value) for value in row["holds"])))
        for row in problem["choices"]
    ]
    selected = plan(Resources(**problem["resources"]), options,
                    binding_identity=problem["binding_identity"],
                    baseline_events=tuple(tuple(row) for row in problem["baseline_events"]),
                    beam_width=problem["beam_width"],
                    placement_reserve_bytes=problem["placement_reserve_bytes"],
                    allow_estimated_costs=False)
    if json.dumps(selected, sort_keys=True) != json.dumps(policy["decision"], sort_keys=True):
        raise ValueError("Original measured retention decision did not reproduce")
    return selected["selected"]


def pair_retained_calls(events, producer_programs, consumer_programs, ports):
    """Pair equivalent calls by the original unique shared-input proof."""
    if producer_programs & consumer_programs:
        return None
    producers, consumers = {}, {}
    for index, event in enumerate(events):
        if event["kind"] != "submit":
            continue
        program = event["binary_id"], event["program"]
        if program in producer_programs:
            producers[index] = event["inputs"]
        elif program in consumer_programs:
            consumers[index] = event["inputs"]
    if not producers or len(producers) != len(consumers):
        return None
    if any(len(inputs) != ports for inputs in (*producers.values(), *consumers.values())):
        return None
    chosen = None
    for port in range(ports):
        left = {inputs[port]: index for index, inputs in producers.items()}
        right = {inputs[port]: index for index, inputs in consumers.items()}
        if len(left) != len(producers) or len(right) != len(consumers) or left.keys() != right.keys():
            continue
        matching = {consumer: left[cell] for cell, consumer in right.items()}
        if chosen is not None and matching != chosen:
            return None
        chosen = matching
    if chosen is None or any(producer >= consumer for consumer, producer in chosen.items()):
        return None
    return [dict(producer_event=producer, consumer_event=consumer, same_root_cell_ports=[
                port for port, (left, right) in enumerate(zip(
                    producers[producer], consumers[consumer], strict=True)) if left == right])
            for consumer, producer in chosen.items()]


def signed_module_roles(documents, contracts, header_inputs):
    """Classify identical typed public programs without merging their owners."""
    owners = {role: set() for role in contracts}
    identities = {}
    for binary, doc in documents.items():
        if not doc["programs"] or doc["programs"][0]["private"]:
            continue
        root = doc["programs"][0]
        candidates = [role for role, row in contracts.items()
                      if len(root["inputs"]) == row["inputs"] and len(root["outputs"]) == row["outputs"]
                      and len(root["operations"]) == row["operations"]]
        if not candidates:
            continue
        key = id(doc)
        if key not in identities:
            identities[key] = signed_program_identity(doc, header_inputs)
        for role in candidates:
            if identities[key] == contracts[role]["identity"]:
                owners[role].add((binary, 0))
    return owners


def discover_retained_calls(program, documents, contracts, header_inputs):
    """Locate qualified replay regions and their actual outgoing edges."""
    from .liveness import backward

    owners = signed_module_roles(documents, contracts, header_inputs)
    if not all(owners.values()):
        return None

    schedule = program["variant_schedule"]
    variants = schedule["startup"] + schedule["cycle"]
    carried = [*schedule["startup_final_bindings"], *(edge for variant in variants
        for key in ("entry_bindings", "bindings", "final_bindings") for edge in variant[key])]
    boundary_reads = {item["source"] for item in carried if item["kind"] == "cell"}
    boundary_reads.update(backward(program["blocks"]["finalization"], ()))
    pairs = {}
    for block in ("first", *(row["block"] for row in variants)):
        events = program["blocks"][block]
        rows = pair_retained_calls(events, owners["producer"], owners["consumer"], contracts["producer"]["inputs"])
        if rows is None:
            return None
        by_consumer = {row["consumer_event"]: row for row in rows}
        live = set(boundary_reads)
        for index in range(len(events) - 1, -1, -1):
            event = events[index]
            if index in by_consumer:
                by_consumer[index]["downstream_reads"] = [port for port, cell in
                    enumerate(event["outputs"]) if cell in live]
            live.difference_update(event["outputs"])
            live.update(event["inputs"])
        pairs[block] = rows
    return pairs


def prove_retained_layout_inputs(program, pairs, *, documents):
    """Use the original evolving-generation proof for separately lowered input layouts."""
    guard = original_module('prepare_outer_layout_generation_reuse10914').guard
    from .cached_destination_census import opaque_cached_destinations
    from .outer_layout_proof import indexed_guard

    layouts = {row["label"]: row for row in program["layouts"]}
    entries, assignments = {}, defaultdict(list)
    for block, rows in pairs.items():
        events = program["blocks"][block]
        owners = {cell: index for index, event in enumerate(events) for cell in event["outputs"]}
        for pair in rows:
            pi, ci = pair["producer_event"], pair["consumer_event"]
            for port, (left, right) in enumerate(zip(events[pi]["inputs"], events[ci]["inputs"], strict=True)):
                if left == right or left not in owners or right not in owners:
                    continue
                fi, ri = owners[left], owners[right]
                first, replay = events[fi], events[ri]
                if (not fi < pi < ri < ci or first["kind"] != "toLayout" or replay["kind"] != "toLayout"
                        or first["inputs"] != replay["inputs"]
                        or first["retain_option"] != replay["retain_option"]
                        or any(event["kind"] != "toLayout" for event in events[ri + 1:ci])):
                    continue
                a, b = (layouts[event["layout"]] for event in (first, replay))
                ports = [documents[row["binary_id"]]["programs"][row["program"]]["inputs"][row["port"]]["desc"]
                         for row in (a, b)]
                if ports[0] != ports[1]:
                    continue
                key = block, ri
                request = dict(block=block, producer_event=fi, consumer_event=ri, producer_cell=left,
                    consumer_input=replay["inputs"][0], consumer_output=right, retain_option=replay["retain_option"])
                if entries.setdefault(key, request) != request:
                    return None
                assignments[key].append(((block, pi, ci), port))
    if not entries:
        return {}, dict(edges=[], no_physical_alias_credit=True)

    edges = list(entries.values())
    verify = indexed_guard(guard)
    with opaque_cached_destinations():
        positive = verify(program, documents, edges)
        negative = verify(program, documents, edges[:1], negative=True)
    proved = {(row["block"], row["event"]) for row in positive["checks"] if row["same_original_value"]}
    rejected = {tuple(row) for row in positive["rejected_producer_keys"]}
    if not negative["injected"] or not negative["rejected_producer_keys"]:
        raise ValueError("Original layout proof missed its injected writer")
    equivalent = defaultdict(set)
    for key, row in entries.items():
        if key in proved and (row["block"], row["producer_event"]) not in rejected:
            for pair, port in assignments[key]:
                equivalent[pair].add(port)
    return dict(equivalent), dict(edges=edges, positive=positive, negative=negative,
                                  original_guard=pin(getfile(guard)), no_physical_alias_credit=True)


def retained_prefix_ports(producer, consumer, *, cut, live_outputs, writers):
    """Derive the original retention frontier from the compiled suffix's reads."""
    access = original_module('decoder_prefix_port_plan_4074').access
    generic_key = original_module('decoder_retention_effects_4068').generic_key
    device_bytes = original_module('modular_phase_resource_geometry_001').device_bytes
    preserve_required_empty_objects = original_module('retained_pool_contract_5023').preserve_required_empty_objects
    refs = original_module('review_selective_retention_cuts_5000').refs

    operations = consumer["operations"]
    if not 0 < cut < len(operations):
        return None
    prefix = operations[:cut]
    if any(op["type_type"] == "GenericOp" and generic_key(op) not in writers for op in prefix):
        return None

    live_outputs = sorted(live_outputs)
    defined = {gid for op in prefix for gid in access(op, writers)[1]}
    needed, overwritten = set(), set()
    for operation in operations[cut:]:
        reads, writes = access(operation, writers)
        needed.update((reads - overwritten) & defined)
        overwritten.update(writes)
    needed.update(consumer["outputs"][port]["global_id"] for port in live_outputs
                  if consumer["outputs"][port]["global_id"] not in overwritten)
    frontier = sorted(needed & defined)
    if not frontier:
        return None

    exports = {ref["global_id"]: (port, ref["desc"]) for port, ref in enumerate(producer["outputs"])}
    inputs = {ref["global_id"]: port for port, ref in enumerate(consumer["inputs"])}
    tensors = {ref["global_id"]: ref for ref in refs(consumer)}
    seams, imports = [], []
    for gid in frontier:
        ref = tensors[gid]
        if gid not in exports or exports[gid][1] != ref["desc"]:
            return None
        input_port = inputs.get(gid)
        if input_port is None:
            imports.append(gid)
        seams.append(dict(global_id=gid, producer_output_port=exports[gid][0],
            consumer_existing_input_port=input_port, descriptor=ref["desc"],
            shape=ref["desc"]["shape"], typed_bytes=device_bytes(ref)))

    drop = [i for i, op in enumerate(prefix) if op["type_type"] != "GetDeviceOp"]
    for i, operation in enumerate(operations[cut:], cut):
        if operation["type_type"] != "DeallocateOp" or operation["type"]["in"]["global_id"] not in defined:
            continue
        if operation["type"]["force"]:
            return None
        drop.append(i)
    drop, constructors, proof = preserve_required_empty_objects(consumer, drop, imports)
    return dict(seams=seams, consumer_extra_input_global_ids=imports, consumer_drop_ops=drop,
                consumer_preserve_output_ports=live_outputs,
                consumer_suffix_first_operation=cut, required_literal_empty_objects=constructors, construction=proof)


def _retained_root(root, frontier):
    refs = original_module('review_selective_retention_cuts_5000').refs

    tensors = {ref["global_id"]: ref for ref in refs(root)}
    omitted = set(frontier["consumer_drop_ops"])
    return dict(root, inputs=[*root["inputs"], *(tensors[gid] for gid in frontier["consumer_extra_input_global_ids"])],
        outputs=[root["outputs"][port] for port in frontier["consumer_preserve_output_ports"]],
        operations=[op for index, op in enumerate(root["operations"]) if index not in omitted])


def link_retained_variant(module, frontier, *, linker, proof, metadata_helper, directory):
    """Construct the original literal overlay from the current compiled image."""
    definitions = original_module('retained_pool_contract_5023').definitions
    from tt_finetune.native_compiler_metadata import extract

    original, metadata = (checked_reference(module[name]) for name in ("image", "metadata"))
    executable, proof = checked_reference(linker), checked_reference(proof)
    current = read(metadata["path"])
    root = current["programs"][0]
    if root["private"] or frontier["construction"]["all_tensor_objects_defined_before_use"] is not True:
        raise ValueError("The original retention linker requires a proved public replay program")
    imports = frontier["consumer_extra_input_global_ids"]
    drops = frontier["consumer_drop_ops"]
    live = frontier["consumer_preserve_output_ports"]
    cut = frontier["consumer_suffix_first_operation"]
    directory.mkdir()
    patch, image = directory / "PATCH.json", directory / "retained.ttnn"
    save(patch, dict(extra_inputs=imports, extra_outputs=[], drop_ops=drops, preserve_output_ports=live,
        certified_literal_prefix_end=cut,
        certified_generic_prefix_ops=[i for i, op in enumerate(root["operations"][:cut])
                                      if op["type_type"] == "GenericOp"],
        source_bound_prefix_value_proof=proof, actual_runtime_generation_proof=proof))
    run = subprocess.run([executable["path"], original["path"], str(image), str(patch)],
                         capture_output=True, text=True, timeout=60)
    (directory / "link.log").write_text(run.stdout + run.stderr)
    run.check_returncode()
    link = json.loads(run.stdout)
    payload = image.read_bytes()
    if (link["all_original_bytes_preserved"] is not True
            or link["all_kept_operations_and_private_programs_literal"] is not True
            or payload[link["original_payload_offset"]:] != Path(original["path"]).read_bytes()
            or link["extra_inputs"] != imports or link["extra_outputs"] or link["dropped_ops"] != drops):
        raise ValueError("Original retained linker changed the certified binary payload or ports")

    artifact = pin(image)
    output, request = directory / "metadata", directory / "METADATA_REQUEST.json"
    save(request, dict(helper=metadata_helper, images=[artifact], output=str(output)))
    extract(request)
    metadata = checked_reference(read(output / "index.json")[artifact["sha256"]])
    retained = _retained_root(root, frontier)
    expected = dict(current, programs=[retained, *current["programs"][1:]])
    headers = {}
    if (not definitions(retained)["all_tensor_objects_defined_before_use"]
            or not _same_signed_program(expected, read(metadata["path"]), headers)):
        raise ValueError("Original retained linker emitted a different executable interface")
    report = directory / "REVIEW.json"
    save(report, dict(original=original, image=artifact, metadata=metadata, frontier=frontier,
        numerical_and_generation_proof=proof, patch=pin(patch), linker=executable, link=link,
        implementation_dependencies=[executable, proof, metadata_helper, *headers.values()]))
    return dict(image=artifact, metadata=metadata), pin(report)


def certify_retained_prefix(program, pairs, *, documents, choices, layouts, writers):
    """Prove the original literal cuts against actual compiled caller generations."""
    local_prove = original_module('decoder_prefix_value_proof_4065').prove
    generic_key = original_module('decoder_retention_effects_4068').generic_key
    stable = original_module('modular_shared_value_analysis_002').stable
    summarize = original_module('inspect_shared_backward_model_5829').summarize
    guard = original_module('prepare_native_private_pure_reuse10918').guard
    from .cached_destination_census import opaque_cached_destinations

    headers, scopes = {}, {}
    bounds = defaultdict(set)
    for block, rows in pairs.items():
        for pair in rows:
            call = program["blocks"][block][pair["consumer_event"]]
            root = documents[call["binary_id"]]["programs"][call["program"]]
            bounds[id(root)].update(pair["downstream_reads"])

    options, visits, local = {name: {} for name in choices}, [], []
    for block, rows in pairs.items():
        events = program["blocks"][block]
        for pair in rows:
            pi, ci = (pair[name + "_event"] for name in ("producer", "consumer"))
            pe, ce = events[pi], events[ci]
            a, b = (documents[e["binary_id"]]["programs"][e["program"]] for e in (pe, ce))
            key = id(a), id(b)
            if key not in scopes:
                fa, fb = ([i for i, op in enumerate(root["operations"]) if op["type_type"] != "DeallocateOp"]
                          for root in (a, b))
                items = {}
                for name, count in choices.items():
                    if not 0 < count < min(len(fa), len(fb)):
                        return None
                    left, right = ([stable(_signed_operation(root["operations"][i], headers))
                                    for i in order[:count]] for root, order in ((a, fa), (b, fb)))
                    if left != right:
                        return None
                    frontier = retained_prefix_ports(a, b, cut=fb[count], live_outputs=bounds[id(b)], writers=writers)
                    if frontier is None:
                        return None
                    retained = _retained_root(b, frontier)
                    held = {seam["global_id"] for seam in frontier["seams"]}
                    held_ports = {("arg", i) for i, ref in enumerate(retained["inputs"]) if ref["global_id"] in held}
                    if held_ports & summarize(retained, writers)["writes"]:
                        return None
                    effects = {i: dict(writers[generic_key(op)], write_only_full_physical_tile_output=True)
                               for i, op in enumerate(a["operations"][:fa[count]])
                               if op["type_type"] == "GenericOp"}
                    items[name] = fa[count], frontier, effects
                scopes[key] = items
            shared = set(pair["same_root_cell_ports"]) | layouts.get((block, pi, ci), set())
            inputs = {a["inputs"][port]["global_id"] for port in shared}
            protected = set()
            for name, (cut, frontier, effects) in scopes[key].items():
                try:
                    local_proof = local_prove(a, cut, effects, shared)
                except AssertionError:
                    return None
                protected.update(inputs.intersection(local_proof["reads"]))
                protected.update(seam["global_id"] for seam in frontier["seams"])
                prior = options[name].setdefault(ce["binary_id"], frontier)
                if prior != frontier:
                    return None
                local.append(dict(block=block, producer_event=pi, consumer_event=ci,
                                  choice=name, verified_input_ports=sorted(shared), proof=local_proof))
            visits.append(dict(block=block, producer_event=pi, consumer_event=ci,
                               producer_binary=pe["binary_id"], exports=sorted(protected)))
    if not visits:
        return None
    with opaque_cached_destinations():
        positive = guard(program, documents, visits)
        negative = guard(program, documents, visits, negative=True)
    if not negative["injected"] or not negative["violations"]:
        raise ValueError("Original retention proof missed its injected writer")
    if not positive["all_intervening_writes_disjoint"]:
        return None
    return options, dict(positive=positive, negative=negative, local=local,
        include_dependencies=list(headers.values()), original_proofs=[pin(getfile(local_prove)), pin(getfile(guard))],
        physical_acceptance=False)


def link_retained_variants(program, options, *, linker, proof, metadata_helper, directory):
    """Share identical linked bytes without merging independent runtime owners."""
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    next_id = max(modules) + 1
    output, reports = {}, {}
    linked = {}
    directory.mkdir()
    for name, selected in options.items():
        variants = output[name] = {}
        for binary, frontier in selected.items():
            original = modules[binary]
            typed = json.dumps(frontier, sort_keys=True, separators=(",", ":"), allow_nan=False)
            identity = original["image"]["sha256"], original["metadata"]["sha256"], typed
            if identity not in linked:
                linked[identity] = link_retained_variant(original, frontier, linker=linker, proof=proof,
                    metadata_helper=metadata_helper, directory=directory / str(len(linked)))
            module, report = linked[identity]
            variants[binary] = dict(module, image=dict(module["image"], binary_id=next_id))
            reports[report["path"]] = report
            next_id += 1
    return output, list(reports.values())


def bind_retained_variants(program, options, selected):
    """Bind the original retained seam across each selected execution body."""
    from .liveness import compile_liveness

    changes, metadata = [], {}
    for name, (spec, variants) in options.items():
        for block, pairs in spec["pairs_by_actual_block"].items():
            for ordinal, pair in enumerate(sorted(pairs, key=lambda row: row["producer_event"])):
                if selected[ordinal] != name:
                    continue
                pi, ci = pair["producer_event"], pair["consumer_event"]
                producer, consumer = (program["blocks"][block][index] for index in (pi, ci))
                if consumer["program"] != 0:
                    raise ValueError("The original retained linker requires its public replay program")
                module = variants[consumer["binary_id"]]
                before = deepcopy(consumer)
                held = []
                for seam in spec["seams"]:
                    cell = producer["outputs"][seam["producer_output_port"]]
                    held.append(cell)
                    port = seam["consumer_existing_input_port"]
                    if port is None:
                        consumer["inputs"].append(cell)
                    else:
                        consumer["inputs"][port] = cell
                consumer["outputs"] = [consumer["outputs"][port] for port in spec["consumer_preserve_output_ports"]]
                consumer["binary_id"] = module["image"]["binary_id"]
                path = module["metadata"]["path"]
                if path not in metadata:
                    metadata[path] = read(checked_reference(module["metadata"])["path"])["programs"][0]
                root = metadata[path]
                if len(consumer["inputs"]) != len(root["inputs"]) or len(consumer["outputs"]) != len(root["outputs"]):
                    raise ValueError("Original retained variant ABI differs from its caller")
                for point in program["owner_completion_retirement"]["points"]:
                    if point["block"] == block and pi < point["before_event"] <= ci:
                        point["keep_cells"] = sorted(set(point["keep_cells"]) | set(held))
                changes.append(dict(block=block, layer_ordinal=ordinal, option=name,
                    producer_event=pi, consumer_event=ci, retained_cells=held,
                    original=before, candidate=deepcopy(consumer)))
    if compile_liveness(program) != program:
        raise ValueError("Original retained bindings changed completion or phi ownership")
    return changes


def apply_direct_retention(program, pairs, options, variants, selected, *,
                           proof, overlays, selection, directory):
    """Use the existing compiler and physical handoff for a selected live frontier."""
    from .direct_placement import bind_optimized_phases
    from .liveness import simulate
    from .optimization import OriginalOptimizationPipeline, _seal_composition

    positive = read(checked_reference(proof)["path"])
    if (not positive["positive"]["all_intervening_writes_disjoint"]
            or not positive["negative"]["injected"] or not positive["negative"]["violations"]
            or read(checked_reference(positive["input"])["path"]) != program):
        raise ValueError("Original direct retention requires its live generation proof")
    allocated = set(selected.values()) - {"recompute"}
    if not allocated:
        return program
    pipeline = OriginalOptimizationPipeline(source_root=Path(__file__).resolve().parent,
                                            directory=directory)
    before = pipeline._binding(program, "input")
    candidate = deepcopy(program)
    bindings = {}
    dependencies = [proof, selection, *positive["original_proofs"], *positive["include_dependencies"]]
    current_images = {row["image"]["binary_id"]: checked_reference(row["image"])
                      for row in program["modules"] if any(row["image"]["binary_id"] in options[name]
                                                           for name in allocated)}
    linked_images = {}
    for item in overlays:
        result = read(checked_reference(item)["path"])
        dependencies.extend([item, result["original"], result["image"], result["metadata"],
                             result["patch"], *result["implementation_dependencies"]])
        if result["numerical_and_generation_proof"] != proof:
            raise ValueError("Original direct retention overlay belongs to a different proof")
        linked_images[result["image"]["sha256"]] = result
    for name in options:
        if name not in allocated:
            continue
        choices = options[name]
        original, *other = choices.values()
        if any(frontier != original for frontier in other):
            raise ValueError("Original direct retention needs one signed frontier for each variant")
        if choices.keys() != variants[name].keys():
            raise ValueError("Original direct retention needs all proved submitted variants")
        for source, variant in variants[name].items():
            result = linked_images[variant["image"]["sha256"]]
            if (result["frontier"] != choices[source] or result["original"]["sha256"] != current_images[source]["sha256"]
                    or result["image"] != checked_reference(variant["image"]) or result["metadata"] != variant["metadata"]):
                raise ValueError("Direct retention binding differs from its original literal linker result")
        bindings[name] = dict(original, pairs_by_actual_block=pairs), variants[name]
        candidate["modules"].extend(variants[name].values())
    changes = bind_retained_variants(candidate, bindings, selected)
    candidate = bind_optimized_phases(program, candidate)
    lifetime = [simulate(candidate, count) for count in (5, 24)]
    by_path = {item["path"]: checked_reference(item) for item in dependencies}
    receipt = directory / "REVIEW.json"
    save(receipt, dict(contract="ORIGINAL_DIRECT_RETAINED_FRONTIER_V1", changes=changes,
        generation_proof=proof, selection=selection, simulations=lifetime,
        estimated_physical_fit_only=True, implementation_dependencies=list(by_path.values())))
    after = pipeline._binding(candidate, "output")
    pipeline.record_selection(before, after, [dict(pass_name=DIRECT_PASS_NAME, result=pin(receipt))])
    return _seal_composition(pipeline, candidate, preceding=program["original_optimization_composition"])


def _verify_generations(program, roots, originals, options, authority, dependencies, input_identity):
    from current_retention_analysis_4838 import head_copy_contracts
    local_prove = original_module('decoder_prefix_value_proof_4065').prove
    generic_key = original_module('decoder_retention_effects_4068').generic_key
    prove = original_module('decoder_retention_effects_4068').prove
    qualified_contracts = original_module('decoder_retention_effects_4068').qualified_contracts
    stable = original_module('modular_shared_value_analysis_002').stable

    known = qualified_contracts()
    witnesses = head_copy_contracts(
        dict(head_tile_transport_review=authority["head_transport"]), roots, known)
    for before, after in zip(originals, roots, strict=True):
        for old, new in zip(before["operations"], after["operations"], strict=True):
            if old["type_type"] == "GenericOp" and generic_key(old) in known:
                roles = known[generic_key(old)]
                if known.setdefault(generic_key(new), roles) != roles:
                    raise ValueError("Original producer's bytes resolve to conflicting writer roles")
    for witness in witnesses:
        for name in ("component", "execution", "actual_program", "metadata", "image"):
            item = checked_reference(witness["evidence"][name])
            dependencies[item["path"]] = item
    producer, consumer = roots
    blocks = ["first", *(row["block"] for row in program["variant_schedule"]["cycle"])]
    spec = options["retain_full_prefix"][0]
    producer_programs, consumer_programs = ({(spec[role]["image"]["binary_id"], 0)}
                                           for role in ("producer", "consumer"))
    pairs = {block: pair_retained_calls(program["blocks"][block], producer_programs, consumer_programs,
                                       len(producer["inputs"])) for block in blocks}
    if any(rows is None for rows in pairs.values()):
        raise ValueError("Original retained prefix no longer has a unique producer for each consumer")
    forward = [i for i, op in enumerate(producer["operations"]) if op["type_type"] != "DeallocateOp"]
    backward = [op for op in consumer["operations"] if op["type_type"] != "DeallocateOp"]
    results = {}
    headers = {}
    for name, (spec, _) in options.items():
        count = spec["literal_elided_numerical_operations"]
        if ([stable(_signed_operation(producer["operations"][i], headers)) for i in forward[:count]]
                != [stable(_signed_operation(op, headers)) for op in backward[:count]]):
            raise ValueError("Original retained prefix no longer has identical numerical operations")
        cut = forward[count]
        effects = {i: dict(known[generic_key(op)], write_only_full_physical_tile_output=True)
                   for i, op in enumerate(producer["operations"][:cut]) if op["type_type"] == "GenericOp"}
        for calls in pairs.values():
            for pair in calls:
                local_prove(producer, cut, effects, set(pair["same_root_cell_ports"]))
        frontier = retained_prefix_ports(producer, consumer, cut=spec["consumer_suffix_first_operation"],
                                         live_outputs=spec["consumer_preserve_output_ports"], writers=known)
        if frontier is None or any(frontier[field] != spec[field] for field in (
                "seams", "consumer_extra_input_global_ids", "consumer_preserve_output_ports")):
            raise ValueError("The original retained-port frontier no longer matches the live compiler contract")
        observation = dict(model=program["model"], run=input_identity, program=input_identity,
            frontier=[dict(global_id=seam["global_id"], producer_existing_output_port=seam["producer_output_port"])
                      for seam in spec["seams"]])
        proof = prove(observation, known, plan_override=program)
        if not proof["all_intervening_writes_disjoint"]:
            raise ValueError("A fresh writer intersects an original retained generation")
        spec["pairs_by_actual_block"] = pairs
        results[name] = proof
    dependencies.update(headers)
    return pairs, results


def restore(program, *, source_root, directory, input_identity, supervised=False):
    """Bind the existing retained variants and planner to a freshly matched graph."""
    authority_pin = pin(AUTHORITY)
    catalog = read(AUTHORITY)
    if (program["geometry"] != catalog["geometry"]
            or program["schema"] != "experimental_compact_training_program_variants_v3"
            or program["trace_replay"] or program["variant_schedule"]["startup"]
            or len(program["variant_schedule"]["cycle"]) != 1):
        return None
    authority = {
        name: checked_reference(dict(item, path=str(source_root / item["path"])))
        for name, item in catalog["authorities"].items()
    }
    dependencies = {item["path"]: item for item in [authority_pin, *authority.values()]}
    full, partial = (read(authority[name]["path"]) for name in ("full", "partial"))
    specs = {name: _read_dependency(review["port_plan"], dependencies)
             for name, review in (("full", full), ("partial", partial))}
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    original_roots, current_roots = [], []
    for role in ("producer", "consumer"):
        archived = specs["full"][role]
        current = modules.get(archived["image"]["binary_id"])
        if current is None:
            return None
        old, new = (_read_dependency(row["metadata"], dependencies) for row in (archived, current))
        header_inputs = {}
        if not _same_signed_program(old, new, header_inputs):
            return None
        dependencies.update(header_inputs)
        for row in (archived, current):
            item = checked_reference(row["image"])
            dependencies[item["path"]] = item
        original_roots.append(old["programs"][0])
        current_roots.append(new["programs"][0])
    from prepare_decoder_retention_4075 import simulate
    from .original_retention_placement import replay_original_placement

    terminal = read(authority["terminal"]["path"])
    if terminal["model_training_steps"] != 24 or not terminal["device_closed"]:
        raise ValueError("Original decoder-retention hardware evidence differs")
    variants = {
        "retain_attention": (specs["partial"], partial["retained_consumer"]),
        "retain_full_prefix": (specs["full"], full["candidate"]),
    }
    for name, review in (("full", full), ("partial", partial)):
        proof = _read_dependency(review["proof"], dependencies)
        if not proof["actual_recurrent_generation_proof"]["all_intervening_writes_disjoint"]:
            raise ValueError(f"Original {name} retention has no generation proof")
        link = review["link"]
        if not link["all_original_bytes_preserved"] or not link["all_kept_operations_and_private_programs_literal"]:
            raise ValueError(f"Original {name} retention changed its numerical suffix")
    pairs, generations = _verify_generations(
        program, current_roots, original_roots, variants, authority, dependencies, input_identity)
    chosen = _measured_decision(authority["first_policy"], catalog["measured_cost_problem_sha256"], dependencies)
    decision = {int(row["region"].rsplit("-", 1)[1]): row["identity"] for row in chosen}
    if any(set(range(len(calls))) != set(decision) for calls in pairs.values()):
        return None
    placement_inputs = dict(path=str(PLACEMENT_INPUTS), sha256=catalog["measured_placement_problem_sha256"])
    repriced = replay_original_placement(
        authority["high_end"], placement_inputs, dependencies,
        directory=directory.with_name(f"{directory.name}-placement"), source_root=source_root,
        supervised=supervised)
    for ordinal in repriced["selected_additional_layer_ordinals"]:
        if decision.get(ordinal) != "retain_attention":
            raise ValueError("Original repriced retention does not match the prior schedule")
        decision[ordinal] = "retain_full_prefix"
    result = deepcopy(program)
    for _, module in variants.values():
        if module["image"]["binary_id"] in modules:
            raise ValueError("An original retained module identity conflicts with the fresh graph")
        for key in ("image", "metadata"):
            item = checked_reference(module[key])
            dependencies[item["path"]] = item
        result["modules"].append(module)
    changes = bind_retained_variants(result, {name: (
        spec, {spec["consumer"]["image"]["binary_id"]: module})
        for name, (spec, module) in variants.items()}, decision)
    if len(changes) != len(decision) * len(pairs):
        raise ValueError("Original retention did not bind each live decoder region")
    liveness = [simulate(result, steps) for steps in (5, 24)]
    directory.mkdir()
    receipt = directory / "REVIEW.json"
    save(receipt, dict(contract="SOURCE_EXACT_ORIGINAL_MEASURED_DECODER_RETENTION",
        generations=generations, lifetimes=liveness, applied_calls=len(changes), selected_counts=dict(Counter(decision.values())),
        implementation_dependencies=list(dependencies.values()),
        device_capacity_correctness_and_timing_pending=True, memory_placement_policy=repriced["placement_policy"]))
    return result, receipt
