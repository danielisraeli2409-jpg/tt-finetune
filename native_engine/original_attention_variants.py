"""Use the original score lifetime and streamed bound binaries on their exact parents."""

import json
from hashlib import sha256
from pathlib import Path

from .optimization import checked_reference, pin, read, save, serialized_module_abi
from .original_optimizer_loader import original_reference


PASS_NAME = "original_attention_score_lifetime_and_streamed_bounds"
READER_TRANSPORT_PASS = "original_attention_bias_mask_and_backward_reader_transport"
READER_TRANSPORT_CATALOG = Path(__file__).parent / "resources/original-attention-reader-transport.json"


def _reader_transport_scope(program, authority):
    expected = set(authority["source_images"])
    if program.get("trace_replay"):
        return None
    used = {op["binary_id"] for block in program["blocks"].values()
            for op in block if op["kind"] == "submit"}
    matches = [(row["image"]["sha256"], index) for index, row in enumerate(program["modules"])
               if row["image"]["binary_id"] in used and row["image"]["sha256"] in expected]
    indices = dict(matches)
    if len(matches) != len(expected) or indices.keys() != expected:
        return None
    return indices


def _compiled_body_digest(document):
    """Keep runtime fields, including descriptors, and ignore source locations."""
    if document.get("nonfinite_literals_tagged_for_analysis_only"):
        return None
    runtime = {key: value for key, value in document.items()
               if key not in ("programs", "original_runtime_JSON",
                              "nonfinite_literals_tagged_for_analysis_only")}
    runtime["programs"] = [
        dict(body, operations=[
            {key: value for key, value in operation.items()
             if key not in ("loc_info", "debug_info")}
            for operation in body["operations"]])
        for body in document["programs"]
    ]
    try:
        encoded = json.dumps(runtime, sort_keys=True, allow_nan=False).encode()
    except ValueError:
        return None
    return sha256(encoded).hexdigest()


def direct_reader_transport_scope(program, *, authority=None):
    """Join freshly compiled owners to the full original reader body."""
    if authority is None:
        authority = read(READER_TRANSPORT_CATALOG)
    expected = authority["source_runtime_bodies"]
    if expected.keys() != set(authority["source_images"]):
        raise ValueError("Original reader body catalog is missing a root")
    ids = {body: digest for digest, body in expected.items()}
    if len(ids) != len(expected):
        raise ValueError("Original reader bodies do not identify distinct runtime owners")
    used = {op["binary_id"] for block in program["blocks"].values()
            for op in block if op["kind"] == "submit"}
    matching = {}
    bodies = {}
    for index, module in enumerate(program["modules"]):
        if module["image"]["binary_id"] not in used:
            continue
        path = module["metadata"]["path"]
        if path not in bodies:
            bodies[path] = _compiled_body_digest(read(path))
        digest = ids.get(bodies[path])
        if digest is not None:
            if digest in matching:
                return None
            checked_reference(module["metadata"])
            matching[digest] = index
    return matching if matching.keys() == expected.keys() else None


def original_reader_BF16_owners(program, *, source_root):
    """Use the literal owner cohort that preceded the original transports."""
    authority = read(READER_TRANSPORT_CATALOG)
    if _reader_transport_scope(program, authority) is None:
        return {}
    parent = authority["typed_BF16_owners"]
    p = source_root / "modular-compiled-training-20261028-001" / parent["path"]
    cohort = read(checked_reference(original_reference(dict(parent, path=str(p))))["path"])
    if cohort["all_noncreation_arithmetic_and_original_payload_literal"] is not True:
        raise ValueError("Original attention literal owner proof is incomplete")
    images = {}
    for row in cohort["modules"]:
        original = row["original_module"]["image"]["sha256"]
        selected = row["image"]["sha256"]
        if images.setdefault(original, selected) != selected:
            raise ValueError("Original attention literal owner cohort is ambiguous")
    if not images:
        raise ValueError("Original attention literal owner cohort is empty")
    return images


def _reader_transport_rewrite(program, *, source_root):
    catalog = pin(READER_TRANSPORT_CATALOG)
    authority = read(catalog["path"])
    indices = _reader_transport_scope(program, authority)
    direct = indices is None
    if direct:
        if "direct_placement_scope" not in program or program.get("trace_replay"):
            return None
        expected = authority["source_runtime_bodies"]
        indices = direct_reader_transport_scope(program, authority=authority)
        if indices is None:
            return None
    root = source_root / "modular-compiled-training-20261028-001"
    dependencies = {catalog["path"]: catalog}

    def need(item):
        actual = checked_reference(item)
        dependencies[actual["path"]] = actual
        return actual["path"]

    def archive(item):
        return original_reference(dict(item, path=str(root / item["path"])))

    terminal = read(need(archive(authority["terminal"])))
    if (not terminal["device_closed"] or not terminal["complete_step_one_launch"]
            or terminal["model_training_steps"] < 4):
        raise ValueError("Original attention transport lacks a completed device observation")
    modules = list(program["modules"])
    changes = []
    for stage in authority["stages"]:
        stage_reference = archive(stage)
        proof = read(need(stage_reference))
        need(original_reference(proof["producer"]))
        if "transformer" in proof:
            need(original_reference(proof["transformer"]))
        if proof["inverse_original_program_exact"] is not True:
            raise ValueError("Original attention transport graph guard is missing")
        for change in proof["changes"]:
            original, candidate = change["original"], change["candidate"]
            source_hash = original["image"]["sha256"]
            index = indices.pop(source_hash)
            source = modules[index]
            need(source["image"])
            need(original_reference(original["image"]))
            selected_image = original_reference(candidate["image"])
            selected_metadata = original_reference(candidate["metadata"])
            need(selected_image)
            current = read(need(source["metadata"]))
            parent = read(need(original_reference(original["metadata"])))
            selected = read(need(selected_metadata))
            if (source["image"]["sha256"] != source_hash
                    and (not direct or _compiled_body_digest(parent) != expected.get(source_hash)
                         or _compiled_body_digest(current) != expected.get(source_hash))):
                raise ValueError("Original reader runtime body changed")
            if not serialized_module_abi(parent) == serialized_module_abi(current) == serialized_module_abi(selected):
                raise ValueError("Original attention reader transport changed its signed module ports")
            image = {**candidate["image"], **selected_image, "binary_id": source["image"]["binary_id"]}
            modules[index] = dict(source, image=image, metadata=selected_metadata)
            indices[image["sha256"]] = index
            changes.append(dict(original=source, selected=modules[index], original_proof=stage_reference))
    if indices.keys() != set(authority["selected_images"]):
        raise ValueError("Original attention reader transport did not reproduce its complete chain")
    review = dict(contract="ORIGINAL_EXACT_ATTENTION_READER_TRANSPORT_AND_UNCHANGED_ROOT_PORTS",
        changes=changes, implementation_dependencies=list(dependencies.values()),
        full_outer_schedule_and_tensor_ownership_unchanged=True,
        physical_resources_recomputed_from_selected_metadata=True,
        original_observation_is_diagnostic_only=True)
    return dict(program, modules=modules), review


def restore_reader_transport(program, *, source_root, directory):
    """Select the original reader-only binaries for their exact compiled owners."""
    result = _reader_transport_rewrite(program, source_root=source_root)
    if result is None:
        return None
    candidate, review = result
    directory.mkdir()
    report = directory / "REVIEW.json"
    save(report, review)
    return candidate, report


def verify_direct_reader_transport(parent, linked, receipt, *, source_root):
    """Verify the exact reader replacements at the direct physical boundary."""
    result = _reader_transport_rewrite(parent, source_root=source_root)
    if result is None:
        raise ValueError("Direct attention reader composition has no matching compiled owners")
    candidate, expected = result
    if read(checked_reference(receipt)["path"]) != expected:
        raise ValueError("Direct attention reader proof differs from the verified rewrite")
    selected = {row["selected"]["image"]["binary_id"] for row in expected["changes"]}
    linked_modules = {row["image"]["binary_id"]: row for row in linked["modules"]}
    if any(linked_modules.get(row["image"]["binary_id"]) != row
           for row in candidate["modules"] if row["image"]["binary_id"] in selected):
        raise ValueError("Direct physical preparation changed a qualified reader image")


def _same_live_generations(program, score_id, bounds_id, dq_id):
    """Check the original port relationship and the intervening DQ output owner."""
    schedule = program["variant_schedule"]
    blocks = {"first", *(row["block"] for row in schedule["startup"] + schedule["cycle"])}
    if "body" in program["blocks"]:
        blocks.add("body")
    counts = {}
    for name in sorted(blocks):
        events = program["blocks"][name]
        last_writer = {}
        score_sites = {}
        checked = 0
        for index, event in enumerate(events):
            module = event.get("binary_id") if event["kind"] == "submit" else None
            if module == score_id:
                shared = event["inputs"][4:8]
                score_sites[index] = (event, tuple(last_writer.get(cell) for cell in shared))
            elif module == bounds_id:
                statistics = event["inputs"][2:5]
                shared = event["inputs"][5:9]
                producers = {last_writer.get(cell) for cell in statistics}
                if len(producers) != 1 or next(iter(producers)) not in score_sites:
                    raise ValueError("Original bound scan consumes different statistics generations")
                producer, = producers
                score, writers = score_sites[producer]
                if (statistics != [score["outputs"][port] for port in (3, 2, 1)]
                        or shared != score["inputs"][4:8]
                        or tuple(last_writer.get(cell) for cell in shared) != writers):
                    raise ValueError("Original bound scan consumes different Q/K/V/dY owners")
                protected = set(statistics + shared)
                for intervening in events[producer + 1:index]:
                    if protected.intersection(intervening["inputs"] + intervening["outputs"]):
                        # The original DQ variant mutates its own port zero
                        # (the separate score output zero) and reads these ports.
                        if (intervening["kind"] != "submit" or intervening.get("binary_id") != dq_id
                                or intervening["inputs"][0] != score["outputs"][0]
                                or protected.intersection(intervening["outputs"])):
                            raise ValueError("An unproved operation touches the original attention owners")
                checked += 1
            last_writer.update({cell: index for cell in event["outputs"]})
        if not checked or checked != len(score_sites):
            raise ValueError("Original attention score and bound scans are not one-to-one")
        counts[name] = checked
    return counts


def restore(program, *, source_root, directory):
    catalog = pin(Path(__file__).parent / "resources/original-attention-variants.json")
    authority = read(catalog["path"])
    if program["geometry"] != authority["geometry"] or program.get("trace_replay"):
        return None
    used = {op["binary_id"] for block in program["blocks"].values()
            for op in block if op["kind"] == "submit" and op["program"] == 0}
    indices = {row["image"]["sha256"]: index for index, row in enumerate(program["modules"])
               if row["image"]["binary_id"] in used}
    if not all(chain["root_image_sha256"] in indices for chain in authority["chains"]):
        return None
    dependencies = {catalog["path"]: catalog}

    def need(item):
        actual = checked_reference(item)
        dependencies[actual["path"]] = actual
        return actual["path"]

    def packaged(item):
        return original_reference(dict(item, path=str(source_root / item["path"])))

    terminal = read(need(packaged(authority["device_terminal"])))
    archive = read(need(packaged(authority["final_archive"])))
    if terminal["model_training_steps"] != 24 or not terminal["device_closed"]:
        raise ValueError("Original attention chain lacks its completed device execution")
    dq = read(need(original_reference(archive["column_DQ_review"])))
    dq_candidate = dq["candidate"]
    if (dq_candidate["image"]["sha256"] not in indices
            or not dq["original_state_RNG_optimizer_completion_and_retention_edges_unchanged"]):
        return None
    dq_source = program["modules"][indices[dq_candidate["image"]["sha256"]]]
    if dq_source["metadata"]["sha256"] != dq_candidate["metadata"]["sha256"]:
        return None
    for item in (dq_source["image"], dq_source["metadata"]):
        need(item)
    for item in (dq["component"]["actual_program"], dq["component"]["execution"]):
        need(original_reference(item))
    roles = {chain["name"]: program["modules"][indices[chain["root_image_sha256"]]]["image"]["binary_id"]
             for chain in authority["chains"]}
    generations = _same_live_generations(program, roles["score_exponential_lifetimes"],
        roles["streamed_bound_scan"], dq_source["image"]["binary_id"])
    stage_digests = {stage["review"]["sha256"] for chain in authority["chains"] for stage in chain["stages"]}
    archive_receipts = [original_reference(item) for item in archive.values()
                        if isinstance(item, dict) and "path" in item and item.get("sha256") in stage_digests]
    modules = list(program["modules"])
    changes = []
    for chain in authority["chains"]:
        index = indices[chain["root_image_sha256"]]
        source = modules[index]
        need(source["image"])
        abi = serialized_module_abi(read(need(source["metadata"])))
        previous = source
        receipts = []
        for stage in chain["stages"]:
            reference = stage["review"]
            receipt = packaged(reference)
            if receipt not in archive_receipts:
                raise ValueError("Original attention chain is detached from the completed program")
            document = read(need(receipt))
            fields = stage["fields"]
            if len(fields) == 4:
                op_list, ordinal, old_key, new_key = fields
                change, = document[op_list]
                if ordinal != 0:
                    raise ValueError("Original internal packet stage lost its single image replacement")
                before, selected = change[old_key], change[new_key]
            else:
                old_key, new_key, graph_key = fields
                before, selected = document[old_key], document[new_key]
                if not document[graph_key] or any(row["original"] != row["candidate"] for row in document[graph_key]):
                    raise ValueError("Original attention pass changed an external schedule")
            before, selected = (
                dict(row, image={**row["image"], **original_reference(row["image"])},
                     metadata=original_reference(row["metadata"]))
                for row in (before, selected)
            )
            for static in (before, selected):
                need(static["image"])
                if serialized_module_abi(read(need(static["metadata"]))) != abi:
                    raise ValueError("Original attention stage changed its signed root ports")
            if before["image"]["sha256"] != previous["image"]["sha256"] or before["metadata"]["sha256"] != previous["metadata"]["sha256"]:
                raise ValueError("Original attention stage does not start at the selected predecessor")
            if (before["image"]["sha256"], selected["image"]["sha256"]) != (stage["source_sha256"], stage["next_sha256"]):
                raise ValueError("Original attention chain image identity changed")
            identities = document.get("source_files", document.get("sources", {}))
            for path, digest in identities.items():
                need(original_reference(dict(path=path, sha256=digest)))
            previous = selected
            receipts.append(receipt)
        replacement = dict(source, image=dict(previous["image"], binary_id=source["image"]["binary_id"]),
                           metadata=previous["metadata"])
        modules[index] = replacement
        changes.append(dict(algorithm=chain["name"], original=source, current=replacement, original_stages=receipts))
    directory.mkdir()
    report = directory / "REVIEW.json"
    save(report, dict(contract="ORIGINAL_SIGNED_ATTENTION_REGION_CHAIN_AND_UNCHANGED_ROOT_PORTS",
        changes=changes, implementation_dependencies=list(dependencies.values()),
        fresh_shared_statistics_and_QKV_dY_generations=generations,
        full_original_outer_training_schedule_and_state_bindings_unchanged=True,
        active_core_CB_and_DRAM_resources_to_be_planned_from_selected_metadata=True,
        fresh_Device_capacity_and_exactness_pending=True))
    return dict(program, modules=modules), report
