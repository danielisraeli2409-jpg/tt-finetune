"""Apply the original uniform-mask and singleton-broadcast overlays to compiled loss."""

from .original_optimizer_loader import original_module, original_reference

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from .optimization import checked_reference, pin, read, save


PASS_NAME = "original_head_loss_mask_and_broadcast_compaction"
POINTWISE_PASS_NAME = "original_head_loss_pointwise_destinations"
_TOOLS = (
    ("compact-uniform-mask-v2-5231", "compact-uniform-mask-linker",
     "compact_uniform_mask_linker_5230.cpp",
     "eb4616417c7b4ea4dd44723052cdfbe4398d8a71468d891fc010f1dffb86cc3c"),
    ("singleton-repeat-broadcast-5243", "singleton-repeat-broadcast-linker",
     "singleton_repeat_broadcast_linker_5242.cpp",
     "77f3cd5e49a1fcaf0604e1dd990a0112b9023971190c136a91ba9dc3aa699ff8"),
)


def _loss_modules(program):
    owner = program["experimental_owned_forward"]["phase_plan"]
    phases = read(checked_reference(owner)["path"])["phase_partitions"]
    loss, other = set(), set()
    for block, events in program["blocks"].items():
        spans = [(part["start_event"], part["end_event_exclusive"])
                 for part in phases.get(block, ()) if part["phase"] == "head_loss_and_top_gradient"]
        for index, event in enumerate(events):
            if event["kind"] != "submit":
                continue
            selection = loss if event["program"] == 0 and any(a <= index < b for a, b in spans) else other
            selection.add(event["binary_id"])
    other.update(row["binary_id"] for row in program["layouts"] if row["program"] != 0)
    grouped = defaultdict(list)
    for index, row in enumerate(program["modules"]):
        if row["image"]["binary_id"] in loss - other:
            grouped[row["image"]["sha256"]].append((index, row))
    return grouped.values()


def _tool(source_root, specification):
    stage, name, filename, identity = specification
    folder = source_root / "modular-compiled-training-20261028-001" / stage
    build = checked_reference(dict(path=str(folder / "BUILD.json"), sha256=identity))
    command = read(build["path"])
    if command["exit_code"] != 0:
        raise ValueError("Original head/loss linker build did not finish")
    source = checked_reference(dict(path=str(source_root / filename), sha256=command["source_sha256"]))
    binary = checked_reference(dict(path=str(folder / name), sha256=command["tool_sha256"]))
    return binary, (build, source, binary)


def _link(tool, original, patch, op_key, operations, directory, metadata_helper):
    directory.mkdir()
    edit = directory / "PATCH.json"
    target = directory / "head.ttnn"
    save(edit, patch)
    source = Path(checked_reference(original)["path"])
    result = subprocess.run([tool["path"], str(source), str(target), str(edit)],
                            capture_output=True, text=True, timeout=90)
    (directory / "link.log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    receipt = json.loads(result.stdout)
    if (receipt[op_key] != operations
            or target.read_bytes()[receipt["original_payload_offset"]:] != source.read_bytes()):
        raise ValueError("Original head/loss linker changed unproved operation bytes")
    image = pin(target)
    actual = read(_metadata(image, directory, metadata_helper)["path"])
    return image, actual, receipt


def _metadata(image, directory, metadata_helper):
    from tt_finetune.native_compiler_metadata import extract

    request = directory / "METADATA_REQUEST.json"
    metadata = directory / "metadata"
    save(request, dict(helper=metadata_helper, output=str(metadata), images=[image]))
    extract(request)
    return checked_reference(read(metadata / "index.json")[image["sha256"]])


def _direct_mask_repeat(root, refs):
    """Recognize an already tiled mask column consumed by one BF16 multiply."""
    operations = root["operations"]
    public_ids = {ref["global_id"] for ref in root["inputs"] + root["outputs"]}
    candidates = []
    for index, op in enumerate(operations):
        if op["type_type"] != "RepeatOp":
            continue
        repeat = op["type"]
        before, after = repeat["in"], repeat["out"]
        column, expanded = before["desc"], after["desc"]
        shape, target = column["shape"], expanded["shape"]
        if not (len(shape) == len(target) == 2 and shape[-1] == 1
                and target[0] == shape[0] and target[-1] > 1
                and repeat["repeat_dims"] == [1, target[-1]]):
            continue
        layout = column["layout"]["memory_desc"]
        if (column["local_shape"] != shape or expanded["local_shape"] != target
                or dict(expanded, shape=shape, local_shape=shape) != column
                or layout["data_type"] != "BFloat16" or layout["storage_type"] != "Device"
                or layout["tile_shape"] != {"y": 32, "x": 32}
                or layout["memory_config"] != {"tensor_memory_layout": "Interleaved", "buffer_type": "DRAM"}):
            continue
        original, copied = before["global_id"], after["global_id"]
        if original in public_ids or copied in public_ids or original == copied:
            continue
        input_uses = [(i, node) for i, node in enumerate(operations)
                      if any(ref["global_id"] == original for ref in refs(node["type"]))]
        if [node["type_type"] for _, node in input_uses] != ["EltwiseTernaryWhereOp", "RepeatOp", "DeallocateOp"]:
            continue
        (mask_index, mask), (_, producer), (_, input_free) = input_uses
        if (producer != op or mask["type"]["out"] != before
                or input_free["type"]["in"] != before or input_free["type"]["force"]):
            continue
        fills = {node["type"]["out"]["global_id"]: node["type"] for node in operations[:mask_index]
                 if node["type_type"] == "FullOp" and node["type"]["fill_value_type"] == "FP"}
        values = []
        for ref in (mask["type"]["second"], mask["type"]["third"]):
            fill = fills.get(ref["global_id"])
            if fill is not None and fill["out"] == ref and ref["desc"]["shape"] == [1, 1]:
                values.append(fill["fill_value"]["value"])
        if len(values) != 2 or sorted(values) != [0.0, 1.0]:
            continue
        output_uses = [(i, node) for i, node in enumerate(operations)
                       if any(ref["global_id"] == copied for ref in refs(node["type"]))]
        if [node["type_type"] for _, node in output_uses] != ["RepeatOp", "EltwiseBinaryOp", "DeallocateOp"]:
            continue
        (_, producer), (consumer_index, consumer), (free_index, free) = output_uses
        binary = consumer["type"]
        operands = (binary["lhs"], binary["rhs"])
        if (producer != op or binary["type"] != "Multiply" or binary["output_dtype"] != "BFloat16"
                or operands.count(after) != 1 or any(ref["desc"] != expanded for ref in (*operands, binary["out"]))
                or binary["out"]["global_id"] == copied or free["type"]["in"] != after or free["type"]["force"]):
            continue
        candidates.append(dict(repeat_index=index, binary_consumer=consumer_index,
            tensor_ids=[copied], changed_operations=[index, consumer_index, free_index],
            old_width=target[-1], original_shape=target, compact_shape=shape,
            original_BF16_mask_and_pointwise_operand_order_preserved=True))
    return candidates[0] if len(candidates) == 1 else None


def restore(program, *, source_root, directory, metadata_helper, cached_only=False):
    """Generate the original literal overlays without using a historical training image."""
    if not __debug__:
        raise RuntimeError("Original mask and broadcast proofs require Python assertions")
    if "direct_physical_boundaries" not in program or program["trace_replay"]:
        return None
    compact = original_module("prepare_compact_uniform_mask_5232")
    broadcast = original_module("prepare_singleton_repeat_broadcast_5244")
    from . import cached_uniform_loss_mask, inline_uniform_loss_mask
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    semantics = original_module('prepare_packed_window_candidate_663').semantics
    refs = original_module("pure_region_memory_schedule_5225").refs

    def signed(document):
        return signed_json(semantics(document))

    modules = list(program["modules"])
    changes, dependencies = [], []
    tools, inline_tool, cached_tool, mask_authority = None, None, None, None
    for members in _loss_modules(program):
        _, first = members[0]
        source = read(checked_reference(first["metadata"])["path"])
        inline_mask = None
        mask = singleton = cached_mask = None
        if cached_only:
            cached_mask = cached_uniform_loss_mask.prove(source)
            if cached_mask is None:
                continue
        else:
            try:
                mask = compact.prove(source)
                singleton = broadcast.prove(source)
            except AssertionError:
                mask = None
                singleton = _direct_mask_repeat(source["programs"][0], refs)
                if singleton is None:
                    continue
                inline_mask = inline_uniform_loss_mask.prove(source)
        if tools is None:
            dependencies = [metadata_helper, pin(Path(compact.__file__).resolve()),
                            pin(Path(broadcast.__file__).resolve())]
            tools = []
            for specification in _TOOLS:
                tool, proof = _tool(source_root, specification)
                tools.append(tool)
                dependencies.extend(proof)
                if specification == _TOOLS[0]:
                    mask_authority = proof
            directory.mkdir()
        output = directory / first["image"]["sha256"]
        output.mkdir()
        image, actual, mask_link = first["image"], source, None
        if mask is not None:
            # Use the original content-scoped cache identity for the compact mask.
            identity = dict(parent_image=first["image"], proof=mask,
                            policy="UNIFORM_CACHED_MASK_LAST_AXIS_COMPACTION_V1")
            mask["new_cache_hash"] = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            edit = {key: mask[key] for key in ("load_index", "private_index", "mask_global_id", "new_cache_hash")}
            image, actual, mask_link = _link(tools[0], first["image"], edit, "changed_main_operations",
                mask["changed_main_operations"], output / "uniform-mask", metadata_helper)
            expected = compact.expected_metadata(source, mask, mask["new_cache_hash"])
            if signed(actual) != signed(expected) or broadcast.prove(actual) != singleton:
                raise ValueError("Original mask overlay differs from the typed proof or broadcast frontier")
        if inline_mask is not None:
            if inline_tool is None:
                build, source_authority, _ = mask_authority
                inline_tool, tool_dependencies = inline_uniform_loss_mask.prepare_linker(
                    source_root=source_root, directory=directory / "inline-uniform-mask-tool",
                    original_build=build, original_source=source_authority, original_tool=tools[0])
                dependencies.extend(tool_dependencies)
            image, actual, mask_link = _link(inline_tool, image, inline_uniform_loss_mask.link_edit(inline_mask),
                "changed_main_operations", inline_mask["changed_main_operations"],
                output / "inline-uniform-mask", metadata_helper)
            expected = inline_uniform_loss_mask.expected_metadata(source, inline_mask)
            if signed_json(actual) != signed_json(expected) or _direct_mask_repeat(actual["programs"][0], refs) != singleton:
                raise ValueError("Original inline uniform mask overlay changed its typed compaction frontier")
        if cached_mask is not None:
            if cached_tool is None:
                build, source_authority, original_tool = mask_authority
                cached_tool, tool_dependencies = cached_uniform_loss_mask.prepare_linker(
                    directory=directory / "cached-uniform-mask-tool", original_build=build,
                    original_source=source_authority, original_tool=original_tool)
                dependencies.extend(tool_dependencies)
            edit = {key: cached_mask[key] for key in ("load_index", "private_index", "mask_global_id",
                                                     "new_cache_hash")}
            expected = compact.expected_metadata(actual, cached_mask, cached_mask["new_cache_hash"])
            image, actual, mask_link = _link(cached_tool, image, edit, "changed_main_operations",
                cached_mask["changed_main_operations"], output / "cached-uniform-mask", metadata_helper)
            if signed(actual) != signed(expected):
                raise ValueError("Cached loss predicate differs from its typed compaction proof")
        candidate, transformed, broadcast_link = image, actual, None
        if singleton is not None:
            edit = {key: singleton[key] for key in ("tensor_ids", "changed_operations", "old_width")}
            root = actual["programs"][0]
            edit.update(extra_inputs=[], extra_outputs=[], drop_ops=[],
                        preserve_output_ports=list(range(len(root["outputs"]))))
            candidate, transformed, broadcast_link = _link(tools[1], image, edit, "changed_operations",
                singleton["changed_operations"], output / "singleton-repeat", metadata_helper)
            expected = deepcopy(actual)
            for index in singleton["changed_operations"]:
                for value in refs(expected["programs"][0]["operations"][index]["type"]):
                    if value["global_id"] in singleton["tensor_ids"]:
                        value["desc"]["shape"][-1] = value["desc"]["local_shape"][-1] = 1
            expected["programs"][0]["operations"][singleton["repeat_index"]]["type"]["repeat_dims"][-1] = 1
            if signed(transformed) != signed(expected):
                raise ValueError("Original singleton broadcast differs from its typed proof")
        metadata = output / "METADATA.json"
        save(metadata, transformed)
        for index, row in members:
            if signed(read(checked_reference(row["metadata"])["path"])) != signed(source):
                raise ValueError("Identical loss image carries inconsistent compiled metadata")
            modules[index] = dict(row, image=dict(candidate, binary_id=row["image"]["binary_id"]),
                                  metadata=pin(metadata))
        changes.append(dict(original=first["image"], candidate=candidate, metadata=pin(metadata),
            binary_ids=[row["image"]["binary_id"] for _, row in members],
            uniform_mask=mask, inline_uniform_mask=inline_mask, cached_uniform_mask=cached_mask,
            singleton_repeat=singleton, mask_link=mask_link, broadcast_link=broadcast_link))
    if not changes:
        return None
    receipt = directory / "REVIEW.json"
    save(receipt, dict(contract=PASS_NAME, changes=changes, implementation_dependencies=dependencies,
        original_public_port_order_and_dtype_preserved=True, device_validation_pending=True))
    return dict(program, modules=modules), receipt


def restore_pointwise(program, *, compaction, source_root, directory, metadata_helper, isolated_runtime):
    """Reuse the original literal destination planner for compatible loss images."""
    from .original_head_loss_owner import FIELD, MULTIPLE_FIELD, recipes_for_program

    changes = [change for change in read(checked_reference(compaction)["path"])["changes"]
               if change["singleton_repeat"] is not None]
    if FIELD in program or MULTIPLE_FIELD in program:
        return None
    if len(changes) == 1 and changes[0]["uniform_mask"] is not None:
        return _restore_pointwise_image(program, changes[0], compaction=compaction,
            source_root=source_root, directory=directory, metadata_helper=metadata_helper)
    if (not isolated_runtime or not changes
            or any(change["uniform_mask"] is not None for change in changes)):
        return None

    from .original_pointwise_initializers import build_literal_pointwise_linker, plan_literal_pointwise

    planned = []
    for change in changes:
        document = read(checked_reference(change["metadata"])["path"])
        root = document["programs"][0]
        try:
            choices, recipe, proof = plan_literal_pointwise(root, source_root=source_root)
        except (AssertionError, ValueError):
            return None
        if not choices or change["singleton_repeat"]["binary_consumer"] not in dict(choices):
            return None
        planned.append((change, choices, recipe, proof))
    directory.mkdir()
    tool, dependencies = build_literal_pointwise_linker(source_root=source_root, directory=directory / "tool")
    result = program
    records, bindings = [], []
    for change, choices, recipe, proof in planned:
        row = directory / change["candidate"]["sha256"]
        selection = dict(tool=tool, dependencies=dependencies, choices=choices, recipe=recipe,
                         initializer_effects=proof)
        result, review = _restore_pointwise_image(result, change, compaction=compaction,
            source_root=source_root, directory=row, metadata_helper=metadata_helper,
            selection=selection)
        bindings.append(result.pop(FIELD))
        records.append(pin(review))
    result = dict(result, **{MULTIPLE_FIELD: bindings})
    recipes_for_program(result)
    receipt = directory / "REVIEW.json"
    dependencies = [item for row in records for item in read(row["path"])["implementation_dependencies"]]
    save(receipt, dict(contract=POINTWISE_PASS_NAME, linked_loss_images=records,
        implementation_dependencies=[*records, *dependencies],
        physical_runtime_verification_pending=True))
    return result, receipt


def _restore_pointwise_image(program, change, *, compaction, source_root, directory,
                             metadata_helper, selection=None):
    original = original_module("pointwise_owner_plan_5326")
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    from .original_head_loss_owner import CONTRACT, FIELD

    document = read(checked_reference(change["metadata"])["path"])
    root = document["programs"][0]
    if selection is None:
        try:
            choices = list(original.select(root))
            if not choices:
                return None
            recipe = original.lower(root, choices)
        except (AssertionError, ValueError):
            return None
        build_path = source_root / "modular-compiled-training-20261028-001/pointwise-owner-token-regions-5328/BUILD.json"
        identity = checked_reference(dict(path=str(build_path),
            sha256="97596cc7a1030988caadab64459eca3f7fe0b80ac638ca1ef3ee423ff02f9743"))
        build = read(identity["path"])
        if build["exit_code"] != 0:
            raise ValueError("Original pointwise linker build did not finish")
        tool = checked_reference(original_reference(build["tool"]))
        dependencies = [identity, tool, checked_reference(original_reference(build["source"]))]
    else:
        tool = checked_reference(selection["tool"])
        choices, recipe = selection["choices"], selection["recipe"]
        dependencies = [checked_reference(item) for item in selection["dependencies"]]
    source = checked_reference(change["candidate"])
    authority = pin(Path(__file__).with_name("resources") / "original-head-loss-owner.json")
    sdk_library = read(authority["path"])["sdk_library_sha256"]
    targets = sorted(change["binary_ids"])
    recipe["runtime_target_binary_ids"] = targets
    count = len(document["programs"])
    for action in recipe["actions"]:
        if action["kind"] == "literal":
            action["program"] = count + action["fragment"]
    directory.mkdir()
    path, target = directory / "RECIPE.json", directory / "head.ttnn"
    save(path, recipe)
    process = subprocess.run([tool["path"], source["path"], str(target), str(path)],
                             capture_output=True, text=True, timeout=90)
    (directory / "link.log").write_text(process.stdout + process.stderr)
    process.check_returncode()
    link = json.loads(process.stdout)
    if target.read_bytes()[link["source_payload_offset"]:] != Path(source["path"]).read_bytes():
        raise ValueError("Original pointwise linker changed the original loss payload")
    image = pin(target)
    metadata = _metadata(image, directory, metadata_helper)
    actual = read(metadata["path"])["programs"]
    if (signed_json(actual[:count]) != signed_json(document["programs"])
            or len(actual) != count + len(link["added"])):
        raise ValueError("Original pointwise linker changed root or private programs")
    for action in recipe["actions"]:
        if action["kind"] != "literal":
            continue
        fragment = actual[action["program"]]
        expected = [root["operations"][i] for i in action["operation_indices"]]
        if (signed_json(fragment["operations"]) != signed_json(expected)
                or fragment["inputs"] != [recipe["descriptors"][str(i)] for i in action["inputs"]]
                or fragment["outputs"] != [recipe["descriptors"][str(i)] for i in action["outputs"]]):
            raise ValueError("Original pointwise fragment differs from its operation or port proof")
    modules = []
    for row in program["modules"]:
        binary = row["image"]["binary_id"]
        if binary in targets:
            if row["image"] != dict(source, binary_id=binary) or row["metadata"] != change["metadata"]:
                raise ValueError("Pointwise targets differ from the fresh compacted loss image")
            row = dict(row, image=dict(image, binary_id=binary), metadata=metadata)
        modules.append(row)
    binding = dict(contract=CONTRACT, binary_id=targets[0], binary_ids=targets,
                   image=dict(image, binary_id=targets[0]), recipe=pin(path), sdk_library_sha256=sdk_library)
    result = dict(program, modules=modules, **{FIELD: binding})
    from .original_head_loss_owner import recipe_for_program

    recipe_for_program(result)
    receipt = directory / "REVIEW.json"
    save(receipt, dict(contract=POINTWISE_PASS_NAME, binding=binding, link=link, source=source, choices=choices,
        implementation_dependencies=[compaction, authority, *dependencies, metadata_helper,
                                     pin(Path(original.__file__).resolve())],
        literal_initializer_effects=None if selection is None else selection["initializer_effects"],
        original_root_and_fragment_bytes_preserved=True, physical_runtime_verification_pending=True))
    return result, receipt
