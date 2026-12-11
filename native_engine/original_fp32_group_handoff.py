"""Select the original tiled FP32 grouped reduction for the exact compiled tail."""

from json import loads as read_json
from pathlib import Path
import subprocess

from .optimization import checked_reference, pin, read, save, serialized_module_abi
from .original_optimizer_loader import original_reference


PASS_NAME = "original_exact_FP32_group_handoff"


def restore(program, *, source_root, directory, metadata_helper=None):
    if program["schema"] != "experimental_compact_training_program_variants_v3" or program["trace_replay"]:
        return None
    resource = pin(Path(__file__).parent / "resources/original-FP32-group-handoff.json")
    authority = read(resource["path"])
    used = {op["binary_id"] for block in program["blocks"].values()
            for op in block if op["kind"] == "submit"}
    is_direct = "direct_placement_scope" in program
    if is_direct:
        if metadata_helper is None:
            return None
        from .original_decoder_retention import signed_module_roles
        from .structural import module_documents

        headers = {}
        expected = authority["signed_direct_interface"]
        docs = module_documents(program)
        roles = signed_module_roles({binary: doc for binary, doc in docs.items() if binary in used},
                                    {"tail": expected}, headers)
        instances = {binary for binary, ordinal in roles["tail"]}
        matches = [(index, row) for index, row in enumerate(program["modules"])
                   if row["image"]["binary_id"] in instances]
    else:
        matches = [(index, row) for index, row in enumerate(program["modules"])
                   if row["image"]["binary_id"] in used
                   and row["image"]["sha256"] == authority["source_image_sha256"]]
    if not matches:
        return None
    if not is_direct and len(matches) != 1:
        raise ValueError("Ambiguous original grouped FP32 source module")
    audited = {
        name: checked_reference(original_reference(
            dict(authority[name], path=str(source_root / authority[name]["path"]))))
        for name in ("original_transform", "final_run_contract", "actual_device_result")
    }
    original_proof = read(audited["original_transform"]["path"])
    original_run = read(audited["actual_device_result"]["path"])
    change, = original_proof["changes"]
    if (not original_proof["original_FP32_group_FPU_reduce_and_BF16_cast_boundaries_preserved"]
            or not original_proof["all_non_target_module_operations_and_root_IO_preserved"]
            or not original_proof["all_external_instructions_state_optimizer_RNG_and_owners_unchanged"]
            or len(change["replacements"]) != 2
            or not all(row["all_non_target_ops_signed_exact"] for row in change["replacements"])
            or original_run["model_training_steps"] != 24 or not original_run["device_closed"]):
        raise ValueError("Original FP32 group handoff proof was incomplete")
    original, selected = (
        {key: checked_reference(original_reference(change[name][key])) for key in ("image", "metadata")}
        for name in ("original", "candidate")
    )
    dependencies = [resource, *audited.values()]
    for row in (original, selected):
        dependencies.extend(row.values())
    dependencies.extend(checked_reference(original_reference(dict(path=path, sha256=digest)))
                        for path, digest in original_proof["source_files"].items())
    previous_abi = serialized_module_abi(read(original["metadata"]["path"]))
    if previous_abi != serialized_module_abi(read(selected["metadata"]["path"])):
        raise ValueError("Original FP32 group handoff changed an external port")
    modules = list(program["modules"])
    if is_direct:
        directory.mkdir()
        dependencies.extend(headers.values())
        changes, current = _link_direct(matches, directory=directory, source_root=source_root,
                                        metadata_helper=metadata_helper, evidence=change)
        dependencies.extend(current)
        for index, replacement in changes:
            modules[index] = replacement
    else:
        (index, module), = matches
        if (module["image"]["sha256"] != original["image"]["sha256"]
                or serialized_module_abi(read(checked_reference(module["metadata"])["path"])) != previous_abi):
            return None
        dependencies.append(checked_reference(module["image"]))
        replacement = dict(module, image=dict(selected["image"], binary_id=module["image"]["binary_id"]),
                           metadata=selected["metadata"])
        modules[index] = replacement
        changes = [(index, replacement)]
        directory.mkdir()
    receipt = directory / "REVIEW.json"
    save(receipt, dict(contract="SOURCE_EXACT_ORIGINAL_TILED_FP32_GROUP_REDUCTIONS",
        original=matches[0][1], selected=changes[0][1], original_reduction_count=len(change["replacements"]),
        linked_instances=[row["image"]["binary_id"] for _, row in changes],
        implementation_dependencies=dependencies, all_external_ports_signed_exact=True,
        outer_ownership_and_schedules_unmodified=True, physical_and_numerical_validation_pending=True))
    return dict(program, modules=modules), receipt



def _link_direct(matches, *, directory, source_root, metadata_helper, evidence):
    """Use the original component linker on each current compatible payload."""
    from tt_finetune.native_compiler_metadata import extract

    from .original_decoder_retention import _same_signed_program

    linker = source_root / "modular-compiled-training-20261028-001/FP32-group-linker-4565/BUILD.json"
    tool = read(linker)
    dependencies = [pin(linker), checked_reference(metadata_helper)]
    for name in ("source", "helper", "schema", "header", "raw_clone"):
        tool[name] = checked_reference(original_reference(tool[name]))
        dependencies.append(tool[name])
    expected = read(checked_reference(original_reference(evidence["candidate"]["metadata"]))["path"])
    owners, images, changes = {}, {}, []
    for index, module in matches:
        raw = checked_reference(module["image"])
        key = raw["sha256"]
        dependencies.append(raw)
        dependencies.append(checked_reference(module["metadata"]))
        if key not in owners:
            stage = directory / str(len(owners))
            stage.mkdir()
            before = Path(raw["path"])
            for ordinal, original in enumerate(evidence["replacements"]):
                patch = checked_reference(original_reference(original["proof"]))
                replacement = {name: checked_reference(original_reference(original["component"][name]))
                               for name in ("image", "metadata", "actual_program",
                                            "component", "execution", "source_contract")}
                dependencies.extend(replacement.values())
                dependencies.append(patch)
                image = stage / f"reduce-{ordinal}.ttnn"
                command = [tool["helper"]["path"], tool["schema"]["path"], str(before),
                           replacement["image"]["path"], patch["path"], str(image)]
                process = subprocess.run(command, capture_output=True, text=True, timeout=60)
                image.with_suffix(".log").write_text(process.stdout + process.stderr)
                process.check_returncode()
                receipt = read_json(process.stdout)
                if (not receipt["all_original_bytes_preserved"]
                        or image.read_bytes()[receipt["original_payload_offset"]:] != before.read_bytes()):
                    raise ValueError("Original FP32 group linker changed numerical payload bytes")
                before = image
            owners[key] = pin(before)
            images[owners[key]["sha256"]] = owners[key]
        image = owners[key]
        changes.append((index, dict(image, binary_id=module["image"]["binary_id"])))
    request = directory / "METADATA_REQUEST.json"
    save(request, dict(helper=metadata_helper, output=str(directory/"metadata"), images=list(images.values())))
    extract(request)
    table = read(directory/"metadata/index.json")
    headers = {}
    for image in images.values():
        typed = checked_reference(table[image["sha256"]])
        if not _same_signed_program(read(typed["path"]), expected, headers):
            raise ValueError("Original direct FP32 group linker emitted different operations or ports")
        dependencies.extend((image, typed))
    return ([(index, dict(image=image, metadata=table[image["sha256"]])) for index, image in changes],
            [*{row["path"]: row for row in dependencies}.values(), *headers.values()])
