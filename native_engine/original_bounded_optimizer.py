"""Reuse the original bounded AdamW module when the selected Source ABI matches."""

from pathlib import Path

from .optimization import checked_reference as _verify, pin, read, save, serialized_module_abi as _external_abi
from .original_optimizer_loader import original_reference


PASS_NAME = "original_bounded_AdamW_ranges"


def _executable_metadata(document):
    # Debug text and locations can differ between direct compilation and the
    # captured module. The optional raw-JSON pin is extraction provenance.
    # Keep every executable field, including kernel sources and literals.
    fields = {key: value for key, value in document.items() if key != "original_runtime_JSON"}
    fields.setdefault("nonfinite_literals_tagged_for_analysis_only", False)
    return dict(fields, programs=[dict(root, operations=[
        {key: value for key, value in operation.items() if key not in ("debug_info", "loc_info")}
        for operation in root["operations"]
    ]) for root in document["programs"]])


def restore(program, *, source_root, directory, match_executable=False):
    """Change only private workspace and original range programs in a signed module."""
    if program["schema"] != "experimental_compact_training_program_variants_v3" or program["trace_replay"]:
        return None
    catalog = pin(Path(__file__).parent / "resources/original-bounded-optimizer.json")
    configuration = read(catalog["path"])
    submitted = {op["binary_id"] for block in program["blocks"].values()
                 for op in block if op["kind"] == "submit"}
    candidates = [(index, module) for index, module in enumerate(program["modules"])
                  if module["image"]["binary_id"] in submitted
                  and (match_executable or module["image"]["sha256"] == configuration["source_image_sha256"])]
    if not candidates:
        return None

    authorities = {
        name: _verify(original_reference(dict(item, path=str(source_root / item["path"]))))
        for name, item in configuration["authorities"].items()
    }
    review = read(authorities["original_transform"]["path"])
    actual = read(authorities["device_result"]["path"])
    terminal = read(authorities["exact_terminal_owners"]["path"])
    if (not review["external_inputs_outputs_unchanged"]
            or not review["unchanged_original_owner_compute_and_CB_per_range"]
            or not review["no_HOST_dispatch_inside_training"]
            or review["private_workspace_reduction_bytes"] <= 0
            or actual["model_training_steps"] != 24 or not actual["device_closed"]
            or len(terminal["receipts"]) != 2 or terminal["complete_actual_physical_bytes"] <= 0):
        raise ValueError("Original AdamW range qualification is incomplete")
    original, replacement = (
        {key: _verify(original_reference(review[name][key])) for key in ("image", "metadata")}
        for name in ("original_module", "replacement")
    )
    if original["image"]["sha256"] != configuration["source_image_sha256"]:
        raise ValueError("Original bounded AdamW source identity differs")
    dependencies = [catalog, *authorities.values()]
    for module in (original, replacement):
        dependencies.extend(module.values())
    dependencies.extend(_verify(original_reference(review[key]))
                        for key in ("producer", "HOST_plan", "range_programs", "address_proof"))
    dependencies.extend(_verify(original_reference(item)) for item in terminal["receipts"])

    source = read(original["metadata"]["path"])
    if match_executable and "original_runtime_JSON" in source:
        dependencies.append(_verify(original_reference(source["original_runtime_JSON"])))
    source_abi = _external_abi(source)
    executable = _executable_metadata(source) if match_executable else None
    selected_abi = _external_abi(read(replacement["metadata"]["path"]))
    if source_abi != selected_abi:
        raise ValueError("Original bounded AdamW changed the signed module ABI")
    modules = list(program["modules"])
    selected = []
    for index, module in candidates:
        document = read(module["metadata"]["path"])
        if _external_abi(document) != source_abi:
            continue
        same_image = module["image"]["sha256"] == original["image"]["sha256"]
        if not same_image and (executable is None
                or document.get("nonfinite_literals_tagged_for_analysis_only", False)
                or _executable_metadata(document) != executable):
            continue
        dependencies.extend(_verify(module[key]) for key in ("image", "metadata"))
        binary_id = module["image"]["binary_id"]
        image = dict(replacement["image"], binary_id=binary_id)
        modules[index] = dict(module, image=image, metadata=replacement["metadata"])
        selection = dict(binary_id=binary_id, original=module["image"], selected=image)
        if match_executable:
            selection["source_match"] = "image_bytes" if same_image else "exact_executable_metadata"
        selected.append(selection)
    if not selected:
        return None
    directory.mkdir()
    receipt = directory / "REVIEW.json"
    save(receipt, dict(
        contract="SAME_SIGNED_SOURCE_ADAMW_MODULE_WITH_ORIGINAL_BOUNDED_PRIVATE_RANGES",
        modules=selected, external_ABI_exact=True, outer_ownership_and_schedules_unmodified=True,
        original_range_phase_count=review["phases_after"],
        private_scratch_bytes_before=review["private_workspace_before_bytes"],
        private_scratch_bytes_after=review["private_workspace_after_bytes"],
        implementation_dependencies=dependencies,
        current_device_qualification_pending=True,
    ))
    return dict(program, modules=modules), receipt
