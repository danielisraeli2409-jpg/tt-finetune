"""Bind the exact original head/loss image and its existing runtime recipe."""

import ctypes
from hashlib import file_digest
import json
import os
from pathlib import Path

from .optimization import checked_reference, pin, read, save, serialized_module_abi


PASS_NAME = "original_head_loss_pointwise_owners"
FIELD = "original_head_loss_owned_region"
MULTIPLE_FIELD = "original_head_loss_owned_regions"
CONTRACT = "SOURCE_EXACT_ORIGINAL_LITERAL_POINTWISE_OWNER_REGION_V1"


def restore(program, *, source_root, directory):
    if program["schema"] != "experimental_compact_training_program_variants_v3" or program["trace_replay"]:
        return None
    resource = pin(Path(__file__).parent / "resources/original-head-loss-owner.json")
    catalog = read(resource["path"])
    submitted = {op["binary_id"] for block in program["blocks"].values()
                 for op in block if op["kind"] == "submit" and op["program"] == 0}
    matches = [(i, row) for i, row in enumerate(program["modules"])
               if row["image"]["binary_id"] in submitted and row["image"]["sha256"] == catalog["source_sha256"]]
    if not matches:
        return None
    (index, module), = matches
    authorities = {
        name: checked_reference(dict(item, path=str(source_root / item["path"])))
        for name, item in catalog["authorities"].items()
    }
    compact = read(authorities["compaction"]["path"])
    broadcast = read(authorities["broadcast"]["path"])
    owned = read(authorities["owned"]["path"])
    observed = read(authorities["observed"]["path"])
    terminal = read(authorities["terminal"]["path"])
    launch = read(authorities["final_launch_contract"]["path"])
    before = compact["original"]
    selected = owned["replacement"]
    if (before["image"]["sha256"] != module["image"]["sha256"]
            or compact["candidate"] != broadcast["original"]
            or broadcast["candidate"] != owned["base_original_numerical_image"]
            or not compact["no_external_input_output_state_RNG_schedule_or_kernel_arithmetic_changes"]
            or not broadcast["no_external_input_output_state_RNG_schedule_or_kernel_arithmetic_changes"]
            or not owned["original_numerical_operation_tables_and_order_UNCHANGED"]
            or not owned["all_external_state_RNG_data_and_owner_completion_edges_UNCHANGED"]
            or not owned["internal_context_handles_dropped_at_source_retirement_boundaries"]
            or terminal["model_training_steps"] != 24 or not terminal["device_closed"]
            or terminal["literal_region_DPS_observation"] != authorities["observed"]
            or launch["inputs"]["experimental_generic_pointwise_and_precise_retirement"]["review"] != authorities["owned"]
            or observed["target_binary"] != selected["image"]["binary_id"]):
        raise ValueError("Original head/loss ownership authority changed")

    dependencies = [resource, *authorities.values()]
    for row in (module, before, compact["candidate"], broadcast["candidate"], owned["original"], selected):
        dependencies.extend(checked_reference(row[key]) for key in ("image", "metadata"))
    dependencies.extend(checked_reference(owned[key])
                        for key in ("recipe", "source_proof", "component", "component_execution", "build"))
    dependencies.extend(checked_reference(dict(path=path, sha256=digest))
                        for path, digest in owned["source_files"].items())
    source = read(before["metadata"]["path"])
    actual = read(module["metadata"]["path"])
    final = read(selected["metadata"]["path"])
    broadcast_doc = read(broadcast["candidate"]["metadata"]["path"])
    def signed_programs(rows):
        return json.dumps(rows, sort_keys=True, allow_nan=False)

    if (actual["schema_hash"] != source["schema_hash"]
            or signed_programs(actual["programs"]) != signed_programs(source["programs"])):
        return None
    binary_id = module["image"]["binary_id"]
    if any(op["program"] != 0 for block in program["blocks"].values()
           for op in block if op["kind"] == "submit" and op["binary_id"] == binary_id):
        return None
    external = sorted({0, *(row["program"] for row in program["layouts"] if row["binary_id"] == binary_id)})
    if any(source["programs"][i]["private"] for i in external):
        return None
    source_abi = serialized_module_abi(dict(source, programs=[source["programs"][i] for i in external]))
    final_abi = serialized_module_abi(dict(final, programs=[final["programs"][i] for i in external]))
    if (final_abi != source_abi
            or signed_programs(final["programs"][:len(broadcast_doc["programs"])])
            != signed_programs(broadcast_doc["programs"])):
        raise ValueError("Original head/loss regions changed the signed public ABI or original literal fragments")
    source_proof = read(owned["source_proof"]["path"])
    if (not source_proof["original_root_and_all_private_programs_and_payload_bytes_literal"]
            or not source_proof["extra_region_operations_literal_and_ports_match_source"]
            or source_proof["recipe"] != owned["recipe"] or source_proof["image"] != {
                key: value for key, value in selected["image"].items() if key != "binary_id"
            }):
        raise ValueError("Original literal regions are missing their source-byte proof")
    recipe = read(owned["recipe"]["path"])
    validate_recipe_observation(observed, recipe, selected["image"]["binary_id"])
    modules = list(program["modules"])
    replacement = dict(module, image=dict(selected["image"], binary_id=binary_id), metadata=selected["metadata"])
    modules[index] = replacement
    runtime_binding = dict(contract=CONTRACT, binary_id=binary_id, image=replacement["image"],
                           recipe=owned["recipe"], sdk_library_sha256=catalog["sdk_library_sha256"])
    directory.mkdir()
    receipt = directory / "REVIEW.json"
    save(receipt, dict(binding=runtime_binding, original=module, selected=replacement,
        implementation_dependencies=dependencies, outer_training_schedule_unchanged=True,
        device_verification_pending=True))
    return dict(program, modules=modules, **{FIELD: runtime_binding}), receipt


def recipe_for_program(program):
    binding = program.get(FIELD)
    if binding is None:
        return None
    images = [row["image"] for row in program["modules"] if row["image"]["binary_id"] == binding["binary_id"]]
    if binding["contract"] != CONTRACT or images != [binding["image"]]:
        raise ValueError("Original literal recipe is detached from the selected module")
    recipe_path = Path(binding["recipe"]["path"])
    if not recipe_path.is_absolute():
        raise ValueError("Original literal recipe requires an absolute artifact path")
    checked_reference(binding["recipe"])
    document = read(recipe_path)
    if (document["schema"] != "experimental_pointwise_output_with_owned_view_tokens_v4"
            or not document["all_original_operation_indices_exactly_once"]
            or not document["original_arithmetic_operand_order_and_reduction_nodes_UNCHANGED"]):
        raise ValueError("Original literal recipe lacks its operation and order proof")
    targets = document.get("runtime_target_binary_ids")
    if targets is not None:
        if (not isinstance(targets, list) or not targets
                or any(type(value) is not int or not 0 <= value < 2**64 for value in targets)
                or targets != sorted(set(targets)) or binding.get("binary_ids") != targets
                or binding["binary_id"] != targets[0]):
            raise ValueError("Original literal recipe target identities differ")
        target_set = set(targets)
        modules = [row["image"] for row in program["modules"] if row["image"]["binary_id"] in target_set]
        if (sorted(image["binary_id"] for image in modules) != targets
                or any(image != dict(binding["image"], binary_id=image["binary_id"]) for image in modules)):
            raise ValueError("Original literal recipe requires identical images for all targets")
        used = set()
        for events in program["blocks"].values():
            for event in events:
                if event["kind"] == "submit" and event["binary_id"] in target_set:
                    if event["program"] != 0:
                        raise ValueError("Original literal recipe requires the verified root program")
                    used.add(event["binary_id"])
        if used != target_set:
            raise ValueError("Original literal recipe has an unused target")
    elif "binary_ids" in binding:
        raise ValueError("Original literal recipe target list is missing")
    return binding, document


def recipes_for_program(program):
    """Bind each independently verified image to its own literal recipe."""
    if MULTIPLE_FIELD not in program:
        entry = recipe_for_program(program)
        return () if entry is None else (entry,)
    rows = program[MULTIPLE_FIELD]
    if FIELD in program or not isinstance(rows, list) or not rows:
        raise ValueError("Ambiguous original literal loss recipes")
    assigned = set()
    recipes = []
    for row in rows:
        binding, recipe = recipe_for_program(dict(program, **{FIELD: row}))
        targets = set(recipe.get("runtime_target_binary_ids", [binding["binary_id"]]))
        if assigned & targets:
            raise ValueError("Original literal recipe cannot share another image's target IDs")
        assigned.update(targets)
        recipes.append((binding, recipe))
    return tuple(sorted(recipes, key=lambda entry: entry[0]["binary_id"]))


def multiply_provider(recipes, *, recording_libraries=None):
    """Bind the original operation proof to the provider selected for this invocation."""
    from .stock_metadata_workspace import DEFERRED_CACHE_CONTRACTS, RESHAPE_CACHE_LIBRARIES
    from tt_finetune.runtime.native_portable_elf import sdk_pin

    key = "lib64/_ttnncpp.so"
    predecessor = RESHAPE_CACHE_LIBRARIES[key]
    if any(binding["sdk_library_sha256"] != predecessor for binding, _ in recipes):
        raise ValueError("Original literal head/loss requires the proven multiply predecessor")
    if recording_libraries is None:
        return sdk_pin(key, predecessor)
    # verify_group checked the three receipts, their shared dependencies and
    # their roles. Do not admit an individual library from a different group.
    if recording_libraries not in DEFERRED_CACHE_CONTRACTS:
        raise ValueError("Unqualified recording SDK for literal head/loss")
    return recording_libraries[key]


def configure_runtime(library, recipes, *, recording_libraries=None):
    if not recipes:
        return ()
    library.tt_explicit_output_host_probe.argtypes = []
    library.tt_explicit_output_host_probe.restype = ctypes.c_int
    library.tt_explicit_output_report.argtypes = []
    library.tt_explicit_output_report.restype = ctypes.c_char_p
    if library.tt_explicit_output_host_probe() != 0:
        raise RuntimeError(f"Original literal head/loss SDK preflight failed: {library.tt_explicit_output_report()}")
    sdk = json.loads(library.tt_explicit_output_report())
    with Path(sdk["multiply_dladdr_path"]).open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    expected = multiply_provider(recipes, recording_libraries=recording_libraries)
    if actual != expected:
        raise ValueError("Original literal head/loss resolved a different SDK multiply library")
    configure = library.tt_literal_regions_configure
    configure.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    configure.restype = ctypes.c_int
    library.tt_literal_regions_report.argtypes = []
    library.tt_literal_regions_report.restype = ctypes.c_char_p
    configured = []
    for binding, recipe in recipes:
        if configure(os.fsencode(binding["recipe"]["path"]), binding["binary_id"]) != 0:
            raise RuntimeError(f"Original literal head/loss configuration failed for binary {binding['binary_id']}")
        configured.append((binding, recipe, dict(recipe=binding["recipe"], sdk_library_sha256=actual)))
    return tuple(configured)


def validate_recipe_observation(observed, recipe, binary_id):
    calls = observed["calls"]
    expected_ops = [row["operation"] for row in recipe["actions"] if row["kind"] == "pointwise"]
    tokens = {row["owner_root"]: row["last_alias_operation"] for row in recipe["owner_tokens"]}
    rows = observed["operations"]
    events = observed["owner_tokens"]
    if (not observed["configured"] or observed["target_binary"] != binary_id or calls <= 0
            or len(rows) != calls * len(expected_ops) or len(events) != calls * 2 * len(tokens)
            or not any(row["owned_capture"] for row in rows)
            or not observed["no_HOST_reads_or_Finish_in_dispatcher"]
            or not observed["construction_only_execution_guard_is_inherited"]):
        raise ValueError("Original literal head/loss dispatch did not observe its complete recipe")
    targets = recipe.get("runtime_target_binary_ids")
    if targets is not None and (observed.get("target_binaries") != targets
                                or observed.get("observed_binaries") != targets):
        raise ValueError("Original literal head/loss did not execute its recipe at every bound target")
    for call in range(1, calls + 1):
        operations = [row for row in rows if row["call"] == call]
        owned = {row["owned_capture"] for row in operations}
        if [row["operation"] for row in operations] != expected_ops or len(owned) != 1:
            raise ValueError("Original literal head/loss operation order changed")
        for root, last in tokens.items():
            chain = [row for row in events if row["call"] == call and row["root"] == root]
            if (set(row["owned_capture"] for row in chain) != owned
                    or [row["event"] for row in chain] != ["created", "released"]
                    or chain[-1]["after_original_operation"] != last):
                raise ValueError("Original literal head/loss owner retired outside its source boundary")
    for row in rows:
        if (not row["same_physical_buffer"] or not row["root_inputs_and_other_live_values_disjoint"]
                or not row["fresh_runtime_wrapper"] or not row["original_operand_order_and_sdk_operation_preserved"]
                or (row["borrowed_destination"] and not row["explicit_owner_token_used"])
                or (row["owned_capture"] and row["source_allocation_generation"] <= row["module_entry_allocation_cursor"])):
            raise ValueError("Original literal head/loss physical destination proof failed")


def recipe_observation(library, literal):
    """Check dispatch, owner tokens and arithmetic order on every recording path."""
    observation = json.loads(library.tt_literal_regions_report())
    if len(literal) == 1:
        (binding, recipe, configuration), = literal
        validate_recipe_observation(observation, recipe, binding["binary_id"])
        return dict(configuration, actual=observation)
    else:
        observations = observation["recipe_results"]
        expected = [binding["binary_id"] for binding, _, _ in literal]
        if [entry["target_binary"] for entry in observations] != expected:
            raise ValueError("Original literal loss dispatcher did not report each bound image")
        for observed, (binding, recipe, _) in zip(observations, literal, strict=True):
            validate_recipe_observation(observed, recipe, binding["binary_id"])
        return dict(
            configurations=[configuration for _, _, configuration in literal], actual=observation)
