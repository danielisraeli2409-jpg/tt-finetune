"""Validate original stochastic image overlays after phased packed linking."""

MASK_PASS = "original_word_qualified_SFPU_attention_masks"
RNG_PASS = "original_paired_and_SFPU_threefry"
READER_PASS = "exact_attention_rng_row_indices"
LOSS_READER_PASS = "original_balanced_head_loss_page_transport"
ROW_ASSEMBLY_PASS = "balanced_fp32_row_assembly"
ROW_ASSEMBLY_CONTRACT = "ORIGINAL_FP32_ROW_ASSEMBLY_BALANCED_PAGES_V1"
PASS_ORDER = (LOSS_READER_PASS, MASK_PASS, RNG_PASS, READER_PASS, ROW_ASSEMBLY_PASS)
BINDING_FIELDS = ("first_bindings", "steady_bindings", "final_bindings")


def phased_backward_dependencies(program, reference):
    """Check that phased overlays preserve the original private backward calls."""
    from .optimization import checked_reference, read

    identities = [checked_reference(reference)]

    def checked_field(document, field):
        identity = checked_reference(document[field])
        identities.append(identity)
        return read(identity["path"])

    isolation = read(identities[0]["path"])
    binding = checked_field(isolation, "parent")
    linked = checked_field(binding, "gradient_reuse_lowering")
    candidate = checked_field(isolation, "candidate_program")
    proof = checked_field(linked, "HOST_proof")
    guarded = candidate["experimental_shared_backward_reuse"]
    positive, negative = proof["positive"], proof["negative"]
    if (isolation["status"] != "HOST_SOURCE_PROVEN_PRIVATE_COPIES;DEVICE_UNTESTED"
            or isolation["parent_program"] != binding["program"]
            or binding["program"] != linked["candidate_program"]
            or guarded["proof"] != linked["HOST_proof"]
            or guarded["exact_existing_value_and_generation"] is not True
            or guarded["no_new_allocator_alias_readonly_or_completion_permission"] is not True
            or linked["all_kept_operations_and_outputs_literal"] is not True
            or linked["no_new_math_precision_RNG_or_reference"] is not True
            or positive["all_intervening_writes_disjoint"] is not True
            or positive["three_evolving_cycles_checked"] is not True
            or negative["all_intervening_writes_disjoint"] is not False
            or negative["injected"] is not True or not negative["violations"]):
        raise ValueError("Phased backward reuse lacks the original isolated-import and writer proofs")
    if (program.get("experimental_shared_backward_reuse") != guarded
            or program["variant_schedule"] != candidate["variant_schedule"]
            or program["direct_phased_input_completion"] != candidate["direct_phased_input_completion"]):
        return None
    protected = {int(key) for key in linked["changed_modules"]}
    if not protected or protected != {int(key) for key in linked["patches"]}:
        raise ValueError("Original backward link did not preserve its changed module identities")

    def bindings(plan):
        modules = {row["image"]["binary_id"]: row for row in plan["modules"]}
        if protected - modules.keys() or len(modules) != len(plan["modules"]):
            return None
        calls = {
            block: [(index, op) for index, op in enumerate(ops)
                    if op.get("binary_id") in protected]
            for block, ops in plan["blocks"].items()
        }
        return {key: modules[key] for key in protected}, calls

    expected = bindings(candidate)
    return identities if expected is not None and bindings(program) == expected else None


WINDOW_FIELDS = ("original_compiled_threefry_inputs", "input_window_variants",
                 "body_input_window_variant", "gradient_accumulation_steps", "source_phase_label_contract")


def ordered_stochastic_window(program):
    """A Direct window supplies key tiles per frame, without periodic seed advances."""
    from tt_finetune.runtime.native_threefry_inputs import DIRECT_CONTRACT

    return ("direct_placement_scope" in program and "input_window_variants" in program
            and "direct_phased_input_completion" not in program
            and program.get("original_compiled_threefry_inputs", {}).get("contract") == DIRECT_CONTRACT)


def verify_window_keys(program):
    from tt_finetune.runtime.native_threefry_inputs import direct_threefry_inputs
    from tt_finetune.runtime.native_update_contract import microbatch_role, split_microbatch_role
    from .planning import verify_direct_placement

    phases = program["direct_physical_boundaries"]["phase_partitions"]
    verify_direct_placement(program, phases, {name: program["blocks"][name] for name in phases})
    keys = program["original_compiled_threefry_inputs"]
    if keys != direct_threefry_inputs(keys["identity"], keys["port_sites"], program["geometry"]):
        raise ValueError("Window changed the compiler's observed ThreeFry input contract")
    for window in program["input_window_variants"]:
        actual = [p for p in window["ports"] if split_microbatch_role(p["role"])[1].startswith("threefry_state_")]
        expected = [microbatch_role(i, f"threefry_state_{site:06d}")
                    for i in range(len(window["microbatch_geometries"]))
                    for site in range(len(keys["port_sites"]))]
        if ([p["role"] for p in actual] != expected
                or any((p["data_type_enum"], p["itemsize"], tuple(p["shape"]), tuple(p["stride"]), p["bytes"])
                       != (12, 4, (32, 32), (32, 1), 4096) for p in actual)):
            raise ValueError("Window changed the ordered ThreeFry key tiles")


def phased_standalone_modules(program, packed_ids):
    """Keep compiler-pinned seed and startup images with their existing owner."""
    protected = set(packed_ids)
    if ordered_stochastic_window(program):
        verify_window_keys(program)
        # The key generators are outside the numerical program. Protect
        # packed transport, and leave exact kernel recognition to the linker.
        return [row for row in program["modules"] if row["image"]["binary_id"] not in protected]
    for body in program["direct_phased_input_completion"]["bodies"].values():
        protected.add(body["marker_binary_id"])
        protected.update(seed["binary_id"] for seed in body["seed_advances"])
    return [row for row in program["modules"] if row["image"]["binary_id"] not in protected]


def review_dependencies(name, reference):
    from .optimization import checked_reference, read

    review = read(checked_reference(reference)["path"])
    if name == LOSS_READER_PASS:
        if (review["pass_name"] != name
                or review["original_arithmetic_and_memory_owners_preserved"] is not True
                or not review["stages"]):
            raise ValueError("Phased loss Reader lacks the original exact transport proof")
        return [reference, *review["implementation_dependencies"],
                *(item for stage in review["stages"]
                  for item in literal_review_dependencies(stage, name))]
    if name == ROW_ASSEMBLY_PASS:
        return literal_review_dependencies(reference, ROW_ASSEMBLY_CONTRACT)
    if name == READER_PASS:
        if (review["contract"] != "EXACT_ALIGNED_ATTENTION_RNG_ROW_INDEX_V1"
                or review["no_math_or_FIFO_change"] is not True):
            raise ValueError("Original attention Reader lost its exact rewrite proof")
        return [reference, review["tool"], review["metadata_helper"]]
    contracts = {
        MASK_PASS: ("TILE_WORD_QUALIFIED_SFPU_KEEP_MASK_CANDIDATE;NO_MODEL_ACCEPTANCE",
                    "all_non_mask_training_state_RNG_schedule_and_host_input_contracts_unchanged"),
        RNG_PASS: ("GENERIC_WORD_QUALIFIED_SFPU_RNG_MODEL_CANDIDATE;NO_MODEL_ACCEPTANCE",
                   "all_non_rng_training_state_RNG_schedule_and_host_input_contracts_unchanged"),
    }
    status, preserved = contracts[name]
    if review["status"] != status or review[preserved] is not True:
        raise ValueError("Original stochastic linker changed the training contract")
    build = read(checked_reference(review["overlay_build"])["path"])
    return [reference, *(review[key] for key in ("parent_run", "parent_program", "candidate_program",
                 "component_result", "component_execution", "source_generator", "producer", "overlay_build",
                 "qualified_reader_template")), *(build[key] for key in ("helper", "source", "header")),
            *(item for row in review["module_changes"] for item in (row["patch"], *row["source_files"]))]


def literal_review_dependencies(reference, contract):
    from .optimization import checked_reference, read

    review = read(checked_reference(reference)["path"])
    if (review["contract"] != contract or review["no_math_or_FIFO_change"] is not True
            or not review["changes"]):
        raise ValueError("Phased literal Reader lacks its original unchanged arithmetic proof")
    return [reference, review["tool"], review["metadata_helper"]]


def verify_phased_stochastic_modules(packed, program, selections, packed_ids):
    """Retain the packed transport images and verify the ordered Reader overlays."""
    from .optimization import checked_reference, read

    windowed = ordered_stochastic_window(program)
    if windowed:
        verify_window_keys(program)
        if any(packed[k] != program[k] for k in WINDOW_FIELDS):
            raise ValueError("Stochastic overlays changed the optimizer window")
    affected = [row for row in selections if row["pass_name"] in PASS_ORDER]
    names = [row["pass_name"] for row in affected]
    if names != [name for name in PASS_ORDER if name in names]:
        raise ValueError("Original stochastic attention stage order changed")
    modules = {module["image"]["binary_id"]: module for module in packed["modules"]}
    for selection in affected:
        name, receipt = selection["pass_name"], selection["result"]
        for identity in review_dependencies(name, receipt):
            checked_reference(identity)
        review = read(receipt["path"])
        eligible = set(modules)
        if name in (LOSS_READER_PASS, RNG_PASS, ROW_ASSEMBLY_PASS):
            eligible = {module["image"]["binary_id"] for module in
                        phased_standalone_modules(packed, packed_ids)}
        if name == LOSS_READER_PASS:
            batches = [
                [(row["original"], row["selected"]) for row in read(checked_reference(stage)["path"])["changes"]]
                for stage in review["stages"]
            ]
        elif name in (READER_PASS, ROW_ASSEMBLY_PASS):
            batches = [[(row["original"], row["selected"]) for row in review["changes"]]]
        else:
            changes = [(row["before"], row["after"]) for row in review["module_changes"]]
            batches = [changes]
            if sum(row["receipt"]["changed_Generic_programs"] for row in review["module_changes"]) != selection["generic_operations"]:
                raise ValueError("Original stochastic operation coverage changed")
            for field, module_key in (("parent_program", "before"), ("candidate_program", "after")):
                stage = read(checked_reference(review[field])["path"])
                if any(stage[key] != packed[key] for key in ("blocks", "layouts", "initializers",
                                                              "ports", "variant_schedule", "completion_keep_cells")):
                    raise ValueError("Original stochastic image overlay changed the packed schedule")
                if windowed and any(stage[k] != packed[k] for k in WINDOW_FIELDS):
                    raise ValueError("Stochastic image overlay changed the input window")
                registered = {module["image"]["binary_id"]: module for module in stage["modules"]}
                expected = {number: module for number, module in modules.items() if number in eligible}
                if module_key == "after":
                    expected.update((after["image"]["binary_id"], after) for _, after in changes)
                if registered != expected or len(registered) != len(stage["modules"]):
                    raise ValueError("Stochastic image overlay lost its verified module roster")
        for changes in batches:
            chosen = set()
            for old, new in changes:
                binary = old["image"]["binary_id"]
                if (binary in packed_ids or binary not in eligible or binary in chosen or modules.get(binary) != old
                        or new["image"]["binary_id"] != binary):
                    raise ValueError("Phased overlay overlaps an unrelated packed module")
                checked_reference(new["metadata"])
                checked_reference({key: value for key, value in new["image"].items() if key != "binary_id"})
                chosen.add(binary)
                modules[binary] = new
            if not chosen:
                raise ValueError("Selected phased overlay has no verified modules")
    expected_program_modules = [modules[module["image"]["binary_id"]] for module in packed["modules"]]
    return program["modules"] == expected_program_modules


def verified_packed_rng_windows(program, composition=None):
    """Get the unchanged original packed images that the RNG linker must protect."""
    from .optimization import checked_reference, packed_window_runtime_contract, read

    proof = program.get("original_packed_window_transport")
    if proof is not None:
        return {row["binary_id"] for row in proof["modules"]}
    if program.get("layout_transport_contract") != "ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1":
        return set()
    if composition is None:
        selection = checked_reference(program["original_optimization_composition"])
        composition = read(selection["path"])
    windows = [item["result"] for item in composition["selections"]
               if item["pass_name"] == "original_packed_window_before_layout"]
    if len(windows) != 1 or not any(item["pass_name"] == "original_shared_backward_value_reuse"
                                    for item in composition["selections"]):
        return set()
    review = read(checked_reference(windows[0])["path"])
    # Backward reuse can change module images. Apply the existing exact
    # window receipt only when this composition kept every window literal.
    images = {row["image"]["binary_id"]: row["image"] for row in program["modules"]}
    if any(images.get(row["binary_id"]) != dict(binary_id=row["binary_id"], **row["candidate"])
           for row in review["changed"]):
        return set()
    proof = packed_window_runtime_contract(program, review)
    return {row["binary_id"] for row in proof["modules"]}


def restore_normalized_rng(program, *, source_root, directory, profile):
    """Apply the original SFPU overlay to the verified packed private-input ABI."""
    import os
    from pathlib import Path

    from .launch import sdk_library_directories
    from .optimization import OriginalOptimizationPipeline, pin, read
    from .sfpu_rng_selection import __file__ as selector, recognize

    used = {op["binary_id"] for block in program["blocks"].values()
            for op in block if op["kind"] == "submit"}
    eligible = [row for row in program["modules"] if row["image"]["binary_id"] in used
                and any(recognize(op) is not None for root in read(row["metadata"]["path"])["programs"]
                        for op in root["operations"])]
    if not eligible:
        return program, None
    # Input normalization and packed-window ownership are already verified.
    # Link only the original typed RNG kernels that remain after both passes.
    environment = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(sdk_library_directories(profile)))
    pipeline = OriginalOptimizationPipeline(source_root=source_root, directory=directory, environment=environment)
    fields = {key: program.get(key, []) for key in BINDING_FIELDS}
    binding = pipeline._binding({**program, **fields, "modules": eligible}, "input")
    target = directory / "linked"
    pipeline.command(Path(selector).resolve(), "--run", binding, "--output", target)
    receipt = pin(target / "SFPU_RNG_REVIEW.json")
    result = read(receipt["path"])
    modified = {row["after"]["image"]["binary_id"]: row["after"] for row in result["module_changes"]}
    images = [modified.get(row["image"]["binary_id"], row) for row in program["modules"]]
    linked = read(result["candidate_program"]["path"])
    candidate = dict(program, modules=images, experimental_sfpu_rng_program=linked["experimental_sfpu_rng_program"])
    verify_normalized_rng(candidate, program, receipt)
    return candidate, receipt


def verify_normalized_rng(program, normalized, reference):
    """Verify the original linker and all ABI/owner boundaries before unwrapping it."""
    from tt_finetune.runtime.native_threefry_inputs import DIRECT_SINGLE_PHASE_CONTRACT

    from .normalization import DIRECT_PRIVATE_PREFIX
    from .optimization import checked_reference, pin, read
    from .sfpu_rng_selection import __file__ as selector, recognize

    if (DIRECT_PRIVATE_PREFIX not in normalized
            or normalized["module_ABI_extension"]["kind"] != "normalized_private_inputs"
            or normalized.get("original_compiled_threefry_inputs", {}).get("contract") != DIRECT_SINGLE_PHASE_CONTRACT
            or "experimental_sfpu_rng_program" in normalized):
        raise ValueError("Original standalone RNG overlay lost its packed private-input ABI")
    protected = verified_packed_rng_windows(normalized)
    if not protected:
        raise ValueError("Original standalone RNG overlay lost its verified packed windows")
    dependencies = [checked_reference(item) for item in review_dependencies(RNG_PASS, reference)]
    review = read(reference["path"])
    incoming = read(review["parent_program"]["path"])
    outgoing = read(review["candidate_program"]["path"])
    if (review["producer"] != pin(selector)
            or read(review["parent_run"]["path"])["program"] != review["parent_program"]):
        raise ValueError("Original RNG link did not use its verified ingress")
    for key in ("blocks", "layouts", "initializers", "ports", "variant_schedule", "completion_keep_cells"):
        if incoming[key] != normalized[key] or outgoing[key] != normalized[key]:
            raise ValueError("Original RNG link changed " + key)

    images = {row["image"]["binary_id"]: row for row in normalized["modules"]}
    # Recognition and byte-pinned HOST overlay receipts enforce the three-port
    # contract. Other numerical operations and both owner schedules remain literal.
    used = {op["binary_id"] for block in normalized["blocks"].values()
            for op in block if op["kind"] == "submit"}
    selected = set()
    before_modules, after_modules = [], []
    for row in review["module_changes"]:
        before, after, receipt = row["before"], row["after"], row["receipt"]
        binary = before["image"]["binary_id"]
        if (binary not in used or binary in selected or binary in protected
                or before != images[binary] or after["image"]["binary_id"] != binary
                or not receipt["all_kept_operations_literal"]
                or not receipt["all_original_IO_CT_RT_and_empty_vectors_preserved"]):
            raise ValueError("Original RNG link changed a packed or unrelated owner")
        old_metadata = before["metadata"]
        dependencies.append(checked_reference(old_metadata))
        operations = [op for root in read(old_metadata["path"])["programs"] for op in root["operations"]]
        if sum(recognize(op) is not None for op in operations) != receipt["changed_Generic_programs"]:
            raise ValueError("Original RNG link lost its exact recognized operation coverage")
        dependencies.extend(checked_reference(item) for item in (
            after["metadata"], {k: v for k, v in after["image"].items() if k != "binary_id"}))
        images[binary] = after
        selected.add(binary)
        before_modules.append(before)
        after_modules.append(after)
    if (not selected or incoming["modules"] != before_modules or outgoing["modules"] != after_modules
            or program["modules"] != list(images.values())
            or program["experimental_sfpu_rng_program"] != outgoing["experimental_sfpu_rng_program"]):
        raise ValueError("Original RNG link lost its complete executable module roster")
    restored = dict(program, modules=normalized["modules"])
    del restored["experimental_sfpu_rng_program"]
    return restored, tuple(dependencies)
