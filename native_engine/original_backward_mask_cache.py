"""Select the original private backward-mask Reader on its typed owners."""

from .optimization import (
    OriginalOptimizationPipeline, checked_reference, pin, read, save, serialized_module_abi,
)


PASS_NAME = "original_private_backward_mask_cache"
BOUNDED_PROOF = "original_bounded_backward_mask_cache"
SELECTION_OWNER = "original_bounded_private_backward_mask_v1"


def _private_mask_pages(descriptor, compute):
    for index in (5, 23):
        matching = [cb for cb in descriptor["cbs"]
                    if any(fmt["buffer_index"] == index for fmt in cb["formats"])]
        expected = [dict(buffer_index=index, dtype="Float32", page_size=4096)]
        if (len(matching) != 1 or matching[0]["total_size"] != 4096
                or matching[0]["formats"] != expected
                or f"cb_reserve_back({index}," in compute
                or f"cb_push_back({index}," in compute):
            return False
    return True


def eligible_modules(program):
    if program.get("trace_replay") is not False or not program.get("experimental_attention_output_rows"):
        return {}
    from .original_paged_reader_resources import source_module

    cache_backward_mask_pages = source_module("attention_backward_mask_cache13726").cache_backward_mask_pages
    selected = {}
    for module in program["modules"]:
        metadata = read(checked_reference(module["metadata"])["path"])
        for body in metadata["programs"]:
            for operation in body["operations"]:
                if operation["type_type"] != "GenericOp":
                    continue
                operation = operation["type"]
                descriptor = operation["program"]
                kernels = descriptor["kernels"]
                ports = len(operation["io_tensors"])
                if (len(kernels) != 3 or ports not in (7, 8, 9) or descriptor["semaphores"]
                        or "attention_output_tile_worker" not in kernels[0]["source"]):
                    continue
                if not _private_mask_pages(descriptor, kernels[1]["source"]):
                    return {}
                skeleton = dict(num_tensors=ports, num_pipe_sync_semaphores=0, kernels=[
                    dict(thread_type="compute" if kernel["config_type"] == "ComputeKernelConfig" else "noc",
                         cpp_source=kernel["source"]) for kernel in kernels])
                try:
                    _, proof = cache_backward_mask_pages(skeleton)
                except (AssertionError, ValueError):
                    return {}
                if proof["eligible"]:
                    bid = module["image"]["binary_id"]
                    if bid in selected:
                        return {}
                    selected[bid] = proof
    return selected


def restore(pipeline, program, binding):
    expected = eligible_modules(program)
    if not expected:
        return None
    output = pipeline.directory / "original-private-backward-mask-cache"
    pipeline.command("prepare_backward_mask_cache13732.py", "--binding", binding, "--output", output)
    proof_path = output / "BACKWARD_MASK_CACHE_PROOF.json"
    proof = read(proof_path)
    if (proof["original_program"] != read(binding)["program"]
            or not proof["all_non_module_plan_bytes_identical"] or not proof["module_inverse_exact"]):
        raise ValueError("Original backward mask changed its enclosing program")
    changes = {row["original"]["image"]["binary_id"]: row for row in proof["changes"]}
    if len(changes) != len(proof["changes"]) or changes.keys() != expected.keys():
        raise ValueError("Original backward mask binding differs from its private owner check")
    for bid, change in changes.items():
        before, after = [read(checked_reference(change[name]["metadata"])["path"])
                         for name in ("original", "candidate")]
        if (expected[bid] != change["geometry_proof"]
                or serialized_module_abi(before) != serialized_module_abi(after)):
            raise ValueError("Original backward mask changed its typed port contract")
    keys = ("producer", "transformer", "component", "component_execution", "HOST_proof",
            "qualified_parent_producer", "tool_build")
    authorities = [checked_reference(proof[key]) for key in keys]
    tool = read(proof["tool_build"]["path"])
    authorities.extend(checked_reference(tool[key]) for key in (
        "source", "helper", "raw_clone", "qualified_parent_raw_clone", "qualified_schema", "schema"))
    authorities.append(pin(pipeline.source_root / "prepare_query_job_schedule13673.py"))
    proof_identity = pin(proof_path)
    review = proof_path.with_name("REVIEW.json")
    save(review, dict(proof=proof_identity, implementation_dependencies=[proof_identity, *authorities],
        validated_private_ports=list(expected), exact_original_reader_only_transform=True,
        physical_and_full_step_timing_pending=True))
    prepared = read(checked_reference(proof["program"])["path"])
    return prepared, proof_path.with_name("RESULT.json"), review


def _bounded_scope(program):
    schedule = program["device_schedule"]
    private = program.get("experimental_private_L1_workspace", {})
    original_workspace = (program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
                          and private.get("contract") == "OBSERVED_REQUESTS_REAL_L1_ROOT_AND_SOURCE_CB_FRONTIER_V1")
    return (program.get("trace_replay") is False
            and schedule["mode"] == "bounded_resident_regions"
            and schedule.get("command_storage_policy") == "HOST_STAGED_SINGLE_REGION_COMMANDS"
            and ("experimental_adaptive_L1_workspace" in program or original_workspace))


def _restore_bounded_reader(program, *, directory, metadata_helper, metadata_profile):
    """Use the original private mask owner and raw inverse on the final typed plan."""
    from .literal_reader_rewrite import rewrite_readers
    from .original_paged_reader_resources import checked, resources, source_module, tool_authority

    expected = eligible_modules(program)
    if not expected:
        return None
    catalog, authority = resources()
    components = {name: checked(item) for name, item in catalog["backward_mask"].items()}
    report = read(components["component"]["path"])
    execution = read(components["execution"]["path"])
    if (execution["observed"]["exit_code"] != 0 or not execution["source_runtime_inputs_unchanged"]
            or execution["observed"]["safety_event"] is not None
            or len(report["actual_scheduled_images"]) != 3 or len(report["actual_original_images"]) != 3
            or report["ATen_delta"] or not all(row["finite"] and row["signed_word_differences"] == 0
                                               for row in report["checks"].values())):
        raise ValueError("Original backward mask lost its exact component evidence")
    name = "attention_backward_mask_cache13726"
    transform = source_module(name).cache_backward_mask_pages

    def reader(source, operation, _):
        descriptor = operation["program"]
        kernels, ports = descriptor["kernels"], len(operation["io_tensors"])
        if (len(kernels) != 3 or ports not in (7, 8, 9) or descriptor["semaphores"]
                or source != kernels[0]["source"] or "attention_output_tile_worker" not in source):
            return None
        if not _private_mask_pages(descriptor, kernels[1]["source"]):
            raise ValueError("Original backward mask no longer owns its private pages")
        skeleton = dict(num_tensors=ports, num_pipe_sync_semaphores=0, kernels=[
            dict(thread_type="compute" if kernel["config_type"] == "ComputeKernelConfig" else "noc",
                 cpp_source=kernel["source"]) for kernel in kernels])
        replacement, proof = transform(skeleton)
        if not proof["eligible"]:
            return None
        if replacement["kernels"][1:] != skeleton["kernels"][1:]:
            raise ValueError("Original backward mask modified a non-Reader kernel")
        return replacement["kernels"][0]["cpp_source"], proof

    directory.mkdir()
    tool = tool_authority(directory / "tools")
    selected, receipt = rewrite_readers(program, directory / "literal-link", tool_authority=tool["path"],
        metadata_helper=metadata_helper, metadata_profile=metadata_profile, transform=reader,
        report_name="READER-inverse.json", contract=PASS_NAME, proof_key="geometry_proof",
        require_raw_reader_inverse=True)
    if receipt is None:
        raise ValueError("Original backward mask no longer selects its current Readers")
    changes = read(receipt)["changes"]
    for change in changes:
        change["candidate"] = change.pop("selected")
    if {change["original"]["image"]["binary_id"]: change["geometry_proof"] for change in changes} != expected:
        raise ValueError("Original backward mask did not reproduce its typed cohort")
    if dict(selected, modules=program["modules"], numerical_images_modified=program["numerical_images_modified"]) != program:
        raise ValueError("Original backward mask changed the enclosing plan")
    parent, output = directory / "INPUT.json", directory / "PROGRAM.json"
    save(parent, program)
    save(output, selected)
    proof = directory / "BACKWARD_MASK_CACHE_PROOF.json"
    save(proof, dict(original_program=pin(parent), program=pin(output), changes=changes,
                     all_non_module_plan_bytes_identical=True, module_inverse_exact=True))
    built = read(tool["path"])
    dependencies = [authority, tool, pin(receipt), metadata_helper, checked(catalog["sources"][name]),
                    *components.values(), *(built[key] for key in ("source", "helper", "packaged", "schema",
                    "raw_clone", "qualified_parent_raw_clone", "qualified_schema"))]
    review = directory / "REVIEW.json"
    save(review, dict(proof=pin(proof), implementation_dependencies=dependencies,
                      validated_private_ports=[row["original"]["image"]["binary_id"] for row in changes],
                      exact_original_reader_only_transform=True,
                      physical_and_full_step_timing_pending=True))
    return selected, review


def prepare_bounded(program, *, directory, metadata_helper, metadata_profile=None):
    """Restore the original Reader pass after the paged scope is selected."""
    if (not _bounded_scope(program) or not program.get("experimental_attention_output_rows")):
        return program
    if "experimental_adaptive_L1_workspace" not in program:
        raise ValueError("Original bounded mask preparation must precede final L1 placement")
    result = _restore_bounded_reader(program, directory=directory, metadata_helper=metadata_helper,
                                     metadata_profile=metadata_profile)
    if result is None:
        return program
    selected, review = result
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    prior = program["experimental_adaptive_L1_workspace"]
    l1 = prepare_l1_policy(selected, directory)
    for name in ("contract", "CB_frontier_terms", "require_zero_L1_SMALL_requests"):
        if l1[name] != prior[name]:
            raise ValueError("Original mask Reader changed the private L1 resource contract")
    selected["experimental_adaptive_L1_workspace"] = {**prior, **l1}
    selected["numerical_images_modified"] = True
    authority = pin(review)
    selected[BOUNDED_PROOF] = authority
    proof = read(read(review)["proof"]["path"])
    previous = program.get("qualified_kernel_variants", [])
    new = [_variant_record(row, authority) for row in proof["changes"]]
    if {row["binary_id"] for row in previous}.intersection(row["binary_id"] for row in new):
        raise ValueError("Original bounded mask requires its unreplaced parent Reader")
    selected["qualified_kernel_variants"] = [*previous, *new]
    return selected


def _checked_proof(authority):
    review_identity = checked_reference(authority)
    review = read(review_identity["path"])
    if review["exact_original_reader_only_transform"] is not True:
        raise ValueError("Original bounded mask proof has no certified Reader transform")
    proof_identity = checked_reference(review["proof"])
    proof = read(proof_identity["path"])
    if not proof["all_non_module_plan_bytes_identical"] or not proof["module_inverse_exact"]:
        raise ValueError("Original mask Reader changed its enclosing program")
    identifiers = [row["original"]["image"]["binary_id"] for row in proof["changes"]]
    if identifiers != review["validated_private_ports"] or len(set(identifiers)) != len(identifiers):
        raise ValueError("Original mask Reader proof changed its exact modules")
    return review_identity, proof_identity, review, proof


def _variant_record(change, identity):
    from tt_finetune.runtime.native_kernel_variants import RUNTIME_VARIANT_CONTRACT

    original, candidate = change["original"], change["candidate"]
    binary = original["image"]["binary_id"]
    if candidate["image"]["binary_id"] != binary:
        raise ValueError("Original mask Reader changed its source binary ID")
    return dict(binary_id=binary, selection_owner=SELECTION_OWNER, contract=RUNTIME_VARIANT_CONTRACT,
                resource_manifest=identity, source_image=original["image"], source_metadata=original["metadata"],
                selected_image={key: candidate["image"][key] for key in ("path", "sha256")},
                selected_metadata=candidate["metadata"])


def proof_dependencies(program):
    if not _bounded_scope(program):
        raise ValueError("Original mask Reader lost its bounded command scope")
    review_identity, proof_identity, review, proof = _checked_proof(program[BOUNDED_PROOF])
    identities = [review_identity, proof_identity, proof["original_program"], proof["program"],
                  *review["implementation_dependencies"]]
    for row in proof["changes"]:
        for key in ("original", "candidate"):
            identities.extend(row[key][field] for field in ("image", "metadata"))
        identities.extend(row[key] for key in (
            "reader_before", "reader_after", "inverse_image", "canonical_original_image"))
    result = {}
    for item in identities:
        checked_reference(item)
        result[item["path"]] = item["sha256"]
    original = read(proof["original_program"]["path"])
    selected = read(proof["program"]["path"])
    actual_variants = [row for row in program["qualified_kernel_variants"]
                       if row.get("selection_owner") == SELECTION_OWNER]
    if (program["device_schedule"] != original["device_schedule"]
            or program["modules"] != selected["modules"]
            or actual_variants != [_variant_record(row, review_identity) for row in proof["changes"]]):
        raise ValueError("Original mask Reader changed its selected modules or schedule")
    return result


def verify_variant(module, source, record):
    """Use the original raw inverse after any physical retry has been checked."""
    identity, _, _, proof = _checked_proof(record["resource_manifest"])
    change, = [row for row in proof["changes"]
               if row["original"]["image"]["binary_id"] == record["binary_id"]]
    expected = _variant_record(change, identity)
    if (record != expected or module != change["candidate"]
            or pin(source)["sha256"] != expected["source_image"]["sha256"]):
        raise ValueError("Original mask Reader failed the exact source image check")
    inverse = checked_reference(change["inverse_image"])
    canonical = checked_reference(change["canonical_original_image"])
    if inverse["sha256"] != canonical["sha256"] or change["all_non_reader_fields_raw_bit_exact"] is not True:
        raise ValueError("Original mask Reader failed the raw inverse check")
    before, after = [read(checked_reference(change[key]["metadata"])["path"])
                    for key in ("original", "candidate")]
    if serialized_module_abi(before) != serialized_module_abi(after):
        raise ValueError("Original mask Reader changed input or output owners")
    return dict(continuity=PASS_NAME, resource_manifest=identity, raw_inverse_exact=True)
