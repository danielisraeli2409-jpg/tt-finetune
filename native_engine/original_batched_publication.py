"""Bind the original BF16 compact publication Reader in its bounded scope."""

from .literal_reader_rewrite import rewrite_readers
from .optimization import checked_reference, pin, read, save

PROOF = "original_bounded_batched_publication"
OWNER = "original_bounded_batched_publication_v1"
CONTRACT = "ORIGINAL_BF16_BOUNDED_COMPACT_PUBLICATION_V1"


def _bounded_scope(program):
    schedule = program["device_schedule"]
    return (program.get("trace_replay") is False and schedule["mode"] == "bounded_resident_regions"
            and schedule.get("command_storage_policy") == "HOST_STAGED_SINGLE_REGION_COMMANDS")


def _transformer(identity):
    from .original_paged_reader_resources import source_module

    selector = source_module("batched_nll_compact_selector13532")
    if pin(selector.__file__)["sha256"] != checked_reference(identity)["sha256"]:
        raise ValueError("The original compact publication selector changed")
    return selector.transform


def prepare(program, *, directory, metadata_helper, metadata_profile=None):
    if not _bounded_scope(program):
        return program
    from .original_paged_reader_resources import checked, resources, tool_authority

    catalog, history = resources()
    accepted = dict(catalog["publication"])
    for key in ("word_component", "word_component_execution"):
        accepted[key] = checked(accepted[key])
    accepted["transformer"] = checked(catalog["sources"]["batched_nll_compact_selector13532"])
    accepted["transport_implementation"] = checked(catalog["sources"]["batched_nll_compact_pages13526"])
    accepted["tool_build"] = tool_authority(directory.with_name(directory.name + "-tools"))
    dependencies = [accepted[key] for key in (
        "transformer", "transport_implementation", "tool_build",
        "word_component", "word_component_execution")]
    component = read(accepted["word_component"]["path"])
    execution = read(accepted["word_component_execution"]["path"])
    if (not accepted["inverse_original_program_exact"]
            or not accepted["no_new_allocation_or_FP_math_or_reduction_change"]
            or component["status"] != "BATCHED_BF16_PUBLISH_COMPACT_PAGES_WORD_EXACT_COMPONENT"
            or execution["observed"]["exit_code"] != 0
            or execution["observed"]["safety_event"] is not None
            or execution["source_runtime_inputs_unchanged"] is not True
            or len(component["checks"]) != 5
            or not all(check["candidate_vs_original_differences"] == check["original_vs_expected_differences"] == 0
                       and check["prior_upload_changed_signed_words"] == check["chunk_upload_changed_signed_words"] == 0
                       and check["inputs_encoded_by_existing_raw_integer_fixture"] and not check["ATen_delta"]
                       for check in component["checks"])):
        raise ValueError("Original compact publication component evidence changed")
    dependencies.append(checked(catalog["sources"]["batched_nll_alias_selector13450"]))
    built = read(accepted["tool_build"]["path"])
    dependencies.extend(built[key] for key in ("packaged", "helper", "schema", "source",
                                               "raw_clone", "qualified_parent_raw_clone", "qualified_schema"))
    transform = _transformer(accepted["transformer"])
    selected, report = rewrite_readers(program, directory,
        tool_authority=accepted["tool_build"]["path"], metadata_helper=metadata_helper,
        transform=lambda source, operation, _: transform(source, operation["program"]),
        report_name="READER_TRANSPORT_PROOF.json", contract=CONTRACT, proof_key="original_reader_proof",
        metadata_profile=metadata_profile)
    if report is None:
        return program
    proof = pin(report)
    changes = read(report)["changes"]
    review = report.with_name("REVIEW.json")
    save(review, dict(archive=history, proof=proof, implementation_dependencies=dependencies,
                      transformer=accepted["transformer"]))
    authority = pin(review)
    variants = program.get("qualified_kernel_variants", [])
    new = [_variant(row, authority) for row in changes]
    if {row["binary_id"] for row in variants}.intersection(row["binary_id"] for row in new):
        raise ValueError("Original compact publication requires an unreplaced Reader")
    return dict(selected, **{PROOF: authority}, qualified_kernel_variants=[*variants, *new])


def _variant(change, authority):
    from tt_finetune.runtime.native_kernel_variants import RUNTIME_VARIANT_CONTRACT

    original, selected = change["original"], change["selected"]
    image = selected["image"]
    return dict(binary_id=image["binary_id"], selection_owner=OWNER, contract=RUNTIME_VARIANT_CONTRACT,
                resource_manifest=authority, source_image=original["image"], source_metadata=original["metadata"],
                selected_image={key: image[key] for key in ("path", "sha256")},
                selected_metadata=selected["metadata"])


def proof_dependencies(program):
    if not _bounded_scope(program):
        raise ValueError("Original compact publication requires its bounded scope")
    authority = checked_reference(program[PROOF])
    review = read(authority["path"])
    proof = read(checked_reference(review["proof"])["path"])
    expected = [_variant(change, authority) for change in proof["changes"]]
    actual = [row for row in program["qualified_kernel_variants"] if row.get("selection_owner") == OWNER]
    if (proof["contract"] != CONTRACT or proof["no_math_or_FIFO_change"] is not True
            or not expected or actual != expected):
        raise ValueError("Original compact publication variants are detached from their proof")
    items = [authority, review["archive"], review["proof"], proof["tool"], proof["metadata_helper"],
             *review["implementation_dependencies"]]
    result = {}
    for item in items:
        checked_reference(item)
        result[item["path"]] = item["sha256"]
    return result


def verify_variant(module, source, record):
    from .original_paged_reader_resources import source_module

    signed_json = source_module("prepare_generic_packed_window_701").signed_json
    semantics = source_module("prepare_packed_window_candidate_663").semantics

    authority = checked_reference(record["resource_manifest"])
    review = read(authority["path"])
    for item in review["implementation_dependencies"]:
        checked_reference(item)
    proof = read(checked_reference(review["proof"])["path"])
    change, = [row for row in proof["changes"] if row["selected"]["image"]["binary_id"] == record["binary_id"]]
    if (proof["contract"] != CONTRACT or record != _variant(change, authority)
            or module != change["selected"] or pin(source)["sha256"] != record["source_image"]["sha256"]
            or pin(module["image"]["path"]) != record["selected_image"]):
        raise ValueError("Original compact publication source or selected image changed")
    before = read(checked_reference(record["source_metadata"])["path"])
    after = read(checked_reference(record["selected_metadata"])["path"])
    transform = _transformer(review["transformer"])
    matches = []
    for body in before["programs"]:
        for op in body["operations"]:
            if op["type_type"] != "GenericOp":
                continue
            descriptor = op["type"]["program"]
            for kernel in descriptor["kernels"]:
                if kernel["source_type"] == "SOURCE_CODE" and kernel["config_type"] == "ReaderKernelConfig":
                    replacement = transform(kernel["source"], descriptor)
                    if replacement is not None:
                        matches.append((kernel, replacement))
    (kernel, (reader, observed)), = matches
    kernel["source"] = reader
    if (observed != change["original_reader_proof"]
            or signed_json(semantics(before)) != signed_json(semantics(after))):
        raise ValueError("Original compact publication changed a non-Reader field")
    return dict(continuity=CONTRACT, resource_manifest=authority, original_reader_transform_exact=True)

