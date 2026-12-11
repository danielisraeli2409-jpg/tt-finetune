"""Prove the original retention choices from the fresh compiler's typed interfaces."""

from .original_optimizer_loader import original_module

from copy import deepcopy
import json
from pathlib import Path
import subprocess

from .optimization import checked_reference, pin, read, save
from .original_decoder_retention import (
    _signed_operation, apply_direct_retention, certify_retained_prefix, discover_retained_calls,
    link_retained_variants, prove_retained_layout_inputs,
)


COMPONENTS = Path(__file__).parent / "resources/original-retention-components.json"


def represented_compiler_inputs(descriptor, geometry, *, projections_observed=True):
    """Screen the specialization, deferring projection effects until model inspection."""
    contract = read(COMPONENTS)["compiled_interface"]
    return (geometry == contract["geometry"]
            and all(descriptor[key] == value for key, value in contract["descriptor"].items()
                    if projections_observed or key != "biases"))


def _exact_documents(program, documents, reader):
    """Add serialized scalar words to copies used in the original effect proof."""
    reader = checked_reference(reader)
    by_image = {}
    result = {}
    for module in program["modules"]:
        image, metadata = module["image"], module["metadata"]
        binary = image["binary_id"]
        identity = image["sha256"], metadata["sha256"]
        if identity not in by_image:
            checked_reference(image)
            report = json.loads(subprocess.check_output([reader["path"], image["path"]],
                                                       timeout=60))
            document = deepcopy(documents[binary])
            for row in report["rows"]:
                operation = document["programs"][row["program"]]["operations"][row["operation"]]
                if operation["type_type"] != row["kind"]:
                    raise ValueError("Original scalar-bit reader differs from the compiled operation")
                operation["type"]["_exact_scalar_bits"] = {
                    key: value for key, value in row.items()
                    if key not in ("program", "operation", "kind", "output")
                }
            by_image[identity] = document
        result[binary] = by_image[identity]
    return result


def prepare_direct_retention_options(program, *, directory, tools, metadata_helper):
    """Prove and link original retention options on freshly compiled owners."""
    generic_key = original_module('decoder_retention_effects_4068').generic_key
    digest = original_module('modular_shared_value_analysis_002').digest
    stable = original_module('modular_shared_value_analysis_002').stable
    from .structural import module_documents

    if Path("/dev/tenstorrent").exists():
        raise RuntimeError("Retention linking requires the HOST compiler namespace")
    calibration = pin(COMPONENTS)
    contract = read(calibration["path"])
    if contract["schema"] != "ORIGINAL_SIGNED_DECODER_RETENTION_COMPONENTS_V1":
        raise ValueError("Unknown original retained component contract")
    documents, headers = module_documents(program), {}
    pairs = discover_retained_calls(program, documents, contract["contracts"], headers)
    if pairs is None:
        return None

    writers, visited = {}, set()
    for block, calls in pairs.items():
        for pair in calls:
            event = program["blocks"][block][pair["producer_event"]]
            root = documents[event["binary_id"]]["programs"][event["program"]]
            if id(root) in visited:
                continue
            visited.add(id(root))
            for operation in root["operations"]:
                if operation["type_type"] != "GenericOp":
                    continue
                signature = digest(stable(_signed_operation(operation, headers)))
                roles = contract["writer_signatures"].get(signature)
                if roles is not None and writers.setdefault(generic_key(operation), roles) != roles:
                    raise ValueError("Conflicting effects on an original retained component")
    scalar_reader, reader_build = map(checked_reference, tools["literal_numeric_attributes"])
    linker, linker_build = map(checked_reference, tools["decoder_retained_ports"])
    layouts, layout_proof = prove_retained_layout_inputs(
        program, pairs, documents=_exact_documents(program, documents, scalar_reader))
    certified = certify_retained_prefix(program, pairs, documents=documents,
        choices=contract["literal_cuts"], layouts=layouts, writers=writers)
    if certified is None:
        return None

    options, evidence = certified
    directory.mkdir()
    program_path = directory / "PROGRAM.json"
    proof_path = directory / "RETAINED_PROOF.json"
    save(program_path, program)
    dependencies = [calibration, scalar_reader, reader_build, linker, linker_build, pin(__file__),
                    *evidence["include_dependencies"], *headers.values()]
    if "original_guard" in layout_proof:
        dependencies.append(layout_proof["original_guard"])
    save(proof_path, dict(evidence, input=pin(program_path), original_layout_proof=layout_proof,
                         include_dependencies=dependencies))
    proof = pin(proof_path)
    variants, overlays = link_retained_variants(program, options, linker=linker, proof=proof,
        metadata_helper=metadata_helper, directory=directory / "overlays")
    return dict(pairs=pairs, options=options, variants=variants, proof=proof,
                overlays=overlays, measured_costs=contract["local_cost_means_ms"])


def prepare_calibration(program, *, tools, directory, metadata_helper):
    """Provide observed component witnesses without advancing a training update."""
    from .direct_retention_planning import calibration_selection

    component = prepare_direct_retention_options(program, directory=directory / "retention-components",
                                                tools=tools, metadata_helper=metadata_helper)
    if component is None:
        return program, None
    selected = calibration_selection(program, component)
    if selected is None:
        return program, None
    selection = directory / "RETENTION_CALIBRATION.json"
    save(selection, dict(choices=selected, proof=component["proof"],
        purpose="ORIGINAL_COMPILER_COMPONENT_ALLOCATION_OBSERVATION_BEFORE_FIRST_UPDATE"))
    candidate = apply_direct_retention(program, component["pairs"], component["options"],
        component["variants"], selected, proof=component["proof"], overlays=component["overlays"],
        selection=pin(selection), directory=directory / "allocation-observation-owners")
    manifest = directory / "RETENTION_COMPONENTS.json"
    save(manifest, component)
    return candidate, pin(manifest)
