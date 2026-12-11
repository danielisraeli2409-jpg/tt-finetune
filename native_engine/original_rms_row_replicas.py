"""Bind the existing RMS tail-replica linker to fresh Full Resident plans."""

from .original_optimizer_loader import original_module

from copy import deepcopy
from inspect import getfile
import json
from pathlib import Path

from .structural import pin, read


PROOF = "direct_original_RMS_row_replica_proof"
POLICY = "experimental_source_exact_RMS_row_replicas"
CONTRACT = "DIRECT_ORIGINAL_RMS_ROW_REPLICA_COMPOSITION_V1"


def prepare(program, *, directory, metadata_helper):
    """Select the original schedule for an ordinary finite Direct placement."""
    if ("direct_placement_scope" not in program or "source" in program
            or program["device_schedule"]["mode"] != "full_step_resident"
            or any(key in program for key in ("terminal_evaluation", "evaluation_schedule",
                                               "checkpoint_schedule"))):
        return program
    original = original_module('prepare_rms_backward_row_replicas11887')
    from .optimization import OriginalOptimizationPipeline

    pipeline = OriginalOptimizationPipeline(source_root=Path(getfile(original)).resolve().parent,
        directory=directory, metadata_helper=metadata_helper)
    output = pipeline.restore_original_rms_row_replicas(program)
    if output is None:
        return program
    replacement = read(output / "PROGRAM.json")
    replacement[PROOF] = pin(output / "ROW_REPLICA_REVIEW.json")
    replacement["numerical_images_modified"] = True
    verify(replacement)
    return replacement


def verify(program, *, dependencies=None):
    """Verify the original rewriter and project only its certified changes."""
    original = original_module('prepare_rms_backward_row_replicas11887')
    from .optimization import checked_reference
    from tt_finetune.runtime.native_kernel_variants import _verify_interface

    def seal(identity):
        identity = {key: value for key, value in identity.items() if key != "binary_id"}
        artifact = checked_reference(identity)
        if dependencies is not None:
            dependencies[artifact["path"]] = artifact["sha256"]
        return Path(artifact["path"])

    record = read(seal(program[PROOF]))
    before = read(seal(record["parent_program"]))
    candidate = read(seal(record["candidate_program"]))
    binding = read(seal(record["parent"]))
    if (binding["program"] != record["parent_program"]
            or seal(record["producer"]) != Path(getfile(original)).resolve()
            or record["inverse_all_nonschedule_fields_exact"] is not True
            or record["no_model_name_or_new_numerical_expression"] is not True
            or record["status"] != "HOST_ORDERED_REDUCTION_AND_DISJOINT_TAIL_PROOF;HARDWARE_AND_NUMERICAL_PENDING"):
        raise ValueError("Direct RMS row replica lacks the original verified linker")
    schema = read(seal(record["schema_binding"]))
    for key in ("flatc", "raw_BFBS", "runtime"):
        seal(schema[key])
    seal(read(seal(record["metadata_tool"]))["helper"])
    seal(record["grid_helper"])
    base = {row["image"]["binary_id"]: row for row in before["modules"]}
    changes = {row["before"]["image"]["binary_id"]: row for row in record["changes"]}
    if not changes or len(changes) != len(record["changes"]) or not changes.keys() <= base.keys():
        raise ValueError("Direct RMS replicas changed the module roster")
    def exact_programs(value):
        return json.dumps(value["programs"], sort_keys=True, allow_nan=False)

    expected = []
    targets = {}
    for binary, module in base.items():
        if binary not in changes:
            expected.append(module)
            continue
        change = changes[binary]
        output = change["after"]
        if change["before"] != module or output["image"]["binary_id"] != binary:
            raise ValueError("Direct RMS replicas changed a compiled module identity")
        seal(module["image"])
        seal(output["image"])
        source = read(seal(module["metadata"]))
        new = read(seal(output["metadata"]))
        _verify_interface(source, new)
        projected = deepcopy(source)
        ports = {}
        for site in change["program_proofs"]:
            idx, op_idx = site["program"], site["operation"]
            current = projected["programs"][idx]
            operation = current["operations"][op_idx]
            objects = operation["type"]
            if (operation["type_type"] != "GenericOp"
                    or original.transform(objects["program"]) != site["proof"]):
                raise ValueError("Direct RMS replicas changed the literal ownership proof")
            tensors = objects["io_tensors"]
            if len(tensors) != 6:
                raise ValueError("Direct RMS replicas changed their tensor roster")
            indices = [i for i, item in enumerate(current["inputs"])
                       if item["global_id"] == tensors[5]["global_id"]]
            if len(indices) != 1:
                raise ValueError("Direct RMS replicas have no unique terminal input")
            ports.setdefault(str(idx), set()).add(indices[0])
        if exact_programs(new) != exact_programs(projected):
            raise ValueError("Direct RMS replicas changed more than the certified kernel schedule")
        targets[str(binary)] = {key: sorted(indices) for key, indices in ports.items()}
        expected.append(output)
    policy = candidate[POLICY]
    undo = {key: value for key, value in candidate.items()
            if key not in ("original_numerical_payloads_modified", POLICY)}
    undo["modules"] = before["modules"]
    if "original_numerical_payloads_modified" in before:
        undo["original_numerical_payloads_modified"] = before["original_numerical_payloads_modified"]
    if (candidate["modules"] != expected or program["modules"] != expected or undo != before
            or policy["contract"] != original.CONTRACT or policy["target_input_ports"] != targets
            or program[POLICY] != policy or program["original_numerical_payloads_modified"] is not True
            or program["numerical_images_modified"] is not True):
        raise ValueError("Direct RMS replica program does not match its complete original projection")
    for key in ("blocks", "layouts", "initializers", "ports", "variant_schedule",
                "completion_keep_cells", "direct_placement_scope"):
        if program[key] != before[key]:
            raise ValueError("Direct RMS replicas changed the selected schedule and placement")
    result = dict(program, modules=before["modules"], numerical_images_modified=before["numerical_images_modified"])
    result.pop(PROOF)
    result.pop(POLICY)
    if "original_numerical_payloads_modified" in before:
        result["original_numerical_payloads_modified"] = before["original_numerical_payloads_modified"]
    else:
        result.pop("original_numerical_payloads_modified")
    return result
