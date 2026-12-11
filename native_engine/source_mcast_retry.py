"""Isolated retry control for the measured Source/Resident Matmul divergence.

Selection is tied to the exact failed Submit and original image, with no
checkpoint routing. Hardware completion and signed state remain required.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .structural import pin


CONTROL_KEY = "diagnostic_source_mcast_control"


def requested_control():
    name = os.environ.get("TT_FINETUNE_DIAGNOSTIC_SOURCE_MCAST_CONTROL")
    return pin(Path(name).resolve(strict=True)) if name else None


def _load(item):
    if pin(item["path"]) != item:
        raise ValueError("Source Matmul diagnostic artifact changed")
    return json.loads(Path(item["path"]).read_text())


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _matmul_only(left, right, config):
    old = deepcopy(left)
    target = old["programs"][0]["operations"][0]
    if (target["type_type"] != "MatmulOp" or target["type"]["matmul_program_config_type"] != "NONE"
            or "matmul_program_config" in target["type"]):
        raise ValueError("Source Matmul control requires the exact implicit scheduler contract")
    target["type"].update(matmul_program_config_type="MatmulMultiCoreReuseMultiCastProgramConfig",
                          matmul_program_config=config)
    if _canonical(old) != _canonical(right):
        raise ValueError("Source Matmul control changed a field outside the selected schedule")


def prepare_control(program, event, control):
    """Replace one verified module while preserving all existing plan fields."""
    authority = _load(control)
    proof = _load(authority["schedule_proof"])
    measured = _load(authority["source_divergence"])
    image = proof["control_image"]
    source = measured["same_immutable_source_ttnn_image_sha256"]
    selected = [row for row in program["modules"] if row["image"]["binary_id"] == event["binary_id"]]
    if (len(selected) != 1 or event != measured["engine_event"] or source != selected[0]["image"]["sha256"]
            or source != proof["source_image"]["sha256"] or event["program"] != 0):
        raise ValueError("Source Matmul control does not match the current failed Submit")
    parent = selected[0]
    original = dict(parent["image"])
    original.pop("binary_id")
    for item in (original, image):
        if pin(item["path"]) != item:
            raise ValueError("Source Matmul image changed")
    sdk = _load(authority["sdk_metadata"])
    metadata = sdk[image["sha256"]]
    source_metadata = _load(parent["metadata"])
    if _canonical(source_metadata) != _canonical(_load(sdk[source])):
        raise ValueError("Source Matmul metadata is different from the current compiler metadata")
    config = proof["mcast_config"]
    _matmul_only(source_metadata, _load(metadata), config)

    schema = _load(proof["schema_and_tool"])
    for item in (schema["flatc"], schema["raw_BFBS"]):
        if pin(item["path"]) != item:
            raise ValueError("Source Matmul control needs the pinned SDK schema and compiler")
    # Independently review both literal images. SDK metadata alone omits
    # information such as embedded payloads and is insufficient here.
    raw = []
    with TemporaryDirectory(prefix="native-source-mcast-") as directory:
        for item in (original, image):
            subprocess.run(
                [schema["flatc"]["path"], "--json", "--strict-json", "--defaults-json",
                 "--size-prefixed", "-o", directory, schema["raw_BFBS"]["path"], "--", item["path"]],
                check=True, capture_output=True, timeout=30,
            )
            raw.append(json.loads((Path(directory) / (Path(item["path"]).stem + ".json")).read_text()))
    _matmul_only(*raw, config)
    variant = {**parent, "image": dict(binary_id=event["binary_id"], **image), "metadata": metadata}
    dependencies = (control, authority["schedule_proof"], authority["source_divergence"],
                    authority["sdk_metadata"], proof["schema_and_tool"], schema["flatc"], schema["raw_BFBS"],
                    original, image, parent["metadata"], sdk[source], metadata)
    result = {**program, CONTROL_KEY: control, "numerical_images_modified": True,
              "modules": [variant if row is parent else row for row in program["modules"]]}
    return (result,
            dict(control=control, original_module=parent, selected_module=variant, workspace_dependencies=dependencies,
                 original_payload_geometry_state_and_ownership_unchanged=True,
                 experimental_schedule_requires_actual_execution=True))
