"""Apply the original last-axis uniform mask proof to a literal root producer."""

from copy import deepcopy
import json
from math import copysign
from pathlib import Path
import subprocess

from .bf16_loss_layout import DRAM, _physical
from .optimization import checked_reference, pin, read, save
from .original_pointwise_initializers import _LOOKUP, _finite_full, _id_references, loss_linker_build_command


_EFFECT_PROOF = "INLINE_UNIFORM_MASK_LAST_AXIS_COMPACTION_V1"
_ORIGINAL_PROOF_SHA = "294b358faaa0acb2c41e547c4685c4d141d06db3cbbffc7c80a193843deff7df"
_DERIVED_SHA = "e33fe5a9154d6c0bcfd065c779966f18cb6c834e73f9c394273b3f584b4d10ab"
_EDIT_KEYS = ("full_index", "pad_index", "full_free_index", "where_index", "mask_free_index",
              "full_global_id", "mask_global_id")


def prove(document):
    """Require the sole same-device producer and predicate-only uses of both masks."""
    root = document["programs"][0]
    operations = root["operations"]
    if root["private"] or not operations or operations[0]["type_type"] != "GetDeviceOp":
        return None
    device = operations[0]["type"]
    lookup = {key: value for key, value in device.items() if key != "out"}
    owner = device.get("out", {})
    device_id = owner.get("global_id")
    if (json.dumps(lookup, sort_keys=True) != json.dumps(_LOOKUP, sort_keys=True)
            or owner != {"global_id": device_id} or type(device_id) is not int or not 0 <= device_id < 2**32
            or any(op["type_type"] == "GetDeviceOp" for op in operations[1:])):
        return None

    fills = {}
    for index, entry in enumerate(operations[1:], start=1):
        if entry["type_type"] != "FullOp":
            break
        full = entry["type"]
        if (_finite_full(full, device_id) and full["dtype"] == "BFloat16"
                and full["fill_value_type"] == "FP" and full["fill_value"]["value"] == 1.0):
            fills[full["out"]["global_id"]] = index, full
    candidates = []
    ports = root["inputs"] + root["outputs"]
    for pad_index, operation in enumerate(operations):
        if operation["type_type"] != "PadOp":
            continue
        pad = operation["type"]
        before, mask = pad["in"], pad["out"]
        old_id, mask_id = before["global_id"], mask["global_id"]
        if old_id not in fills or old_id == mask_id or any(
                _id_references(ports, identity) for identity in (old_id, mask_id)):
            continue
        full_index, full = fills[old_id]
        old_shape, shape, padding = full["shape"], mask["desc"]["shape"], pad["padding"]
        zero = pad.get("value")
        if (before != full["out"] or len(shape) != 3 or len(old_shape) != 3 or shape[-1] <= 1
                or len(padding) != 2 * len(shape) or any(type(item) is not int or item < 0 for item in padding)
                or padding[-2:] != [0, 0]
                or shape != [length + padding[2*i] + padding[2*i+1] for i, length in enumerate(old_shape)]
                or type(zero) not in (float, int) or zero != 0.0 or copysign(1.0, zero) != 1.0
                or pad["memcfg"] != DRAM or not _physical(mask["desc"], shape, 32)):
            continue

        old_uses, mask_uses = [], []
        for index, entry in enumerate(operations):
            arguments = entry["type"]
            old_uses.extend([index] * _id_references(arguments, old_id))
            mask_uses.extend([index] * _id_references(arguments, mask_id))
        if (len(old_uses) != 3 or len(mask_uses) != 3 or old_uses[:2] != [full_index, pad_index]
                or mask_uses[0] != pad_index):
            continue
        full_free_index = old_uses[-1]
        _, where_index, mask_free_index = mask_uses
        if not full_index < pad_index < full_free_index < where_index < mask_free_index:
            continue
        release_full, where, release_mask = (operations[index] for index in
                                             (full_free_index, where_index, mask_free_index))
        branches = where["type"]
        if (release_full["type_type"] != "DeallocateOp"
                or release_full["type"] != {"in": before, "force": False}
                or release_mask["type_type"] != "DeallocateOp"
                or release_mask["type"] != {"in": mask, "force": False}
                or where["type_type"] != "EltwiseTernaryWhereOp" or branches["first"] != mask
                or not _physical(branches["out"]["desc"], shape, 32)
                or branches["memory_config"] != DRAM):
            continue
        candidates.append(dict(
            contract=_EFFECT_PROOF, full_index=full_index, pad_index=pad_index, where_index=where_index,
            full_free_index=full_free_index, mask_free_index=mask_free_index, full_global_id=old_id,
            mask_global_id=mask_id, original_shape=shape, compact_shape=[*shape[:-1], 1],
            changed_main_operations=[full_index, pad_index, full_free_index, where_index, mask_free_index],
        ))
    return candidates[0] if len(candidates) == 1 else None


def expected_metadata(document, proof):
    """Change only the mask shape on the five certified operation tables."""
    result = deepcopy(document)
    operations = result["programs"][0]["operations"]
    full, pad, release_full, where, release_mask = (
        operations[index]["type"] for index in proof["changed_main_operations"]
    )
    full["shape"][-1] = 1
    for tensor in (full["out"], pad["in"], pad["out"], release_full["in"],
                   where["first"], release_mask["in"]):
        tensor["desc"]["shape"][-1] = tensor["desc"]["local_shape"][-1] = 1
    return result


def prepare_linker(*, source_root, directory, original_build, original_source, original_tool):
    """Build the 5230 relocation tool with its mask producer in the original root."""
    proof = checked_reference(dict(path=str(source_root / "prepare_compact_uniform_mask_5232.py"),
                                   sha256=_ORIGINAL_PROOF_SHA))
    source = checked_reference(dict(path=str(Path(__file__).with_name("resources")
                                    / "compact_uniform_mask_inline_5230.cpp"), sha256=_DERIVED_SHA))
    build = read(original_build["path"])
    directory.mkdir()
    binary = directory / "compact-uniform-mask-inline-linker"
    command, toolchain = loss_linker_build_command(build["command"], original_source=original_source,
        original_tool=original_tool, source=source["path"], output=binary)
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=90)
    (directory / "BUILD.log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    tool = pin(binary)
    dependencies = [original_build, original_source, original_tool, proof, *toolchain,
                    pin(__file__), source, tool]
    build_receipt = directory / "BUILD.json"
    save(build_receipt, dict(contract=_EFFECT_PROOF, tool=tool, command=command,
                             implementation_dependencies=dependencies))
    return tool, [*dependencies, pin(build_receipt)]


def link_edit(proof):
    return {key: proof[key] for key in _EDIT_KEYS}
