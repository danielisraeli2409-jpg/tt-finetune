"""Compact a cached unit predicate across an invariant vocabulary axis."""

from copy import deepcopy
from hashlib import sha256
import json
from math import copysign
from pathlib import Path
import subprocess

from .bf16_loss_layout import DRAM
from .optimization import pin, read, save
from .original_pointwise_initializers import _LOOKUP, _finite_full, _id_references, loss_linker_build_command


CONTRACT = "UNIFORM_CACHED_FP32_PREDICATE_LAST_AXIS_V1"


def prove(document):
    programs = document["programs"]
    root = programs[0]
    if root["private"]:
        return None
    operations = root["operations"]
    for index, node in enumerate(operations):
        if node["type_type"] != "LoadCachedOp":
            continue
        load = node["type"]
        private_index = load["program_idx"]
        if load["inputs"] or len(load["outputs"]) != 1 or not 0 < private_index < len(programs):
            continue
        mask, = load["outputs"]
        desc = mask["desc"]
        shape = desc["shape"]
        if len(shape) != 3 or min(shape) <= 0 or shape[-1] < 32:
            continue
        private = programs[private_index]
        nodes = private["operations"]
        if (not private["private"] or private["inputs"] or len(private["outputs"]) != 1
                or private["outputs"][0]["desc"] != desc or private["name"] != load["callee_name"]
                or [op["type_type"] for op in nodes] != [
                    "GetDeviceOp", "FullOp", "PadOp", "DeallocateOp", "TypecastOp", "DeallocateOp"]
                or sum(op["type_type"] == "LoadCachedOp" and op["type"]["program_idx"] == private_index
                       for program in programs for op in program["operations"]) != 1):
            continue
        device, full, pad, release_full, cast, release_pad = (op["type"] for op in nodes)
        device_id = device.get("out", {}).get("global_id")
        if (device != {**_LOOKUP, "out": {"global_id": device_id}} or type(device_id) is not int
                or not _finite_full(full, device_id) or full["dtype"] != "BFloat16"
                or full["fill_value"] != {"value": 1.0}):
            continue
        original = full["shape"]
        padding = pad["padding"]
        if (len(original) != len(shape) or len(padding) != 2 * len(shape)
                or any(type(word) is not int or word < 0 for word in padding)
                or padding[-2:] != [0, 0]
                or shape != [size + lo + hi for size, lo, hi in zip(
                    original, padding[::2], padding[1::2], strict=True)]
                or pad["value"] != 0.0 or copysign(1.0, pad["value"]) != 1.0
                or pad["in"] != full["out"] or pad["memcfg"] != DRAM
                or release_full != {"in": full["out"], "force": False}
                or cast["in"] != pad["out"] or cast["dtype"] != "Float32" or cast["memcfg"] != DRAM
                or release_pad != {"in": pad["out"], "force": False} or cast["out"] != private["outputs"][0]):
            continue
        bf16_desc = deepcopy(full["out"]["desc"])
        bf16_desc["shape"] = bf16_desc["local_shape"] = shape
        fp32_desc = deepcopy(bf16_desc)
        fp32_desc["layout"]["memory_desc"]["data_type"] = "Float32"
        if pad["out"]["desc"] != bf16_desc or desc != fp32_desc:
            continue
        ids = [value["global_id"] for value in (full["out"], pad["out"], cast["out"])]
        if len(set(ids)) != 3 or device_id in ids:
            continue
        identity = mask["global_id"]
        if _id_references((root["inputs"] + root["outputs"]), identity):
            continue
        uses = [(i, op) for i, op in enumerate(operations)
                if i != index and _id_references(op["type"], identity)]
        if len(uses) != 2:
            continue
        (consumer, choice), (last, release) = uses
        args = choice["type"]
        if (not index < consumer < last or choice["type_type"] != "EltwiseTernaryWhereOp"
                or args["first"] != mask or _id_references(args, identity) != 1
                or args["second"]["desc"] != desc or args["out"]["desc"] != desc
                or args["memory_config"] != DRAM or release["type_type"] != "DeallocateOp"
                or release["type"] != {"in": mask, "force": False}):
            continue
        compact_shape = [*shape[:-1], 1]
        cache_identity = json.dumps((CONTRACT, load["program_hash"], shape, compact_shape))
        return dict(contract=CONTRACT, load_index=index, private_index=private_index,
                    mask_global_id=identity, changed_main_operations=[index, consumer, last],
                    old_shape=shape, compact_shape=compact_shape,
                    descriptor_storage_saved_bytes=shape[0] * ((shape[1] + 31) // 32) *
                        (((shape[2] + 31) // 32) - 1) * 4096,
                    new_cache_hash=sha256(cache_identity.encode()).hexdigest())
    return None


def prepare_linker(*, directory, original_build, original_source, original_tool):
    """Compile the original relocation linker with a shape-preserving Typecast arm."""
    source = Path(original_source["path"]).read_text()
    anchor = "    } else if(auto* x=op->type.AsDeallocateOp()) {"
    if source.count(anchor) != 1:
        raise ValueError("Cached predicate linker source does not match its pinned relocation code")
    code = source.replace(anchor,
        "    } else if(auto* x=op->type.AsTypecastOp()) {\n"
        "      need(x->dtype==tt::target::DataType::Float32, \"unproved constant cast\");\n"
        "      compact(x->in.get()); compact(x->out.get());\n" + anchor)
    directory.mkdir()
    derived = directory / "compact_cached_uniform_mask.cpp"
    derived.write_text(code)
    binary = directory / "compact-cached-uniform-mask-linker"
    build = read(original_build["path"])
    command, toolchain = loss_linker_build_command(build["command"], original_source=original_source,
        original_tool=original_tool, source=derived, output=binary)
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=90)
    (directory / "BUILD.log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    tool = pin(binary)
    dependencies = [original_build, original_source, original_tool, *toolchain, pin(__file__), pin(derived), tool]
    build_receipt = directory / "BUILD.json"
    save(build_receipt, dict(contract=CONTRACT, tool=tool, command=command, implementation_dependencies=dependencies))
    return tool, [*dependencies, pin(build_receipt)]
