"""Admit the archived pointwise planner's literal single-device initializer prefix."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import shutil
import subprocess
import sys


_AUTHORITY = Path(__file__).with_name("resources") / "original-pointwise-initializers.json"
_MEMORY = {"tensor_memory_layout": "Interleaved", "buffer_type": "DRAM"}
_LOOKUP = {"mesh": {"y": 1, "x": 1}, "offset": {"y": 0, "x": 0}, "chip_ids": [0]}
_FLOAT_MAX = {"BFloat16": float.fromhex("0x1.fep127"), "Float32": float.fromhex("0x1.fffffep127")}
_LINKER_TAIL = (
    '  else need(o->type_as_DeallocateOp()&&!o->type_as_DeallocateOp()->force(),"unproved source operation");'
)
_LINKER_INITIALIZERS = (
    "  else if(auto*x=o->type_as_FullOp())add(x->out());",
    "  else if(o->type_as_GetDeviceOp()){}",
)


def _id_references(value, identity):
    if isinstance(value, dict):
        return int(value.get("global_id") == identity) + sum(
            _id_references(item, identity) for item in value.values()
        )
    if isinstance(value, list):
        return sum(_id_references(item, identity) for item in value)
    return 0


def _finite_full(operation, device_id):
    if set(operation) != {"device", "shape", "fill_value_type", "fill_value", "dtype", "layout", "memcfg", "out"}:
        return False
    shape, dtype = operation["shape"], operation["dtype"]
    fill, result = operation["fill_value"], operation["out"]
    if (not isinstance(dtype, str) or not isinstance(shape, list)
            or any(type(size) is not int or not 0 < size < 2**32 for size in shape)
            or not isinstance(fill, dict) or set(fill) != {"value"}
            or not isinstance(result, dict) or set(result) != {"global_id", "desc"}
            or type(result["global_id"]) is not int or not 0 <= result["global_id"] < 2**32
            or json.dumps(operation["device"], sort_keys=True) != json.dumps({"global_id": device_id})
            or operation["layout"] != "Tile" or operation["memcfg"] != _MEMORY):
        return False
    word = fill["value"]
    if dtype == "Int32":
        valid = operation["fill_value_type"] == "I32" and type(word) is int and -2**31 <= word < 2**31
    else:
        valid = (dtype in _FLOAT_MAX and operation["fill_value_type"] == "FP"
                 and type(word) in (int, float) and abs(word) <= _FLOAT_MAX[dtype] and isfinite(word))
    expected = {
        "shape": shape, "local_shape": shape, "mesh_shape": [1, 1], "shard_status": "Unsharded",
        "layout": {"oob_val": "Undef", "memory_desc": {
            "storage_type": "Device", "tile_shape": {"x": 32, "y": 32}, "data_type": dtype,
            "memory_config": _MEMORY,
        }},
    }
    return valid and json.dumps(result["desc"], sort_keys=True) == json.dumps(expected, sort_keys=True)


def _initializer_indices(root, original_effects):
    operations = root["operations"]
    if not operations or operations[0]["type_type"] != "GetDeviceOp":
        raise ValueError("Original literal pointwise initialization requires a leading device lookup")
    device = operations[0]["type"]
    result = device.get("out")
    lookup = {key: value for key, value in device.items() if key != "out"}
    if (json.dumps(lookup, sort_keys=True) != json.dumps(_LOOKUP, sort_keys=True)
            or not isinstance(result, dict) or set(result) != {"global_id"}
            or type(result["global_id"]) is not int or not 0 <= result["global_id"] < 2**32):
        raise ValueError("Original literal pointwise initialization requires one local device binding")
    identity = result["global_id"]
    if _id_references(root["inputs"], identity) or _id_references(root["outputs"], identity):
        raise ValueError("Original literal pointwise device binding cannot cross a tensor port")
    fills = []
    for index, entry in enumerate(operations[1:], start=1):
        kind, operation = entry["type_type"], entry["type"]
        references = _id_references(operation, identity)
        if kind == "FullOp":
            if index != len(fills) + 1 or references != 1 or not _finite_full(operation, identity):
                raise ValueError("Original literal pointwise fill is outside the finite initializer prefix")
            fills.append(index)
        elif references or kind not in original_effects | {"DeallocateOp"}:
            raise ValueError(f"Unproved literal pointwise initializer effect: {kind}")
    return [0, *fills]


def plan_literal_pointwise(root, *, source_root):
    """Run the original pointwise lowering in a private, CPU-only interpreter."""
    executable = Path(__file__).resolve()
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(executable), str(Path(source_root).resolve())],
        input=json.dumps(root, allow_nan=False), capture_output=True, text=True, timeout=90,
    )
    if result.returncode == 2:
        raise ValueError(result.stderr.strip())
    result.check_returncode()
    report = json.loads(result.stdout)
    proof = report["initializer_proof"]
    proof["implementation_dependencies"].extend(
        dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())
        for path in (executable, _AUTHORITY.resolve())
    )
    return report["choices"], report["recipe"], proof


def _plan_original(source_root, root):
    if not __debug__:
        raise RuntimeError("POINTWISE_LITERAL_INITIALIZER_PROOF_REQUIRES_ASSERTIONS")
    authority = json.loads(_AUTHORITY.read_text())
    sources = {
        name: dict(path=str(source_root / (name + ".py")), sha256=digest)
        for name, digest in authority["original_planner_sources"].items()
    }
    for reference in sources.values():
        if sha256(Path(reference["path"]).read_bytes()).hexdigest() != reference["sha256"]:
            raise RuntimeError("Original pointwise planner source differs: " + reference["path"])

    sys.path.insert(0, str(source_root))
    import pointwise_owner_plan_5326 as original
    import pure_region_memory_schedule_5225 as scheduler

    for name, reference in sources.items():
        if Path(sys.modules[name].__file__).resolve() != Path(reference["path"]).resolve():
            raise RuntimeError("Original pointwise planner import came from a different source: " + name)
    initializers = _initializer_indices(root, scheduler.PURE)
    scheduler.PURE = scheduler.PURE | {"GetDeviceOp", "FullOp"}
    choices = original.select(root)
    recipe = original.lower(root, choices) if choices else None
    first_indices = []
    if recipe is not None:
        first = recipe["actions"][0]
        first_indices = first.get("operation_indices", [])
        if first["kind"] != "literal" or first_indices[:len(initializers)] != initializers:
            raise ValueError("Original literal pointwise initializers must stay together in the first fragment")
    return dict(choices=choices, recipe=recipe, initializer_proof=dict(
        contract=authority["contract"], original_initializer_operation_indices=initializers,
        first_literal_fragment_operation_indices=first_indices,
        exact_original_fill_descriptors_and_device_binding=True,
        first_literal_fragment_owns_entire_initializer_prefix=recipe is not None,
        implementation_dependencies=list(sources.values()),
    ))


def loss_linker_build_command(command, *, original_source, original_tool, source, output):
    """Keep the original HOST build flags and resolve its three exact include roots."""
    from tt_finetune.runtime.native_compiler_tools import compiler_resources

    from .optimization import checked_reference, pin, read
    from .original_optimizer_loader import original_reference

    compiler_name, language, level, *arguments, archived_source, flag, archived_tool = command
    if (language, level, flag) != ("-std=c++20", "-O1", "-o") or len(arguments) != 3:
        raise ValueError("Original loss linker build flags changed")
    for archived, actual in ((archived_source, original_source), (archived_tool, original_tool)):
        if original_reference(dict(path=archived, sha256=actual["sha256"])) != actual:
            raise ValueError("Original loss linker build paths changed")
    compiler = pin(Path(shutil.which(compiler_name) or compiler_name).resolve(strict=True))
    dependencies = [compiler]
    if archived_source != original_source["path"]:
        archive = Path(archived_source).parent
        schema = Path("modular-compiled-training-20261028-001/ttnn-opaque-programs-001")
        runtime = Path("dense-performance-campaign-20261027-001/runtime-workspace-repair-source-001")
        includes = (runtime / "flatbuffers-source-001/include",
                    runtime / "header-dependencies-001/json/include")
        if arguments != ["-I" + str(archive / relative) for relative in (schema, *includes)]:
            raise ValueError("Original loss linker include roots changed")
        header = original_reference(dict(path=str(archive / schema / "qualified_schema_ordered_002.h"),
            sha256="dafc795dc360aa539b444dac6be0f00ab33e13742e1e0a05ba73f94b8b02e5ec"))
        bundle = compiler_resources().parent / "native_runtime"
        manifest = pin(bundle / "manifest.json")
        files = read(manifest["path"])["files"]
        dependencies.extend([header, manifest])
        roots = [Path(header["path"]).parent]
        for relative in includes:
            include = bundle / "source" / relative
            expected = {
                bundle / "source" / item["path"]: item["sha256"] for item in files
                if item["root"] == "native_source" and Path(item["path"]).is_relative_to(relative)
            }
            if not expected or set(expected) != {path for path in include.rglob("*") if path.is_file()}:
                raise ValueError("Packaged loss linker include files changed")
            dependencies.extend(checked_reference(dict(path=str(path), sha256=identity))
                                for path, identity in expected.items())
            roots.append(include)
        arguments = ["-I" + str(root) for root in roots]
    return [compiler["path"], language, level, *arguments, str(source), "-o", str(output)], dependencies


def build_literal_pointwise_linker(*, source_root, directory):
    """Build the original v4 HOST linker with only its literal initializer effect census extended."""
    from .optimization import checked_reference, pin, read, save
    from .original_optimizer_loader import original_reference

    source_root, directory = Path(source_root).resolve(), Path(directory).resolve()
    authority = read(_AUTHORITY)
    build, original, initializer = (
        checked_reference(dict(sha256=entry["sha256"], path=str(source_root / entry["path"])))
        for entry in (authority["original_linker_build"], authority["original_linker_source"],
                      authority["original_initializer_effect_source"])
    )
    archived = read(build["path"])
    if archived["exit_code"] != 0 or original_reference(archived["source"]) != original:
        raise ValueError("Original pointwise linker build authority changed")
    source = Path(original["path"]).read_text()
    donor = Path(initializer["path"]).read_text()
    if source.count(_LINKER_TAIL) != 1 or any(line not in donor.splitlines() for line in _LINKER_INITIALIZERS):
        raise ValueError("Original pointwise linker initializer insertion does not match pinned sources")
    derived = source.replace(_LINKER_TAIL, "\n".join((*_LINKER_INITIALIZERS, _LINKER_TAIL)))
    if sha256(derived.encode()).hexdigest() != authority["derived_linker_source_sha256"]:
        raise ValueError("Derived pointwise linker contains unapproved changes")
    directory.mkdir()
    staged_source = directory / Path(original["path"]).name
    tool = directory / "literal-region-linker"
    staged_source.write_text(derived)
    command, toolchain = loss_linker_build_command(archived["command"], original_source=original,
        original_tool=original_reference(archived["tool"]), source=staged_source, output=tool)
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=90)
    (directory / "BUILD.log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    tool_identity = pin(tool)
    receipt = directory / "BUILD.json"
    dependencies = [pin(_AUTHORITY), pin(Path(__file__)), build, original, initializer, *toolchain,
                    pin(staged_source), tool_identity]
    save(receipt, dict(contract=authority["contract"], command=command, tool=tool_identity,
                       implementation_dependencies=dependencies))
    return tool_identity, [*dependencies, pin(receipt)]


if __name__ == "__main__":
    try:
        print(json.dumps(_plan_original(Path(sys.argv[1]), json.load(sys.stdin)), allow_nan=False))
    except (AssertionError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(2)
