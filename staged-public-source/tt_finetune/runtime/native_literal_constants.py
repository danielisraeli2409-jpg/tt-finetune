"""Lift exact Original-TT ConstantOp payloads through the existing typed ABI.

Only compiler preparation changes. The original FlatBuffer and every retained
operation remain byte-identical within the derived image. Existing Native
prelaunch initialization, per-callsite owners and device reset handle the
additional ports. There is no HOST arithmetic or dispatch inside training.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import struct
import sys

from .native_input_tape import digest


CONTRACT = "SOURCE_SDK_LITERAL_TENSOR_PORTS_V1"
COMPLETE_TILE_ZERO = "SOURCE_COMPLETE_TILE_FP32_ZERO_PORTS_V1"
TOOL = "literal_constants"
CREATOR_TOOL = "source_creators"


def _pin(path):
    return dict(path=str(Path(path).resolve(strict=True)), sha256=digest(path))


def _write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def literal_recipe(operation):
    """The literal's actual serialized bytes, with no new dtype conversion."""
    if operation["type_type"] != "ConstantOp":
        raise ValueError("Literal port requires an actual source ConstantOp")
    op = operation["type"]
    desc = op["out"]["desc"]
    memory = desc["layout"]["memory_desc"]
    dtype = op["dtype"]
    if dtype != op["input_dtype"] or dtype not in ("BFloat16", "Float32"):
        raise ValueError("Source Constant dtype conversion needs its original separate contract")
    item, enum = (2, 2) if dtype == "BFloat16" else (4, 0)
    shape = desc["shape"]
    if (not isinstance(shape, list) or not shape
            or any(type(n) is not int or n <= 0 for n in shape)
            or shape != desc["local_shape"] or desc["mesh_shape"] != [1, 1]
            or desc["shard_status"] != "Unsharded"
            or memory["storage_type"] != "Device" or memory["data_type"] != dtype
            or memory["memory_config"] != op["memcfg"]
            or op["memcfg"] != dict(buffer_type="DRAM", tensor_memory_layout="Interleaved")
            or (op["layout"], memory["tile_shape"]) not in
               (("Tile", dict(x=32, y=32)), ("RowMajor", dict(x=1, y=1)))):
        raise ValueError("Source Constant physical storage/layout needs its own contract")
    values = op["input"]
    if (not isinstance(values, list) or any(type(v) is not int or not 0 <= v <= 255 for v in values)
            or len(values) != math.prod(shape)*item):
        raise ValueError("Source Constant serialized byte extent changed")
    return dict(shape=shape, bytes=len(values), itemsize=item, data_type_enum=enum,
                source_output=deepcopy(op["out"]), source_operation=deepcopy(operation),
                raw_FlatBuffer_bytes_are_authority=True)


def metadata_worker_environment(profile=None):
    """The existing SDK/CPython loader paths, confined to a HOST child."""
    from .native_runtime_artifact import NativeRuntimeSource
    from .. import native_compiler_metadata
    source = NativeRuntimeSource.packaged()
    source.verify()
    if profile is None:
        path = os.environ.get("TT_FINETUNE_NATIVE_RUNTIME_CONFIG")
        if path:
            profile = json.loads(Path(path).read_text())
        else:
            # Resolve the installed bundle only; do not enumerate/open devices.
            # The ordinary public caller has no developer profile environment.
            from .native_runtime_install import _qualified_runtime, _runtime_paths
            runtime = _qualified_runtime()
            compatibility = _runtime_paths(runtime)[3] if runtime is not None else ()
            profile = {"compat_library_directories": list(map(str, compatibility))}
    env = os.environ.copy()
    for name in ("LD_PRELOAD", "TT_FINETUNE_NATIVE_WORKER_CONTEXT",
                 "TT_METAL_VISIBLE_DEVICES", "TT_VISIBLE_DEVICES",
                 "TT_FINETUNE_PHYSICAL_CARD_INDEX"):
        env.pop(name, None)
    libraries = [*profile.get("compat_library_directories", ()),
                 str(source.runtime_root / "lib64"),
                 str(source.runtime_root.parent / "pjrt_plugin_tt.libs"),
                 str(Path(sys.base_prefix) / "lib")]
    package = str(Path(native_compiler_metadata.__file__).resolve().parents[1])
    env.update(LD_LIBRARY_PATH=os.pathsep.join(map(str, libraries)),
        PYTHONPATH=os.pathsep.join([package, *(p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                                             if p and p != package)]),
        PYTHONSAFEPATH="1", PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        USE_TORCH_XLA="0", XLA_REGISTER_INSTALLED_PLUGINS="0", TT_FINETUNE_AUTOLOAD_RUNTIME="0",
        TT_FINETUNE_DISABLE_RUNTIME_AUTOLOAD="1", TT_PJRT_PLUGIN_DIR=str(source.runtime_root))
    return env


def _metadata(image, helper, *, directory, environment):
    """Reuse the original isolated reader and its inf/nan metadata decoder."""
    if digest(helper["path"]) != helper["sha256"]:
        raise ValueError("Literal-port metadata helper changed")
    job = Path(directory) / "metadata-worker"
    job.mkdir()
    output = job / "metadata"
    request = job / "request.json"
    _write(request, dict(helper=helper, images=[_pin(image)], output=str(output)))
    log = job / "runtime.log"
    try:
        with log.open("x") as stream:
            done = subprocess.run([sys.executable, "-B", "-m", "tt_finetune.native_compiler_metadata", str(request)],
                env=environment, stdout=stream, stderr=subprocess.STDOUT,
                timeout=60, check=False, close_fds=True)
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("Literal metadata reader timed out; inspect " + str(log)) from error
    if done.returncode:
        raise RuntimeError("Literal metadata reader failed; inspect " + str(log))
    index = json.loads((output / "index.json").read_text())
    identity = index[digest(image)]
    if digest(identity["path"]) != identity["sha256"]:
        raise ValueError("Derived literal metadata changed before source comparison")
    return json.loads(Path(identity["path"]).read_text())


CREATION_HANDLER_ELFS = {
    "lib64/libTTMLIRRuntime.so": "9d81b8bf3e839d552597eef57151c185241d39d96124d65ea0ff60599c503375",
    "lib64/_ttnncpp.so": "08701b910ef63e9e125fad4aef1b643a80a8e4d67971a360996c9b48c6bc65c6",
}


def _same_leading_unit_view(source, output):
    def strip(shape):
        shape = list(shape)
        while shape and shape[0] == 1:
            shape.pop(0)
        return shape
    return (strip(source["shape"]) == strip(output["shape"])
        and source["layout"] == output["layout"]
        and source["mesh_shape"] == output["mesh_shape"]
        and source["shard_status"] == output["shard_status"]
        and source["local_shape"] == source["shape"]
        and output["local_shape"] == output["shape"])


def _cached_cpu_literal_upload(root):
    """Prove the existing input-free compiler HOST constant upload chain."""
    if not root.get("private") or root["inputs"] or len(root["outputs"]) != 1:
        return False
    nodes = root["operations"]
    if [node["type_type"] for node in nodes] != [
            "GetDeviceOp", "CpuOp", "TypecastOp", "DeallocateOp", "ToLayoutOp",
            "DeallocateOp", "ToDeviceOp", "DeallocateOp"]:
        return False
    device, cpu, cast, retire_raw, tile, retire_cast, upload, retire_tile = (node["type"] for node in nodes)
    if (device["mesh"] != {"x": 1, "y": 1} or cpu["ins"] or len(cpu["outs"]) != 1
            or type(cpu["dylib_id"]) is not int or cpu["dylib_id"] < 0
            or not cpu["func_name"].startswith("cpu_hoisted_const_eval_")
            or not cpu["func_name"].endswith("_helper")):
        return False
    raw, = cpu["outs"]
    descriptor = raw["desc"]
    shape = descriptor["shape"]
    original_memory = descriptor["layout"]["memory_desc"]
    if (not shape or any(type(n) is not int or n <= 0 for n in shape)
            or descriptor["local_shape"] != shape or descriptor["mesh_shape"] != [1, 1]
            or descriptor["shard_status"] != "Unsharded"
            or original_memory != dict(storage_type="Host", data_type="Float32", tile_shape={"x": 1, "y": 1})
            or cast["dtype"] != "BFloat16" or cast.get("memcfg") is not None
            or tile["layout"] != "Tile" or tile.get("dtype") is not None or tile.get("memcfg") is not None
            or upload["device"] != device["out"]
            or upload["memcfg"] != dict(buffer_type="DRAM", tensor_memory_layout="Interleaved")):
        return False
    converted = deepcopy(descriptor)
    converted["layout"]["memory_desc"]["data_type"] = "BFloat16"
    tiled = deepcopy(converted)
    tiled["layout"]["memory_desc"]["tile_shape"] = {"x": 32, "y": 32}
    placed = deepcopy(tiled)
    placed["layout"]["memory_desc"].update(storage_type="Device", memory_config=upload["memcfg"])
    refs = (raw, cast["out"], tile["out"], upload["out"])
    return (len({ref["global_id"] for ref in refs} | {device["out"]["global_id"]}) == 5
            and [ref["desc"] for ref in refs[1:]] == [converted, tiled, placed]
            and root["outputs"] == [refs[-1]]
            and all(operation["in"] == ref and retirement == {"in": ref, "force": False}
                    for operation, retirement, ref in zip((cast, tile, upload),
                        (retire_raw, retire_cast, retire_tile), refs[:-1], strict=True)))


def _cached_literal_output_closure(root):
    """Only input-free HOST literal construction and metadata-only views.

    Existing runtime preparation either reads a real initialized global owner
    or actually constructs/uploads these outputs and preserves that cache store.
    No numerical program can be suppressed along this narrow body. The runtime
    still checks that fact and completes uploads before command recording.
    """
    if root["inputs"] or not root["outputs"]:
        return False
    if _cached_cpu_literal_upload(root):
        return True
    tensors = {}
    saw_HOST_creation = False
    for operation in root["operations"]:
        kind, op = operation["type_type"], operation["type"]
        if kind == "GetDeviceOp":
            continue
        if HOST_creation_operation(operation):
            if kind == "ConstantOp":
                target_dtype = op.get("dtype") or op["out"]["desc"]["layout"]["memory_desc"]["data_type"]
                # Preserve the original SDK constructor, including its observed
                # BF16 serialized storage -> FP32 cache output widening. This is
                # not a new cast or permission for direct literal-port conversion.
                if (op["input_dtype"] != target_dtype
                        and (op["input_dtype"], target_dtype) != ("BFloat16", "Float32")):
                    return False
            tensors[op["out"]["global_id"]] = op["out"]["desc"]
            saw_HOST_creation = True
        elif kind == "ReshapeOp":
            incoming, output = op["in"], op["out"]
            if (tensors.get(incoming["global_id"]) != incoming["desc"]
                    or not _same_leading_unit_view(incoming["desc"], output["desc"])):
                return False
            tensors[output["global_id"]] = output["desc"]
        elif kind == "DeallocateOp":
            if op["force"] or tensors.get(op["in"]["global_id"]) != op["in"]["desc"]:
                return False
        else:
            return False
    return saw_HOST_creation and all(tensors.get(row["global_id"]) == row["desc"]
        and row["desc"]["layout"]["memory_desc"]["storage_type"] == "Device" for row in root["outputs"])


def source_creator_census(program, *, include_optimizer_counter=False):
    """Separate actual record-time effects from prelaunch/cache construction."""
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    roots = {(op["binary_id"],op["program"]) for code in program["blocks"].values()
             for op in code if op["kind"] == "submit"}
    record_roots = {(op["binary_id"],op["program"]) for name, code in program["blocks"].items()
                    if name not in ("initialization","finalization") for op in code if op["kind"] == "submit"}
    if include_optimizer_counter:
        scalar = program.get("scalar_module")
        if scalar is not None and scalar.get("contract") != "NO_EXTERNAL_OPTIMIZER_SCALARS_V1":
            # The runtime loads this variant as a separate Binary. Its saved
            # binary_id can also occur in modules with a different image.
            scalar_id = (1 << 64) - 1
            variant = scalar["definition"]["reusable_variant"]
            if scalar_id in modules:
                raise ValueError("Creator census encountered the reserved optimizer counter Binary ID")
            modules[scalar_id] = dict(image=variant["binary"], metadata=variant["metadata"])
            root = scalar_id, variant["program"]
            roots.add(root)
            record_roots.add(root)
    pending = list(roots)
    visited, HOST, device, empty, cached = set(), [], [], [], []
    documents, documents_by_pin = {}, {}
    while pending:
        binary,index = pending.pop()
        if (binary,index) in visited:
            continue
        visited.add((binary,index))
        if binary not in documents:
            item = modules[binary]["metadata"]
            key = item["path"], item["sha256"]
            if key not in documents_by_pin:
                raw = Path(item["path"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise ValueError("Creator census metadata changed")
                documents_by_pin[key] = json.loads(raw)
            documents[binary] = documents_by_pin[key]
        root = documents[binary]["programs"][index]
        for ordinal, operation in enumerate(root["operations"]):
            kind, op = operation["type_type"], operation["type"]
            row = dict(binary=binary,program=index,operation=ordinal,kind=kind)
            if HOST_creation_operation(operation) or (kind == "ToDeviceOp" and _cached_cpu_literal_upload(root)):
                HOST.append(row)
            elif kind == "FullOp":
                dtype = op.get("dtype") or op["out"]["desc"]["layout"]["memory_desc"]["data_type"]
                if dtype not in ("Float32","BFloat16","Int32"):
                    raise ValueError("Device Full dtype lacks the qualified handler contract")
                device.append(row)
            elif kind == "EmptyOp":
                empty.append(row)
            elif kind == "LoadCachedOp":
                target = op["program_idx"]
                if type(target) is not int:
                    raise ValueError("Creator census needs the actual cached callee")
                cached.append(dict(row,target=target,call=op))
                pending.append((binary,target))
    record_reachable = set(record_roots)
    todo = list(record_roots)
    while todo:
        pair = todo.pop()
        for edge in cached:
            if (edge["binary"],edge["program"]) != pair:
                continue
            target = (edge["binary"],edge["target"])
            if target not in record_reachable:
                record_reachable.add(target)
                todo.append(target)
    protected, unprotected, prelaunch = [], [], []
    for row in HOST:
        pair = (row["binary"],row["program"])
        if pair not in record_reachable:
            prelaunch.append(row)
            continue
        root = documents[pair[0]]["programs"][pair[1]]
        incoming = [edge for edge in cached if (edge["binary"],edge["target"]) == pair
                    and (edge["binary"],edge["program"]) in record_reachable]
        proved = pair not in record_roots and bool(incoming) and _cached_literal_output_closure(root)
        closures = []
        for edge in incoming:
            call = edge["call"]
            signature = call["program_hash"]
            valid = (call["inputs"] == [] and len(signature) == 64
                and all(c in "0123456789abcdef" for c in signature)
                and [port["desc"] for port in call["outputs"]] == [port["desc"] for port in root["outputs"]])
            proved = proved and valid
            closures.append(dict(caller_program=edge["program"],operation=edge["operation"],
                source_function_hash=signature,actual_zero_input_call=call["inputs"] == [],
                source_output_descriptors=call["outputs"]))
        if proved:
            protected.append(dict(row,source_module=modules[pair[0]],cached_call_closures=closures,
                cache_owner_protocol="EXISTING_REAL_INITIALIZATION_OR_ACTUALLY_CONSTRUCTED_ZERO_INPUT_HOST_CONSTANT",
                numerical_prepare_outputs_published=False,
                completion="EXISTING_FINISH_AFTER_PREPARATION_BEFORE_COMMAND_RECORDING"))
        else:
            unprotected.append(row)
    return dict(reachable_programs=[list(row) for row in sorted(visited)],HOST_creation_sites=HOST,
        record_reachable_programs=[list(row) for row in sorted(record_reachable)],
        protected_cached_HOST_creation_sites=protected,prelaunch_only_HOST_creation_sites=prelaunch,
        unprotected_record_HOST_creation_sites=unprotected,
        unchanged_device_Full_sites=device,unchanged_undefined_Empty_sites=empty,
        reachable_cached_calls=cached,dead_preserved_source_programs_excluded=True)


def verify_creation_handler_contract():
    from .native_runtime_artifact import NativeRuntimeSource
    source = NativeRuntimeSource.packaged()
    rows = []
    from .native_portable_elf import sdk_pin
    for name, expected in CREATION_HANDLER_ELFS.items():
        expected = sdk_pin(name, expected)
        path = source.runtime_root/name
        if digest(path) != expected:
            raise ValueError("Creator HOST/device effects need qualification for the actual SDK: "+name)
        rows.append(dict(path=str(path),sha256=expected))
    return rows


def cached_host_literal_functions(program):
    """Find cache keys whose reachable call sites all construct real HOST literals."""
    census = source_creator_census(program, include_optimizer_counter=True)
    protected = {(site["binary"], call["caller_program"], call["operation"])
                 for site in census["protected_cached_HOST_creation_sites"]
                 for call in site["cached_call_closures"]}
    ordinary, other = set(), set()
    for call in census["reachable_cached_calls"]:
        site = call["binary"], call["program"], call["operation"]
        keys = ordinary if site in protected else other
        keys.add(call["call"]["program_hash"])
    return sorted(ordinary - other)


def HOST_creation_operation(operation):
    """Qualified SDK handler effect, not a model/shape heuristic."""
    kind = operation["type_type"]
    # The pinned SDK's FP32 full/ones constructs HOST data and uploads it,
    # including when the declared output and device argument are Device DRAM.
    # Original Native preparation represented these as exact literal ports.
    return kind in ("ConstantOp", "ArangeOp", "NamedFullOp") or (
        kind == "FullOp" and (not operation["type"].get("device")
            or operation["type"].get("dtype") == "Float32"))


def source_creator_recipe(operation, attributes):
    kind = operation["type_type"]
    if kind == "ConstantOp":
        result = literal_recipe(operation)
        if attributes != operation["type"]["input"]:
            raise ValueError("Constant metadata differs from raw FlatBuffer bytes")
        return dict(result, initializer_kind="source_declared_literal_tensor_v1")
    op = operation["type"]
    desc = op["out"]["desc"]
    shape = desc["shape"]
    memory = desc["layout"]["memory_desc"]
    if (not isinstance(shape, list) or any(type(n) is not int or n < 1 for n in shape)
            or shape != desc["local_shape"] or desc["mesh_shape"] != [1, 1]
            or desc["shard_status"] != "Unsharded" or memory["storage_type"] != "Device"
            or memory["memory_config"] != op["memcfg"]
            or op["memcfg"] != dict(buffer_type="DRAM", tensor_memory_layout="Interleaved")):
        raise ValueError("Source creation needs its actual dense DRAM owner contract")
    result = dict(shape=shape, source_output=deepcopy(op["out"]), source_operation=deepcopy(operation))
    if kind == "ArangeOp":
        if (op["dtype"] != "Int32" or memory["data_type"] != "Int32"
                or (op["layout"], memory["tile_shape"]) not in
                   (("Tile", dict(x=32, y=32)), ("RowMajor", dict(x=1, y=1)))
                or set(attributes) != {"start_i64", "end_i64", "step_i64", "source_FP32_bits"}
                or any(type(attributes[k]) is not int for k in ("start_i64","end_i64","step_i64"))
                or not isinstance(attributes["source_FP32_bits"], list) or len(attributes["source_FP32_bits"]) != 3
                or any(type(v)is not int or not 0<=v<=0xffffffff for v in attributes["source_FP32_bits"])):
            raise ValueError("Arange needs its source-typed Int32 raw-attribute contract")
        start, end, step = (attributes[key] for key in ("start_i64", "end_i64", "step_i64"))
        if not (-16777216 <= start <= 16777216 and -16777216 <= end <= 16777216
                and 0 < step <= 16777216 and end > start):
            raise ValueError("Arange lies outside the existing qualified Int32 initializer")
        source_values = [struct.unpack("<f",struct.pack("<I",v))[0] for v in attributes["source_FP32_bits"]]
        if source_values != [start,end,step]:
            raise ValueError("Arange bounds differ from exact original serialized FP32 words")
        count = (end-start+step-1)//step
        if not 0 < count <= 1<<20 or shape != [count]:
            raise ValueError("Arange count/shape differs from raw source bounds")
        return dict(result, initializer_kind="source_declared_integer_arange_v1", bytes=count*4,
            itemsize=4, data_type_enum=12, start=start, end=end, step=step, count=count,
            raw_FlatBuffer_integer_attributes_are_authority=True, source_FP32_bits=attributes["source_FP32_bits"])
    if kind not in ("FullOp", "NamedFullOp"):
        raise ValueError("Unqualified source creation kind")
    elements = math.prod(shape)
    # Aligned raw positive zero needs no padding expansion and can use the
    # complete pages allowed by the existing 16 MiB physical Full writer.
    aligned_fp32_zero = (op["dtype"] == "Float32" and type(attributes) is int
                        and attributes == 0 and len(shape) >= 2 and op["shape"] == shape
                        and all(n % 32 == 0 for n in shape[-2:]))
    limit = (16 << 20) // 4 if aligned_fp32_zero else (1 << 20)
    if (op["dtype"] not in ("Float32", "BFloat16") or memory["data_type"] != op["dtype"]
            or op["layout"] != "Tile" or memory["tile_shape"] != dict(x=32, y=32)
            or len(shape) > 4
            or type(attributes) is not int or not 0 <= attributes <= 0xffffffff
            or attributes & 0x7f800000 == 0x7f800000):
        raise ValueError("Full requires its existing finite typed raw-FP32-bit contract")
    if kind == "NamedFullOp" and op["type"] not in ("Ones", "Zeros"):
        raise ValueError("Unknown named source fill")
    if elements > limit:
        # The physical Full writer remains bounded to 16 MiB. A positive-zero
        # tensor with complete Tile32 pages can use the original zero creator
        # and exact toLayout upload without requiring a second padding write.
        if (kind != "FullOp" or not aligned_fp32_zero or op["fill_value_type"] != "FP"
                or struct.pack("<f", op["fill_value"]["value"]) != bytes(4)
                or any(n >= 2**32 for n in shape)
                or elements * 4 > 16 << 30):
            raise ValueError("Full requires its existing finite typed raw-FP32-bit contract")
        return dict(result, initializer_kind="zero", itemsize=4, data_type_enum=0,
                    bytes=elements * 4, source_FP32_bits=attributes)
    if op["dtype"] == "BFloat16":
        if attributes & 65535:
            raise ValueError("BF16 Full value requires an independently qualified rounding contract")
        return dict(result, initializer_kind="source_declared_bf16_full_v1", itemsize=2,
            data_type_enum=2, bytes=math.prod(shape)*2, bits=attributes>>16,
            source_FP32_bits=attributes, source_FP32_literal_exactly_representable_as_BF16=True)
    return dict(result, initializer_kind="source_declared_fp32_full_v1", itemsize=4,
                data_type_enum=0, bytes=elements*4, bits=attributes)


def _device_bf16_candidate(operation):
    if (operation["type_type"] != "FullOp"
            or operation["type"].get("dtype") != "BFloat16"
            or operation["type"].get("fill_value_type") != "FP"
            or HOST_creation_operation(operation)):
        return False
    try:
        # Check the typed owner first. The linker supplies the actual bits.
        source_creator_recipe(operation, 0)
    except ValueError:
        return False
    return True


def _relocate_creations(tool, module, directory, indices, *, combined):
    recipe = directory / "RECIPE.json"
    _write(recipe, dict(schema=("source_literal_creations_v1" if combined else
                              "source_literal_constant_tensor_inputs_v1"), operations=indices))
    image = directory / "literal-ports.ttnn"
    done = subprocess.run([tool["path"], module["image"]["path"], str(image), str(recipe)],
                          capture_output=True, text=True, timeout=60, check=False)
    if done.returncode:
        raise ValueError("Original creator relocation failed: " + done.stderr[-4000:])
    proof = json.loads(done.stdout)
    if (proof.get("all_original_payload_bytes_preserved") is not True
            or [row["operation"] for row in proof["creations"]] != indices):
        raise ValueError("Creator relocation changed its original payload or creation order")
    return image, proof


def _prepare_module(module, directory, tools, *, metadata_environment, device_bf16=False):
    for key in ("image", "metadata"):
        if digest(module[key]["path"]) != module[key]["sha256"]:
            raise ValueError("Original numerical image/metadata changed before literal lifting")
    old = json.loads(Path(module["metadata"]["path"]).read_text())
    # The original prefix linker omits the public flag from expected metadata.
    # As in the original Full preparer, spell out the FlatBuffer default.
    for root in old["programs"]:
        root.setdefault("private", False)
    operations = old["programs"][0]["operations"]
    combined = CREATOR_TOOL in tools["helpers"]
    optional = {i for i, op in enumerate(operations) if combined and device_bf16
                and _device_bf16_candidate(op)}
    indices = [i for i, op in enumerate(operations) if i in optional
               or (HOST_creation_operation(op) if combined else op["type_type"] == "ConstantOp")]
    if not indices:
        return None
    # The same source-preserving relocation, with raw table attributes.
    tool = tools["helpers"][CREATOR_TOOL if combined else TOOL]
    if digest(tool["path"]) != tool["sha256"]:
        raise ValueError("Original creator FlatBuffer relocation tool changed")
    directory.mkdir()
    image, proof = _relocate_creations(tool, module, directory, indices, combined=combined)
    changed_precision = {
        row["operation"] for row in proof["creations"] if row["operation"] in optional
        and (row["source_attributes"] & 0xffff or row["source_attributes"] & 0x7f800000 == 0x7f800000)
    }
    if changed_precision:
        excluded = directory / "unmodified-bf16-required"
        excluded.mkdir()
        (directory / "RECIPE.json").rename(excluded / "RECIPE.json")
        image.rename(excluded / image.name)
        _write(excluded / "RAW_ATTRIBUTE_PROOF.json", proof)
        indices = [i for i in indices if i not in changed_precision]
        if not indices:
            return None
        image, proof = _relocate_creations(tool, module, directory, indices, combined=combined)
    creations = []
    for index, row in zip(indices, proof["creations"], strict=True):
        attributes = row["source_attributes" if combined else "source_literal_bytes"]
        creations.append(source_creator_recipe(operations[index], attributes))
    new = _metadata(image, tools["helpers"]["metadata"], directory=directory, environment=metadata_environment)
    root = new["programs"][0]
    if (new["schema_hash"] != old["schema_hash"]
            or root["inputs"] != old["programs"][0]["inputs"] + [x["source_output"] for x in creations]
            or root["outputs"] != old["programs"][0]["outputs"]
            or root["operations"] != [x for i, x in enumerate(operations) if i not in indices]
            or new["programs"][1:len(old["programs"])] != old["programs"][1:]
            or new["programs"][proof["original_root_program"]] != old["programs"][0]):
        raise ValueError("Creator relocation changed a retained operation, port or private function")
    for creation, row in zip(creations, proof["creations"], strict=True):
        source = new["programs"][row["source_creation_program"]]
        if (source["inputs"] != [] or source["outputs"] != [creation["source_output"]]
                or source["operations"] != [operations[row["source_device_operation_index"]],
                                            creation["source_operation"]]):
            raise ValueError("Original source creation program was not preserved")
        if creation["initializer_kind"] == "source_declared_literal_tensor_v1":
            blob = directory / ("LITERAL_"+str(row["operation"])+".bin")
            with blob.open("xb") as stream:
                stream.write(bytes(creation["source_operation"]["type"]["input"]))
                stream.flush(); os.fsync(stream.fileno())
            creation["literal_blob"] = _pin(blob)
        creation.update({k:v for k,v in row.items() if k not in ("source_literal_bytes", "source_attributes")})
    metadata = directory / "METADATA.json"
    _write(metadata, new)
    proof_path = directory / "LITERAL_PROOF.json"
    _write(proof_path, dict(**{k:v for k,v in proof.items() if k != "creations"},
        creations=[{k:v for k,v in row.items() if k != "source_literal_bytes"
                    and not (k == "source_attributes" and isinstance(v,list))} for row in proof["creations"]],
        original_image=module["image"], original_metadata=module["metadata"],
        exact_relocation_tool=tool, retained_noncreation_operations_and_all_original_payload_exact=True))
    return dict(original_module=deepcopy(module), creations=creations, literal_proof=_pin(proof_path),
        image=dict(binary_id=module["image"]["binary_id"], **_pin(image)), metadata=_pin(metadata))


def creator_initializer(creation, module):
    kind = creation["initializer_kind"]
    common = dict(kind=kind, offset=0, bytes=creation["bytes"], shape=creation["shape"],
        data_type_enum=creation["data_type_enum"], itemsize=creation["itemsize"],
        source_operation=creation["source_operation"], source_module=module["original_module"],
        literal_module_proof=module["literal_proof"])
    if kind == "source_declared_literal_tensor_v1":
        return dict(common, origin="EXACT_TYPED_SOURCE_CONSTANT_BYTES;NO_CAPTURED_TRAINING_VALUES",
            source_protocol=CONTRACT, literal_blob=creation["literal_blob"],
            raw_FlatBuffer_bytes_are_authority=True)
    if kind == "source_declared_integer_arange_v1":
        return dict(common, origin="EXACT_SOURCE_DECLARED_INTEGER_CREATION;NO_CAPTURED_TRAINING_VALUES",
            source_protocol="SOURCE_INT32_ARANGE_PORTS_V1", start=creation["start"], end=creation["end"],
            step=creation["step"], count=creation["count"],
            all_original_floating_operations_and_payloads_literal=True,
            raw_FlatBuffer_integer_attributes_are_authority=True,source_FP32_bits=creation["source_FP32_bits"])
    if kind == "zero":
        return dict(common, origin="ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS",
                    source_protocol=COMPLETE_TILE_ZERO, source_FP32_bits=creation["source_FP32_bits"])
    bf16 = kind == "source_declared_bf16_full_v1"
    return dict(common, origin=("EXACT_SOURCE_BF16_FULL;NO_CAPTURED_TRAINING_VALUES" if bf16 else
                                "EXACT_SOURCE_FP32_FULL;NO_CAPTURED_TRAINING_VALUES"),
        source_protocol="SOURCE_SDK_BF16_FULL_PORTS_V1" if bf16 else "SOURCE_SDK_FP32_FULL_PORTS_V1",
        bits=creation["bits"], raw_FlatBuffer_bits_are_authority=True,
        all_noncreation_arithmetic_and_original_payload_literal=True,
        **({k:creation[k] for k in ("source_FP32_bits", "source_FP32_literal_exactly_representable_as_BF16")} if bf16 else {}))


def _bind_identical_relocation(prepared, module, directory):
    """Share immutable relocated bytes while retaining the actual source instance."""
    for key in ("image", "metadata"):
        original = prepared["original_module"][key]
        actual = module[key]
        if actual["sha256"] != original["sha256"]:
            raise ValueError("Literal module changed before identical relocation reuse")
        if actual["path"] != original["path"] and digest(actual["path"]) != actual["sha256"]:
            raise ValueError("Identical literal source bytes did not reverify")
    original_proof = prepared["literal_proof"]
    proof_path = Path(original_proof["path"])
    if digest(proof_path) != original_proof["sha256"]:
        raise ValueError("Original literal relocation proof changed")
    proof = json.loads(proof_path.read_text())
    proof.update(original_image=module["image"], original_metadata=module["metadata"])
    directory.mkdir()
    rebound = directory / "LITERAL_PROOF.json"
    _write(rebound, proof)
    return dict(prepared, original_module=deepcopy(module), literal_proof=_pin(rebound),
                image=dict(prepared["image"], binary_id=module["image"]["binary_id"]))


def bind_literal_modules(program, selected):
    """Existing typed creator/conversion/reset ABI, separately owned per call."""
    if not selected:
        return program
    p = deepcopy(program)
    if any(k in p for k in ("device_schedule", "experimental_adaptive_L1_workspace", "experimental_owned_forward")):
        raise ValueError("Literal inputs must be bound before ownership, phase, L1 and device planning")
    for module in p["modules"]:
        bid = module["image"]["binary_id"]
        if bid in selected:
            if module != selected[bid]["original_module"]:
                raise ValueError("Source literal module identity changed")
            module.update(image=selected[bid]["image"], metadata=selected[bid]["metadata"])
    label = max(p["cell_labels"] + [row["label"] for row in p["layouts"]]) + 1
    maps, patches = {}, []
    for block, events in program["blocks"].items():
        out, mapping = [], {}
        for index, event in enumerate(events):
            mapping[str(index)] = len(out)
            current = deepcopy(event)
            bid = current.get("binary_id")
            if current["kind"] == "submit" and bid in selected:
                if current["program"] != 0:
                    raise ValueError("Original literal relocation only proves root program0")
                module = selected[bid]
                additions = []
                provenance = {"source_call": event["source_call"]} if "source_call" in event else {}
                for creation in module["creations"]:
                    host, device, layout = label, label+1, label+2
                    label += 3
                    if label >= 2**64:
                        raise ValueError("Literal cell label overflow")
                    key = f"source_constant_tensor_{bid}_{module['original_module']['image']['sha256']}_{creation['operation']}"
                    definition = creator_initializer(creation, module)
                    previous = p["initializers"].setdefault(key, definition)
                    if previous != definition:
                        raise ValueError("Conflicting literal initializer authority")
                    stride = [math.prod(creation["shape"][i+1:]) for i in range(len(creation["shape"]))]
                    out.append(dict(kind="create_borrowed_host", inputs=[], outputs=[host],
                        shape=creation["shape"], stride=stride, itemsize=creation["itemsize"],
                        data_type_enum=creation["data_type_enum"], bytes=creation["bytes"],
                        initializer=key, **provenance))
                    out.append(dict(kind="toLayout", inputs=[host], outputs=[device], layout=layout,
                        retain_option=1, **provenance))
                    current["inputs"].append(device)
                    p["cell_labels"].extend([host, device])
                    p["layouts"].append(dict(binary_id=bid, program=0, port=creation["new_input_port"], label=layout))
                    additions.append(dict(host=host, device=device, layout=layout, initializer=key))
                patches.append(dict(block=block, original_event=index, candidate_event=len(out),
                                    additions=additions, **provenance))
            out.append(current)
        mapping[str(len(events))] = len(out)
        maps[block] = mapping
        p["blocks"][block] = out
    for block, index in program["completion_indices"].items():
        p["completion_indices"][block] = maps[block][str(index)]
    for phase in ("startup", "cycle"):
        for row in p["variant_schedule"][phase]:
            row["completion_index"] = maps[row["block"]][str(row["completion_index"])]
    p["experimental_source_literal_tensor_inputs"] = dict(contract=CONTRACT, patches=patches,
        all_noncreation_arithmetic_and_original_payload_literal=True,
        distinct_original_callsite_owners=True, no_alias_or_readonly_credit=True,
        reset_inside_device_epoch=True, generation_and_completion_protocol_unchanged=True,
        transport_images_derived_original_numerical_operations_unchanged=True,
        derived_FlatBuffer_container_bytes_changed=True,original_source_images_modified=False,
        original_operation_tables_and_embedded_payloads_byte_exact=True,
        independently_numerical_or_physical_qualified=False)
    kinds = {row["kind"] for row in p["initializers"].values()}
    if "source_declared_integer_arange_v1" in kinds:
        p["experimental_source_literal_integer_inputs"] = dict(contract="SOURCE_INT32_ARANGE_PORTS_V1",
            all_original_floating_operations_and_payloads_literal=True,
            raw_FlatBuffer_integer_attributes_are_authority=True,no_alias_or_readonly_credit=True)
    for name, kind, contract in (("fp32", "source_declared_fp32_full_v1", "SOURCE_SDK_FP32_FULL_PORTS_V1"),
                                 ("bf16", "source_declared_bf16_full_v1", "SOURCE_SDK_BF16_FULL_PORTS_V1")):
        if kind in kinds:
            p["experimental_source_literal_"+name+"_inputs"] = dict(contract=contract,
                all_noncreation_arithmetic_and_original_payload_literal=True,
                raw_FlatBuffer_bits_are_authority=True,no_alias_or_readonly_credit=True)
    return p


def hoist_source_literal_constants(program, *, directory, tools, profile=None, device_bf16=False,
                                   original_recorded_full=None, original_initialization_images=(),
                                   original_BF16_images=None):
    """Opt-in prepared-tool pass; current accepted paths remain unchanged."""
    if TOOL not in tools.get("helpers", {}) and CREATOR_TOOL not in tools.get("helpers", {}):
        if original_recorded_full is not None or original_initialization_images or original_BF16_images:
            raise ValueError("Original bounded recording requires the typed creation helper")
        return program
    active = {(op["binary_id"], op["program"]) for block in program["blocks"].values()
              for op in block if op["kind"] == "submit"}
    combined = CREATOR_TOOL in tools["helpers"]
    selected_operation = HOST_creation_operation if combined else lambda op: op["type_type"] == "ConstantOp"
    before_census = source_creator_census(program) if combined else None
    required_modules = ({row["binary"] for row in before_census["unprotected_record_HOST_creation_sites"]
                         if row["program"] == 0} if combined else set())
    recorded_modules = {op["binary_id"] for block, operations in program["blocks"].items()
                        if block not in ("initialization", "finalization")
                        for op in operations if op["kind"] == "submit" and op["program"] == 0}
    original_BF16_images = original_BF16_images or {}
    if original_BF16_images and not combined:
        raise ValueError("Original BF16 owner selection requires the typed creation helper")
    selected_bf16 = set()
    handler_contract = verify_creation_handler_contract() if combined else None
    retained = []
    initialization_fp32 = set()
    if original_recorded_full is not None:
        if not combined:
            raise ValueError("Original bounded recording requires the typed creation helper")
        matching = [row for row in program["modules"]
                    if row["image"]["sha256"] == original_recorded_full["image_sha256"]]
        if len(matching) != 1:
            raise ValueError("Original recorded Full must be the exact complete numerical image")
        module, = matching
        binary = module["image"]["binary_id"]
        if digest(module["image"]["path"]) != module["image"]["sha256"]:
            raise ValueError("Original recorded Full image changed")
        retained = [dict(binary=binary, program=0, operation=original_recorded_full["operation"], kind="FullOp")]
        sites = [row for row in before_census["unprotected_record_HOST_creation_sites"] if row["binary"] == binary]
        if sites != retained:
            raise ValueError("Original recorded Full has different creation sites")
        required_modules.remove(binary)
    if original_recorded_full is not None or original_initialization_images:
        if not combined:
            raise ValueError("Original initialization requires the typed creation helper")
        initialization = {op["binary_id"] for op in program["blocks"]["initialization"]
                          if op["kind"] == "submit" and op["program"] == 0}
        # The original Full preparer includes typed FP32 literals in initialization.
        initialization_fp32 = {row["binary"] for row in before_census["prelaunch_only_HOST_creation_sites"]
                               if row["binary"] in initialization and row["program"] == 0
                               and row["kind"] in ("FullOp", "NamedFullOp")}
        if original_initialization_images:
            original_hashes = set(original_initialization_images)
            matched = {module["image"]["binary_id"]: module["image"]["sha256"]
                       for module in program["modules"] if module["image"]["binary_id"] in initialization_fp32
                       and module["image"]["sha256"] in original_hashes}
            if set(matched.values()) != original_hashes:
                raise ValueError("Original FP32 initialization image cohort changed")
            initialization_fp32 = set(matched)
    if combined and any(row["program"] != 0 for row in before_census["unprotected_record_HOST_creation_sites"]):
        raise ValueError("Nested HOST creation needs source-preserving callee port propagation")
    chosen = {}
    identical_relocations = {}
    metadata_environment = None
    directory = Path(directory)
    for module in program["modules"]:
        bid = module["image"]["binary_id"]
        selected = [index for binary, index in active if binary == bid]
        if not selected:
            continue
        source_hash = module["image"]["sha256"]
        expected_bf16 = original_BF16_images.get(source_hash)
        if (combined and bid not in required_modules and bid not in initialization_fp32
                and not device_bf16 and expected_bf16 is None):
            continue
        document = json.loads(Path(module["metadata"]["path"]).read_text())
        if not combined and any(any(selected_operation(op) for op in document["programs"][i]["operations"])
               for i in selected if i != 0):
            raise ValueError("Nested ConstantOp needs source-preserving callee port propagation")
        operations = document["programs"][0]["operations"]
        lift_device = (combined and (device_bf16 or expected_bf16 is not None)
                       and bid in recorded_modules and set(selected) == {0}
                       and any(_device_bf16_candidate(op) for op in operations))
        if expected_bf16 is not None and not lift_device:
            raise ValueError("Original BF16 literal owner is incompatible with the current execution")
        lift_initialization = bid in initialization_fp32 and all(
            op["type_type"] in ("FullOp", "NamedFullOp") and op["type"].get("dtype") == "Float32"
            for op in operations if HOST_creation_operation(op))
        if combined and bid not in required_modules and not lift_device and not lift_initialization:
            continue
        if 0 not in selected or (not lift_device and not any(selected_operation(op) for op in operations)):
            continue
        directory.mkdir(exist_ok=True)
        if metadata_environment is None:
            metadata_environment = metadata_worker_environment(profile)
        destination = directory / ("module-" + str(bid))
        identity = source_hash, module["metadata"]["sha256"], lift_device
        prior = identical_relocations.get(identity)
        if prior is None:
            lifted = _prepare_module(module, destination, tools, metadata_environment=metadata_environment,
                                     device_bf16=lift_device)
            if lifted is not None:
                identical_relocations[identity] = lifted
        else:
            lifted = _bind_identical_relocation(prior, module, destination)
        if lifted is not None:
            chosen[bid] = lifted
        if expected_bf16 is not None:
            if lifted is None or lifted["image"]["sha256"] != expected_bf16:
                raise ValueError("Original BF16 literal owner did not reproduce its exact image")
            selected_bf16.add(source_hash)
    if selected_bf16 != original_BF16_images.keys():
        raise ValueError("Original BF16 literal owner cohort is incomplete")
    result = bind_literal_modules(program, chosen)
    if original_initialization_images and not initialization_fp32 <= chosen.keys():
        raise ValueError("Original FP32 initialization inputs did not bind")
    if combined:
        after_census = before_census if result is program else source_creator_census(result)
        if after_census["unprotected_record_HOST_creation_sites"] != retained:
            raise ValueError("Unlowered HOST creation remains on an unprotected record-time path")
        relocated_device_literals = sum(_device_bf16_candidate(row["source_operation"])
                                        for module in chosen.values() for row in module["creations"])
        result["source_HOST_creation_lowering"] = dict(
            contract="QUALIFIED_SDK_CREATION_EFFECTS_AND_SOURCE_LITERAL_PORTS_V1",
            qualified_SDK_handlers=handler_contract,before=before_census,after=after_census,
            original_device_Full_and_undefined_Empty_operations_unchanged=not relocated_device_literals,
            exact_device_BF16_literals_relocated=relocated_device_literals,
            remaining_reachable_HOST_creators=len(after_census["HOST_creation_sites"]),
            remaining_unprotected_record_HOST_creators=len(retained),
            preserved_cached_initialization_HOST_creators=len(after_census["protected_cached_HOST_creation_sites"]),
            preserved_prelaunch_only_HOST_creators=len(after_census["prelaunch_only_HOST_creation_sites"]),
            new_numerical_or_physical_acceptance=False)
        if retained:
            result["source_HOST_creation_lowering"]["original_paged_recorded_Full"] = dict(
                original_recorded_full, site=retained[0])
    return result


def literal_input_closure(program):
    """Actual literal blobs and proof/original image dependencies, never guesses."""
    result = {}
    for recipe in program.get("initializers", {}).values():
        if recipe.get("kind") not in ("source_declared_literal_tensor_v1", "source_declared_integer_arange_v1",
                "source_declared_bf16_full_v1", "source_declared_fp32_full_v1") and not (
                    recipe.get("kind") == "zero" and recipe.get("source_protocol") == COMPLETE_TILE_ZERO):
            continue
        for item in (*([recipe["literal_blob"]] if "literal_blob" in recipe else []), recipe["literal_module_proof"],
                     recipe["source_module"]["image"], recipe["source_module"]["metadata"]):
            if digest(item["path"]) != item["sha256"]:
                raise ValueError("Source literal closure changed before launch")
            result[item["path"]] = item["sha256"]
    return result
