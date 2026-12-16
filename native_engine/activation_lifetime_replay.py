"""Replay pure, exported TTNN values at their actual adjoint consumers.

Keep the compiled forward untouched. A replay image is the original binary
with three *shorter* vectors on the public program. All the numerical tables,
constant programs and layouts are the compiler's bytes. No RNG or projection
is evaluated twice. Placement still requires an entirely new SDK recording.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct

KEY = "deferred_activation_replay"
CONTRACT = "LITERAL_TTNN_EXPORTED_ACTIVATION_REPLAY_V1"


def _checked(ref):
    raw = Path(ref["path"]).read_bytes()
    if sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("Changed replay dependency")
    return raw


def _slice(data, program, indices, source, outputs):
    """Restrict existing nonempty offset vectors without moving their targets."""
    result = bytearray(data)
    def integer(pos):
        return struct.unpack_from("<I", data, pos)[0]
    def target(pos):
        value = pos + integer(pos)
        if value <= pos or value >= len(data):
            raise ValueError("Bad table offset")
        return value
    def field(obj, slot):
        table = obj - struct.unpack_from("<i", data, obj)[0]
        if table < 0 or struct.unpack_from("<H", data, table)[0] < slot+2:
            raise ValueError("Bad qualified TTNN vtable")
        offset = struct.unpack_from("<H", data, table+slot)[0]
        if not offset:
            raise ValueError("Missing TTNN vector")
        return target(obj+offset)
    if data[8:12] != b"TTNN" or integer(0) != len(data)-4:
        raise ValueError("Not an original size-prefixed TTNN binary")
    # qualified_schema_ordered_002.h, TTNNBinary::VT_PROGRAMS / Program.
    programs = field(target(4), 14)
    public = target(programs+4)
    touched = set()
    for slot, items, positions in ((6, "inputs", [source]), (8, "outputs", outputs), (10, "operations", indices)):
        pos = field(public, slot)
        n = integer(pos)
        if (n != len(program[items]) or not positions or positions != sorted(set(positions))
                or positions[0] < 0 or positions[-1] >= n):
            raise ValueError("Replay public ABI differs from the compiled TTNN table")
        edits = [len(positions)]
        for j, index in enumerate(positions):
            offset = target(pos+4+4*index) - (pos+4+4*j)
            if offset < 4:
                raise ValueError("Invalid replay table reference")
            edits.append(offset)
        for j, value in enumerate(edits):
            address = pos+4*j
            if address in touched:
                raise ValueError("Shared vector header cannot be restricted")
            touched.add(address)
            struct.pack_into("<I", result, address, value)
    return bytes(result)


def _references(value, ids):
    if isinstance(value, list):
        return any(_references(x, ids) for x in value)
    if isinstance(value, dict):
        return value.get("global_id") in ids or any(_references(x, ids) for x in value.values())
    return False


def _scope(programs):
    """Find an explicit, single-source BF16 unary DAG in the public module."""
    doc = programs[0]
    ops = doc["operations"]
    outputs = {x["global_id"]: i for i, x in enumerate(doc["outputs"])}
    inputs = {x["global_id"]: i for i, x in enumerate(doc["inputs"])}
    if (len(outputs) != len(doc["outputs"]) or len(inputs) != len(doc["inputs"])
            or doc["private"] or not ops or ops[0]["type_type"] != "GetDeviceOp"):
        return None
    # Admit only deterministic, out-of-place elementwise edges. Arbitrary
    # generic ops in the parent (including dropout) are outside the slice.
    closed, outside = {}, set()
    for i, entry in enumerate(ops):
        kind, attrs = entry["type_type"], entry["type"]
        if kind == "LoadCachedOp" and not attrs["inputs"] and len(attrs["outputs"]) == 1:
            out, = attrs["outputs"]
            literal = programs[attrs["program_idx"]]
            if (out["desc"]["shape"] == [1, 1] and attrs.get("program_hash")
                    and literal["private"] and not literal["inputs"] and len(literal["outputs"]) == 1
                    and literal["outputs"][0]["desc"] == out["desc"]
                    and [x["type_type"] for x in literal["operations"]] == ["GetDeviceOp", "FullOp"]):
                closed[out["global_id"]] = (set(), {i})
        if kind == "EltwiseUnaryOp" and attrs["type"] in {"Gelu", "Tanh"} and attrs["params_type"] == "NONE":
            args = [attrs["in"]]
        elif kind == "EltwiseBinaryCompositeScalarOp" and attrs["type"] == "PowScalar" and attrs["rhs_type"] == "FP":
            args = [attrs["lhs"]]
        elif (kind == "EltwiseBinaryOp" and attrs["type"] in {"Add","Multiply"}
              and attrs["output_dtype"] == "BFloat16"):
            args = [attrs["lhs"],attrs["rhs"]]
        else:
            continue
        ref = attrs["out"]
        layout = ref["desc"]["layout"]["memory_desc"]
        if (layout.get("data_type") != "BFloat16" or layout.get("memory_config") !=
                dict(buffer_type="DRAM", tensor_memory_layout="Interleaved")):
            continue
        leaves, schedule = set(), {i}
        for arg in args:
            gid = arg["global_id"]
            if gid in closed:
                dependencies, earlier = closed[gid]
                leaves.update(dependencies)
                schedule.update(earlier)
            elif gid in outputs and gid in inputs and arg == doc["outputs"][outputs[gid]] == doc["inputs"][inputs[gid]]:
                leaves.add(gid)
            else:
                break
        else:
            gid = ref["global_id"]
            if gid in inputs or gid in closed:
                outside.add(gid)
            else:
                closed[gid] = leaves, schedule
    groups = defaultdict(list)
    for ref in doc["outputs"]:
        gid = ref["global_id"]
        if gid not in closed or gid in outside:
            continue
        leaves, schedule = closed[gid]
        if len(leaves) != 1:
            continue
        last = ops[max(schedule)]
        if last["type_type"] == "EltwiseUnaryOp" and last["type"]["out"] == ref:
            source, = leaves
            if doc["outputs"][outputs[source]]["desc"] == ref["desc"]:
                groups[source].append(gid)
    if len(groups) != 1:
        return None
    (source, derived), = groups.items()
    selected = {0}
    for gid in derived:
        selected.update(closed[gid][1])
    # Preserve all explicit frees in the selected subgraph, never a forced
    # deallocation, external owner or an operation on a different generation.
    local = set()
    for i in sorted(selected-{0}):
        obj = ops[i]["type"]
        gid = (obj["outputs"][0] if "outputs" in obj else obj["out"])["global_id"]
        if gid in outside or gid in local:
            return None
        local.add(gid)
    for i, op in enumerate(ops):
        obj = op["type"]
        if op["type_type"] == "DeallocateOp" and obj["in"]["global_id"] in local:
            if obj["force"] or obj["in"]["global_id"] in derived:
                return None
            selected.add(i)
    # A DPS consumer can read a derived tensor as A/B but cannot target
    # it. Reject unknown readers, aliases, additional writes or side effects.
    first_math = min(i for i in selected if ops[i]["type_type"].startswith("Eltwise"))
    protected = local | {source}
    for i in range(first_math, len(ops)):
        if i in selected:
            continue
        item = ops[i]
        args = item["type"]
        if item["type_type"] in {"MatmulOp", "LinearOp"}:
            args = {k: v for k, v in args.items() if k not in {"a", "b", "bias"}}
        if _references(args, protected):
            return None
    return dict(indices=sorted(selected), source=inputs[source], retained=outputs[source],
                outputs=sorted(outputs[g] for g in derived))


def _has_retirement_boundary(boundaries, producer, consumer):
    """The controller drains prior queue owners before replay at each cut."""
    from bisect import bisect_right

    index = bisect_right(boundaries, producer)
    return index < len(boundaries) and boundaries[index] <= consumer


def select(program, folder, *, verify=False):
    from .attention_statistics_rematerialization import observer_labels
    variants = program.get("variant_schedule", {})
    if ("public_training_contract" not in program or "direct_placement_scope" not in program
            or program["device_schedule"]["mode"] != "full_step_resident"
            or variants.get("startup") or len(variants.get("cycle", [])) != 1
            or program.get("trace_replay") is not False or any(x in program for x in (
                "geometry_variants","checkpoint_schedule","public_input_transport","evaluation_schedule",
                "first_gradient_observation","source_execution_variants","terminal_evaluation"))):
        return None
    external = observer_labels(program)
    if external is None:
        return None
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    reserved = set(external)
    for variant in variants["cycle"]:
        for field in ("bindings", "entry_bindings"):
            reserved.update(row["source"] for row in variant[field] if row["kind"] == "cell")
    specs, images, blocks = {}, {}, {}
    for name in ("first", variants["cycle"][0]["block"]):
        code = program["blocks"][name]
        phases = {x["phase"]: x for x in program["direct_physical_boundaries"]["phase_partitions"][name]}
        if not {"forward", "backward_with_rematerialization"} <= phases.keys():
            return None
        backward = phases["backward_with_rematerialization"]
        pinned = reserved | set(program["completion_keep_cells"].get(name, []))
        reads, writes = defaultdict(list), defaultdict(list)
        for i, op in enumerate(code):
            for c in op["inputs"]:
                reads[c].append(i)
            for c in op["outputs"]:
                writes[c].append(i)
        regions = []
        boundaries = sorted(point["before_event"] for point in
                            program.get("owner_completion_retirement", {}).get("points", ())
                            if point["block"] == name)
        for i, op in enumerate(code[:phases["forward"]["end_event_exclusive"]]):
            if op["kind"] != "submit" or op["program"] != 0 or len(op["outputs"]) < 2:
                continue
            mod = modules[op["binary_id"]]
            key = mod["image"]["sha256"], mod["metadata"]["sha256"]
            if key not in specs:
                specs[key] = _scope(json.loads(_checked(mod["metadata"]))["programs"])
            scope = specs[key]
            if not scope:
                continue
            source = op["outputs"][scope["retained"]]
            derived = [op["outputs"][q] for q in scope["outputs"]]
            cells = [source, *derived]
            if (len(set(cells)) != len(cells) or pinned.intersection(cells)
                    or any(writes[c] != [i] or not reads[c] or reads[c][0] < backward["start_event"]
                           or reads[c][-1] >= backward["end_event_exclusive"] for c in cells)):
                continue
            before = min(reads[c][0] for c in cells)
            # Removing r.cells does not retire the producer's r.keep() owners.
            # Replaying in that same queue interval would retain *both* copies.
            # Leave the original outputs live and keep their ordinary readers.
            if not _has_retirement_boundary(boundaries, i, before):
                continue
            alias = op["inputs"][scope["source"]]
            if (alias in pinned or op["inputs"].count(alias) != 1
                    or any(i < at < before for at in reads[alias] + writes[alias])):
                continue
            if key[0] not in images:
                doc = json.loads(_checked(mod["metadata"]))["programs"][0]
                data = _slice(_checked(mod["image"]), doc, scope["indices"], scope["source"], scope["outputs"])
                sha = sha256(data).hexdigest()
                path = Path(folder)/("activation-"+sha+".ttnn")
                if verify or path.exists():
                    if path.read_bytes() != data:
                        raise ValueError("Activation replay bytes changed")
                else:
                    with path.open("xb") as h:
                        h.write(data)
                images[key[0]] = dict(path=str(path),sha256=sha,metadata=key[1],scope=scope)
            if images[key[0]]["metadata"] != key[1]:
                raise ValueError("Ambiguous compiler metadata for replay")
            regions.append(dict(producer=i, original=op["binary_id"], parent=key[0], source=source,
                                outputs=derived, replay_before=before))
        if not regions:
            return None
        blocks[name] = regions
    return dict(contract=CONTRACT, blocks=blocks, images=images)


def verify(program):
    from .original_optimizer_loader import original_scope
    parent = dict(program)
    policy = parent.pop(KEY)
    folders = {Path(r["path"]).parent for r in policy["images"].values()}
    with original_scope(program.get("original_optimizer_resources")):
        if len(folders) != 1 or policy != select(parent, folders.pop(), verify=True):
            raise ValueError("Activation replay changed generation, image or lifetime")


def verify_lifetimes(program, snapshot):
    """Require fresh result owners and an undisturbed input through replay.

    Rely on physical generations, never on equality of recycled addresses.
    The same checks run before approving fixed addresses. The bound native
    controller rechecks the exact receipt stream against this approval.
    """
    positions = defaultdict(list)
    aliases = defaultdict(list)
    retired = {}
    for index, row in enumerate(snapshot["allocation_receipts"]):
        kind, block, _, event, binary, slot, generation = row[:7]
        if kind == 1:
            retired[generation] = index
        if kind == 2 and generation:
            label = program["cell_labels"][slot]
            positions[block, event, label].append((index, generation, binary))
            aliases[generation].append((index, event, label))
    for name, rows in program[KEY]["blocks"].items():
        block = snapshot["allocation_receipt_blocks"][name]
        for item in rows:
            producer, before = item["producer"], item["replay_before"]
            source = item["source"]
            def initial(label):
                entries = positions[block, producer, label]
                if len(entries) != 1 or entries[0][2] != item["original"]:
                    raise ValueError("Unresolved activation allocation")
                return entries[0]
            start, owner, _ = initial(source)
            reads = positions[block, before, source]
            if not reads or reads[0][1] != owner or any(
                    start < i < reads[0][0] and event != producer
                    for i, event, _ in aliases[owner]):
                raise ValueError("Activation operand acquired an intervening consumer or write")
            used = {owner}
            for label in item["outputs"]:
                _, previous, _ = initial(label)
                new = positions[block, before, label]
                if (not new or previous in used or new[0][1] in used or new[0][1] == previous
                        or new[0][2] != reads[0][2] or previous not in retired
                        or retired[previous] >= reads[0][0] or len(aliases[previous]) != 1):
                    raise ValueError("Replayed tensor did not retire or lacks an independent generation")
                used.update((previous, new[0][1]))
