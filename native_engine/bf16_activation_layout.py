"""Keep a private BF16 activation tiled across its forward and backward ports."""

from collections import defaultdict
from math import prod

from .bf16_loss_layout import _refs
from .bf16_shared_slice_layout import _protected_cells
from .compiled_tensor_effects import summarize
from .structural import module_documents


def _pointwise_only(root, port):
    incoming, tiled = port["input"], port["target"]
    shape = port["shape"]
    if len(shape) != 2 or prod(shape) % (32 * 32 * 8):
        return False
    ids = {incoming["global_id"], tiled["global_id"]}
    if len(ids) != 2 or ids & _refs(root["outputs"]):
        return False
    reads = 0
    for index, op in enumerate(root["operations"]):
        args = op["type"]
        if index == port["conversion"] or not ids & _refs(args):
            continue
        if (op["type_type"] == "DeallocateOp"
                and args in (dict(force=False, **{"in": incoming}), dict(force=False, **{"in": tiled}))):
            continue
        if (op["type_type"] == "EltwiseBinaryOp" and index > port["conversion"]
                and tiled in (args.get("lhs"), args.get("rhs"))
                and incoming["global_id"] not in _refs(args)
                and not ids & _refs({k: v for k, v in args.items() if k not in ("lhs", "rhs")})):
            reads += 1
        else:
            return False
    return bool(reads)


def _private_publication(docs, block, seed, source, producer_index, users, protected):
    for user in users[seed]:
        event = block[user]
        if event["kind"] != "submit" or event["inputs"].count(seed) != 1:
            return False
        root = docs[event["binary_id"]]["programs"][event["program"]]
        input_origin = ("arg", event["inputs"].index(seed))
        try:
            effects = summarize(root, {})
        except (AssertionError, KeyError):
            return False
        exports = {cell for cell, origins in zip(event["outputs"], effects["results"], strict=True)
                   if input_origin in origins}
        if user == producer_index:
            if source not in exports:
                return False
            exports.remove(source)
        if any(cell in protected or users[cell] for cell in exports):
            return False
    return True


def _site(program, docs, block, index, op, port, proof, layouts, definitions, users, protected):
    converted = op["inputs"][port]
    if converted in protected or users[converted] != [index] or len(definitions[converted]) != 1:
        return None
    cut, = definitions[converted]
    binding = block[cut]
    if binding["kind"] != "toLayout" or binding["retain_option"] != 1 or cut >= index:
        return None
    label = binding["layout"]
    layout = layouts[label]
    if (layout["binary_id"], layout["program"], layout["port"]) != (op["binary_id"], 0, port):
        return None
    source, = binding["inputs"]
    if source in protected or users[source] != [cut] or len(definitions[source]) != 1:
        return None
    producer_index, = definitions[source]
    producer = block[producer_index]
    if producer["kind"] != "submit" or producer_index >= cut:
        return None
    forward = docs[producer["binary_id"]]["programs"][producer["program"]]
    publication = forward["outputs"][producer["outputs"].index(source)]
    expected = proof["target"]["desc"]
    if publication["desc"] != expected:
        return None
    seed_ports = [i for i, entry in enumerate(forward["inputs"]) if entry == publication]
    if len(seed_ports) != 1:
        return None
    seed = producer["inputs"][seed_ports[0]]
    if (seed in protected or len(definitions[seed]) != 1
            or any(user > producer_index for user in users[seed])):
        return None
    seed_index, = definitions[seed]
    seed_op = block[seed_index]
    if seed_index >= producer_index or seed_op["kind"] != "toLayout" or seed_op["retain_option"] != 1:
        return None
    seed_layout = layouts[seed_op["layout"]]
    seed_type = docs[seed_layout["binary_id"]]["programs"][seed_layout["program"]]["inputs"][seed_layout["port"]]
    if seed_type["desc"] != expected:
        return None
    host, = seed_op["inputs"]
    if host in protected or len(definitions[host]) != 1 or users[host] != [seed_index]:
        return None
    factory_index, = definitions[host]
    factory = block[factory_index]
    if (factory_index >= seed_index or factory["kind"] not in ("create_borrowed_host", "create_owned_host")
            or factory["data_type_enum"] != 2 or factory["shape"] != expected["shape"]
            or program["initializers"].get(factory.get("initializer"), {}).get("kind")
            != "source_defined_dense_identity_v1"):
        return None
    if not _private_publication(docs, block, seed, source, producer_index, users, protected):
        return None
    if any(event["kind"] not in ("toLayout", "create_borrowed_host", "create_owned_host")
           for event in block[cut + 1:index]):
        return None
    return dict(source=source, private_seed=seed, converted=converted, layout=label)


def select(program):
    """Require a tiled producer and private read-only use at every call site."""
    schedule = program["variant_schedule"]
    if ("direct_placement_scope" not in program or program["trace_replay"] is not False
            or program["no_physical_alias_or_readonly_credit"] is not True or schedule["startup"]
            or schedule.get("startup_final_bindings_by_step") or len(schedule["cycle"]) != 1
            or any(key in program for key in ("geometry_variants", "input_window_variants",
                    "checkpoint_schedule", "evaluation_schedule", "terminal_evaluation"))):
        return {}
    docs = module_documents(program)
    layouts = {row["label"]: row for row in program["layouts"]}
    protected = _protected_cells(program)
    from .normalization import _literal_creator_modules, select as normalize_ports

    literal = _literal_creator_modules(program)
    ports = {}
    for binary, doc in docs.items():
        sites, _ = normalize_ports(doc, preserve_literal_roots=binary in literal)
        if len(sites) == 1 and _pointwise_only(doc["programs"][0], sites[0]):
            ports[binary], = sites
    selections = defaultdict(list)
    calls = defaultdict(int)
    layout_uses = defaultdict(int)
    for name, block in program["blocks"].items():
        definitions, users = defaultdict(list), defaultdict(list)
        for index, op in enumerate(block):
            for cell in op["outputs"]:
                definitions[cell].append(index)
            for cell in op["inputs"]:
                users[cell].append(index)
            if op["kind"] == "toLayout":
                layout_uses[op["layout"]] += 1
        for index, op in enumerate(block):
            if op["kind"] != "submit" or op["binary_id"] not in ports:
                continue
            binary = op["binary_id"]
            calls[binary] += 1
            if op["program"] != 0:
                continue
            proof = ports[binary]
            site = _site(program, docs, block, index, op, proof["port"], proof, layouts,
                         definitions, users, protected)
            if site is not None:
                selections[binary].append(dict(block=name, **site))
    result = {}
    for binary, sites in selections.items():
        bound = defaultdict(int)
        for site in sites:
            bound[site["layout"]] += 1
        if len(sites) == calls[binary] and all(
                bound[label] == count for label, count in layout_uses.items()
                if (layouts[label]["binary_id"], layouts[label]["program"], layouts[label]["port"])
                == (binary, 0, ports[binary]["port"])):
            result[binary] = dict(port=ports[binary]["port"], caller_sites=sites)
    return result
