"""Reuse the original tile-only linker for an immutable Direct initialization port."""

import json
from pathlib import Path

from .structural import pin, read

PROOF = "direct_original_static_tile_initialization"
CONTRACT = "DIRECT_ORIGINAL_STATIC_TILE_INITIALIZATION_V1"
CREATOR_ORIGIN = "ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"


def selected_upload(program, *, weight="lm_head_weight", allow_padded_rows=False):
    """Resolve the one frozen projection initializer and all of its actual ports."""
    recipe = program["initializers"].get(weight)
    if (recipe is None or recipe.get("kind") != "CPU_creator_segment"
            or recipe.get("origin") != CREATOR_ORIGIN):
        return None
    init = program["blocks"]["initialization"]
    hosts = [op for op in init if op.get("initializer") == weight]
    if len(hosts) != 1:
        return None
    creator, = hosts
    if (creator["kind"] not in ("create_owned_host", "create_borrowed_host")
            or creator["inputs"] or len(creator["outputs"]) != 1
            or creator.get("data_type_enum") != 2 or creator.get("itemsize") != 2
            or len(creator["shape"]) != 2 or min(creator["shape"]) < 32
            or creator["shape"][1] % 32 or (not allow_padded_rows and creator["shape"][0] % 32)
            or creator["stride"] != [creator["shape"][1], 1] or creator["bytes"] != recipe["bytes"]):
        return None
    source, = creator["outputs"]
    uses = [(block, op) for block, body in program["blocks"].items()
            for op in body if source in op["inputs"]]
    if len(uses) != 1:
        return None
    (block, upload), = uses
    if (block != "initialization" or upload["kind"] != "toLayout"
            or upload["inputs"] != [source] or len(upload["outputs"]) != 1):
        return None
    cell, = upload["outputs"]
    exposed_ports = set()
    for name, body in program["blocks"].items():
        for op in body:
            if cell in op["inputs"]:
                if name == "initialization" or op["kind"] != "submit" or op["program"] != 0:
                    return None
                exposed_ports.update((op["binary_id"], index)
                                     for index, label in enumerate(op["inputs"]) if label == cell)
    return (creator, upload, exposed_ports) if exposed_ports else None


def bind_fixed_pressure_clock(program):
    """Use the original fixed invocation clock on the compiled Tile32 pressure scope."""
    from tt_finetune.runtime.native_threefry_inputs import (
        DIRECT_CONTRACT, REGIME_PHASED_CONTRACT, direct_threefry_inputs, fixed_phased_identity,
    )
    from .preparation_lifetimes import STATIC_TILE_CONTRACTS
    from .source_rng import clock_contracts

    field = "original_compiled_threefry_inputs"
    clock = program.get(field, {})
    if (clock.get("contract") != DIRECT_CONTRACT
            or clock["identity"]["contract"] != REGIME_PHASED_CONTRACT
            or "direct_phased_input_completion" not in program
            or program["device_schedule"]["mode"] != "full_step_resident"):
        return program
    clocks = clock_contracts()
    identity = clock["identity"]
    plan = {key: value for key, value in identity["plan"].items() if key != "sites"}
    if plan != clocks["compact_scaled_input_decoder"]["schedule"]:
        return program
    schedule = program["variant_schedule"]
    catalog = read(STATIC_TILE_CONTRACTS)["contracts"]
    for contract in catalog:
        scope = contract.get("owner_pressure_scope")
        if (scope is None or program["geometry"] != scope["geometry"]
                or len(schedule["startup"]) != scope["startup_variants"]
                or len(schedule["cycle"]) != scope["recurrent_variants"]):
            continue
        expected = contract["creator"]
        owners = [op.get("initializer") for op in program["blocks"]["initialization"]
                  if all(op.get(key) == value for key, value in expected.items() if key != "kind")]
        if len(owners) != 1:
            continue
        upload = selected_upload(program, weight=owners[0], allow_padded_rows=True)
        if upload is not None and _original_pressure_ports(program, upload, contract):
            fixed = fixed_phased_identity(identity)
            if {key: value for key, value in fixed["plan"].items()
                    if key != "sites"} != clocks["input_decoder"]["schedule"]:
                raise ValueError("Original fixed ThreeFry clock no longer matches its pressure contract")
            return dict(program, **{field: direct_threefry_inputs(
                fixed, clock["port_sites"], program["geometry"])})
    return program


def _original_pressure_ports(program, upload, contract):
    """Prove the initialized source is the original read-only Tile32 port type."""
    from .original_optimizer_loader import original_module

    port_change = original_module('prepare_static_tile_multiprogram_1475').port_change

    creator, conversion, ports = upload
    if (program["initializers"][creator["initializer"]].get("bytes") != contract["initializer"]["bytes"]
            or {port for _, port in ports} != {row["root_port"] for row in contract["root_module_ports"]}):
        return False
    cell, = conversion["outputs"]
    if [(name, op) for name, body in program["blocks"].items() for op in body
            if cell in op["outputs"]] != [("initialization", conversion)]:
        return False
    schedule = program["variant_schedule"]
    for body in schedule["startup"] + schedule["cycle"]:
        if any(cell in (row["destination"], row.get("source"))
               and row != dict(destination=cell, kind="cell", source=cell)
               for row in body["bindings"] + body.get("entry_bindings", [])):
            return False
    names = ("first", *(row["block"] for row in schedule["startup"] + schedule["cycle"]))
    required = {row["root_port"] for row in contract["root_module_ports"]}
    for name in names:
        uses = [op["inputs"].index(cell) for op in program["blocks"][name] if cell in op["inputs"]]
        if len(uses) != len(required) or set(uses) != required:
            return False
    modules = {item["image"]["binary_id"]: item for item in program["modules"]}
    for binary, port in ports:
        metadata = modules[binary]["metadata"]
        if pin(metadata["path"]) != metadata:
            raise ValueError("Original clock pressure port metadata changed")
        document = read(metadata["path"])
        try:
            # This is a read-only proof of the public caller. Direct retains
            # independent private literal roots in the binary and edits none.
            port_change(dict(document, programs=document["programs"][:1]), port)
        except AssertionError:
            return False
    return True


def independent_input_scope(program, upload):
    if "module_ABI_extension" not in program:
        return True
    from .normalization import DIRECT_PRIVATE_PREFIX

    _, producer, ports = upload
    labels = set(program.get("incoming_BF16_guard_layout_labels", ()))
    normalized = {row["binary_id"] for row in program["layouts"] if row["label"] in labels}
    return (DIRECT_PRIVATE_PREFIX in program and bool(labels) and producer["layout"] not in labels
            and not any(binary in normalized for binary, _ in ports))


def prepare(program, *, directory, runtime_capabilities):
    """Run the original immutable Tile32 transform on active Direct loss callers."""
    if (CONTRACT not in runtime_capabilities
            or "original_optimization_composition" not in program
            or program["device_schedule"]["mode"] != "full_step_resident"
            or program.get("trace_replay") is not False):
        return program
    upload = selected_upload(program)
    if upload is None or not independent_input_scope(program, upload):
        return program
    from .optimization import original_pass_root
    from .original_optimizer_loader import original_module
    from .preparation_lifetimes import _link_original_static_tile

    port_change = original_module('prepare_static_tile_multiprogram_1475').port_change
    _, producer, ports = upload
    modules = {row["image"]["binary_id"]: row for row in program["modules"]}
    for binary, port in ports:
        metadata = modules[binary]["metadata"]
        if pin(metadata["path"]) != metadata:
            raise ValueError("Direct static tile input metadata changed")
        try:
            port_change(read(metadata["path"]), port)
        except AssertionError:
            return program
    root = original_pass_root()
    assets = {
        "producer_script": {"path": str(root / "prepare_static_tile_multiprogram_1475.py"),
                            "sha256": "61a8ebd8600dc59ffcc279414da1f0e690ebed88a51b905269baa3f2beeecc1a"},
        "rewriter": {"path": str(root / "static_tile_multiprogram_1474"),
                     "sha256": "1e6455ca6a27eadf7a20efd600a1804ae2abf29b0a5e909912dffbbe756d80fd"},
    }
    # The linker analyzes the current immutable interface. Earlier independent
    # transforms remain in the verified parent and are not interpreted as its work.
    isolated = dict(program, numerical_images_modified=False)
    linked, transport, schema = _link_original_static_tile(isolated, cell=producer["outputs"][0],
        tools=assets, directory=directory, direct_initialization=True)
    parent = directory / "DIRECT_STATIC_TILE_PARENT.json"
    parent.write_text(json.dumps(program, separators=(",", ":")) + "\n")
    proof = directory / "DIRECT_STATIC_TILE_PROOF.json"
    proof.write_text(json.dumps(dict(contract=CONTRACT, parent=pin(parent), transport=transport,
        schema=schema, tools=assets), indent=2) + "\n")
    return dict(program, modules=linked["modules"], numerical_images_modified=True, **{PROOF: pin(proof)})


def verify(program, *, dependencies=None):
    """Unwrap only the already validated layout-only changes."""
    from .optimization import checked_reference
    from .preparation_lifetimes import verify_original_static_tile

    def seal(identity):
        item = checked_reference({key: value for key, value in identity.items() if key != "binary_id"})
        if dependencies is not None:
            dependencies[item["path"]] = item["sha256"]
        return item["path"]

    proof = read(seal(program[PROOF]))
    parent = read(seal(proof["parent"]))
    report = read(seal(proof["transport"]))
    schema = proof["schema"]
    upload = selected_upload(parent)
    if upload is None or not independent_input_scope(parent, upload):
        raise ValueError("Original static Tile32 lost its independent input scope")
    creator, producer, ports = upload
    if (proof["contract"] != CONTRACT or PROOF in parent
            or report["static_HOST_creator"] != creator or report["producer"] != producer
            or report["initializer"] != parent["initializers"][creator["initializer"]]
            or report["rewriter"] != proof["tools"]["rewriter"]
            or not report["no_mutation_or_alias_credit"]
            or not report["all_numerical_operations_and_signed_attributes_unchanged"]
            or not report["no_new_queue_wait_or_execution_operation"]
            or selected_upload(dict(program, modules=parent["modules"])) != (creator, producer, ports)):
        raise ValueError("Original static tile changed the immutable Direct input owner")
    seal(schema)
    for item in (*proof["tools"].values(), report["producer_script"], report["raw_table_copy"],
                 report["raw_table_override"], report["program"]):
        seal(item)
    candidate = read(report["program"]["path"])
    modules = {row["image"]["binary_id"]: row for row in parent["modules"]}
    selected = {row["image"]["binary_id"]: row for row in candidate["modules"]}
    changes = report["changed"]
    if ({(row["binary_id"], row["port"]) for row in changes} != ports
            or len(changes) != len(ports)):
        raise ValueError("Original static Tile32 lost a compiled consumer")
    for row in changes:
        binary = row["binary_id"]
        current = selected[binary]
        for item in (current["image"], current["metadata"], row["original"]["image"], row["original"]["metadata"]):
            seal(item)
        if (verify_original_static_tile(current, (row, report["rewriter"], schema)) != modules[binary]
                or current["image"] != dict(binary_id=binary, **row["candidate"])):
            raise ValueError("Original static Tile32 changed a different numerical expression")
        modules[binary] = current
    if (list(modules.values()) != program["modules"] or program["numerical_images_modified"] is not True
            or any(program[key] != parent[key] for key in ("layouts", "initializers", "completion_keep_cells",
                                                             "variant_schedule", "direct_placement_scope"))):
        raise ValueError("Direct static Tile32 changed modules or live ownership outside its scope")
    restored = dict(program, modules=parent["modules"], numerical_images_modified=parent["numerical_images_modified"])
    del restored[PROOF]
    return restored
