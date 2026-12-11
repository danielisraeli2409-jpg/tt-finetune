"""Lower explicitly bound compiler regions to the Native instruction ABI."""

from copy import deepcopy
from hashlib import sha256
from json import loads
from pathlib import Path

from .direct_regions import bind_compiled_ports, bind_ordered_regions, layout_transport_required
from .liveness import backward, before_phi
from .modular_phase_resource_geometry_001 import device_bytes, instruction_dram_sizes
from .structural import module_documents, normalize, verify_compiled_numerical_payloads


def normalize_direct_instances(regions):
    """Use the original cache-free instance policy on the fresh compiler bindings."""
    modules = {}
    for value in regions.values():
        module = value["module"]
        binary = module["image"]["binary_id"]
        if modules.setdefault(binary, module) != module:
            raise ValueError("Conflicting direct module identity before instance normalization")
    by_id = module_documents(dict(modules=modules.values()))
    documents = {}
    identities = {}
    for binary, module in modules.items():
        image, metadata = module["image"], module["metadata"]
        digest = image["sha256"]
        identity = image["path"], metadata
        if identities.setdefault(digest, identity) != identity:
            raise ValueError("Direct instances sharing bytes have different compiler metadata")
        documents[digest] = by_id[binary]
    calls = [dict(kind="submit", binary_id=value["module"]["image"]["binary_id"])
             for value in regions.values()]
    selection, proof = normalize(dict(
        binaries=[module["image"] for module in modules.values()], events=calls), documents)
    return {name: dict(value, module=modules[call["binary_id"]])
            for (name, value), call in zip(regions.items(), selection["events"], strict=True)}, proof


def _verified_modules(regions, compiler_root):
    modules = {}
    descriptions = {}
    metadata_documents = {}
    for name, region in regions.items():
        module = region["module"]
        image = module["image"]
        interface = region["interface"]
        binary_id = image["binary_id"]
        if type(binary_id) is not int or binary_id < 0:
            raise ValueError(f"{name} has an invalid Native binary ID")
        if modules.setdefault(binary_id, module) != module:
            raise ValueError(f"{name} conflicts with another Native binary ID")
        if binary_id not in descriptions:
            metadata = module["metadata"]
            path = Path(metadata["path"]).resolve(strict=True)
            if not path.is_relative_to(compiler_root) or path.name != f"{image['sha256']}.json":
                raise ValueError(f"{name} has unsealed compiler metadata")
            if path not in metadata_documents:
                contents = path.read_bytes()
                if sha256(contents).hexdigest() != metadata["sha256"]:
                    raise ValueError(f"{name} has unsealed compiler metadata")
                metadata_documents[path] = metadata["sha256"], loads(contents)
            digest, descriptions[binary_id] = metadata_documents[path]
            if digest != metadata["sha256"]:
                raise ValueError(f"{name} disagrees with the sealed compiler metadata")

        description = descriptions[binary_id]
        programs = description["programs"]
        index = interface["program_index"]
        if (image["sha256"] != interface["image_sha256"]
                or description["schema_hash"] != interface["schema_hash"]
                or type(index) is not int or not 0 <= index < len(programs)
                or programs[index]["private"]):
            raise ValueError(f"{name} has a mismatched public compiler image")
        checked_i32 = [port["name"] for port in interface["port_bindings"]["inputs"]
                       if "signed_input_range" in port]
        fixed_bool = {port["name"] for port in interface["port_bindings"]["inputs"]
                      if port.get("bool_creator_layout") is True}
        ports = bind_compiled_ports(interface, programs[index], checked_i32_inputs=checked_i32,
                                   fixed_bool_inputs=fixed_bool)
        if ports != interface["port_bindings"]:
            raise ValueError(f"{name} changed the compiled port ABI")
        if any(port["descriptor"]["layout"]["memory_desc"]["storage_type"] != "Device"
               for bindings in ports.values() for port in bindings):
            raise ValueError(f"{name} requires an explicit HOST boundary")

    rows = list(modules.values())
    receipt = verify_compiled_numerical_payloads(
        {"modules": rows}, [row["image"] for row in rows], compiler_root=compiler_root,
    )
    return rows, descriptions, receipt


def lower_direct_regions(regions, *, external_values, state_carry, outputs, compiler_root):
    """Emit first and recurrent bodies over already placed external values.

    External descriptors are the placement contract for incoming owners. A
    provider of narrowed data must perform the range check declared by the port.
    The result still needs initialization, completion and physical planning.
    No layout transition grants alias, reuse or readonly credit.
    """
    state_carry = tuple(state_carry)
    graph = bind_ordered_regions(regions, external_values=external_values, state_carry=state_carry)
    modules, descriptions, continuity = _verified_modules(regions, Path(compiler_root).resolve(strict=True))
    internal = {
        (edge["consumer_region"], edge["consumer"]["port"]["name"]): edge["requires_layout_transport"]
        for edge in graph["dependencies"]
    }
    recurring = {
        (edge["consumer_region"], edge["consumer"]["port"]["name"]): edge["requires_layout_transport"]
        for edge in graph["state_carry"]
    }
    produced = {value for region in regions.values() for value in region["outputs"].values()}
    outputs = tuple(outputs)
    if not set(outputs) <= produced:
        raise ValueError("Declared result has no compiled producer")

    cells = {value: i for i, value in enumerate([
        *graph["external_uses"], *(value for region in regions.values() for value in region["outputs"].values()),
    ])}
    next_cell = len(cells)
    layout_labels = {}
    layouts = []
    first_region_ends = {}
    external_layouts = {}

    def lower_body(is_recurring):
        nonlocal next_cell
        instructions = []
        for name, region in regions.items():
            image = region["module"]["image"]["binary_id"]
            interface = region["interface"]
            program = interface["program_index"]
            inputs = []
            for port in interface["port_bindings"]["inputs"]:
                value = region["inputs"][port["name"]]
                cell = cells[value]
                edge = name, port["name"]
                if is_recurring and edge in recurring:
                    transport = recurring[edge]
                elif edge in internal:
                    transport = internal[edge]
                else:
                    external = external_values[value]
                    if external["descriptor"]["layout"]["memory_desc"]["storage_type"] != "Device":
                        raise ValueError(f"{value} requires a placed Device owner")
                    transport = layout_transport_required(
                        {**external, "logical_dtype": external["dtype"]}, port, edge=f"{value} to {name}.{port['name']}",
                    )
                    if not is_recurring and external["descriptor"] == port["descriptor"]:
                        external_layouts.setdefault(cell, (image, program, port["position"]))
                if transport:
                    key = image, program, port["position"]
                    if key not in layout_labels:
                        layout_labels[key] = len(layouts)
                        layouts.append(dict(label=layout_labels[key], binary_id=image,
                                            program=program, port=port["position"]))
                    converted = next_cell
                    next_cell += 1
                    instructions.append(dict(kind="toLayout", inputs=[cell], outputs=[converted],
                                             layout=layout_labels[key], retain_option=1))
                    cell = converted
                inputs.append(cell)
            instructions.append(dict(kind="submit", binary_id=image, program=program, inputs=inputs,
                                     outputs=[cells[region["outputs"][port["name"]]]
                                              for port in interface["port_bindings"]["outputs"]]))
            if not is_recurring:
                first_region_ends[name] = len(instructions)
        return instructions

    first = lower_body(False)
    cycle = lower_body(True) if state_carry else deepcopy(first)
    phi = [dict(kind="cell", destination=cells[previous], source=cells[updated])
           for updated, previous in state_carry]
    live_out = {cells[value] for value in outputs} | {binding["source"] for binding in phi}
    first_live_in = backward(first, live_out)
    cycle_live_in = backward(cycle, live_out) if state_carry else first_live_in
    external_cells = {value: cells[value] for value in graph["external_uses"]}
    if first_live_in != set(external_cells.values()) or cycle_live_in != first_live_in:
        raise ValueError("Lowered body changed its live-in owners")
    fragment = dict(modules=modules, layouts=layouts, cell_labels=list(range(next_cell)),
                    blocks={"first": first, "cycle_0": cycle}, cycle_bindings=phi,
                    first_region_ends=first_region_ends, external_layouts=external_layouts,
                    external_cells={value: {**external_values[value], "cell": cell}
                                    for value, cell in external_cells.items()},
                    result_cells={value: cells[value] for value in outputs},
                    first_live_in=sorted(first_live_in), cycle_live_in=sorted(before_phi(phi, cycle_live_in)),
                    numerical_image_continuity=continuity)
    sizing = fragment if state_carry else dict(fragment, blocks={"first": first})
    produced_dram = instruction_dram_sizes(sizing, descriptions)
    first_input_dram = {cell: device_bytes({"desc": external_values[value]["descriptor"]})
                        for value, cell in external_cells.items()}
    cycle_input_dram = {**first_input_dram,
                        **{row["destination"]: produced_dram[row["source"]] for row in phi}}
    fragment["typed_interface_dram_bytes"] = dict(first_inputs=first_input_dram,
                                                   cycle_inputs=cycle_input_dram, outputs=produced_dram)
    return fragment
