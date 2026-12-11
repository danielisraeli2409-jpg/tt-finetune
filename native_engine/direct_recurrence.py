"""Recover recurrence from compiler regions and declared update inputs."""

from collections import Counter

import torch

from .direct_initializers import tensor_bytes
from .structural import infer_source_period, initializer_role


def _seed_protocol(recipe):
    prefix = recipe["prefix"]
    dtype, type_enum = {"torch.bfloat16": (torch.bfloat16, 2),
                        "torch.float32": (torch.float32, 0)}[recipe["dtype"]]
    # The existing seed decoder validates the eleven-word tag exactly.
    raw = bytes(tensor_bytes(torch.tensor(prefix, dtype=dtype)))
    decoded = initializer_role({"data_type_enum": type_enum}, raw)
    if decoded["role"] != "STREAMED_DESTINATION_IDENTITY_TAG_V1":
        raise ValueError("Recurring stream seed has a different initializer protocol")
    return decoded["layer"], decoded["namespace"], decoded["serial"]


def _external_consumers(region):
    return (region["inputs"][port["name"]] for port in region["interface"]["port_bindings"]["inputs"])


def _optimizer_destination_role(regions, updates):
    """Prove the original external destination role across optimizer updates."""
    if all(row["destination"] is None for row in updates):
        return None  # The typed publishers carry state through compiler producer ports.
    if len({row["state_output"] for row in updates}) != len(updates):
        return None
    first_old, first_destination, second_destination = (
        updates[0]["state_input"], updates[0]["destination"], updates[1]["destination"])
    produced = {row["state_output"] for row in updates}
    if (len({first_old, first_destination, second_destination}) != 3
            or produced.intersection((first_old, first_destination, second_destination))
            or updates[0]["destination_bank"] == updates[1]["destination_bank"]):
        return None
    roles = []
    for step, update in enumerate(updates):
        old, destination, state = (update[name] for name in ("state_input", "destination", "state_output"))
        if ((step and old != updates[step - 1]["state_output"])
                or (step >= 2 and (destination != updates[step - 2]["state_output"]
                                  or update["destination_bank"] != updates[step - 2]["destination_bank"]))):
            return None
        last = update["regions"][-1]
        body = regions[last]
        interface = body["interface"]
        ports = interface["port_bindings"]
        if interface["training_phase"] != "optimizer" or len(ports["outputs"]) != 1:
            return None
        output, = ports["outputs"]
        target = [port for port in ports["inputs"] if body["inputs"][port["name"]] == destination]
        reader = [port for port in ports["inputs"] if body["inputs"][port["name"]] == old]
        if len(target) != 1 or len(reader) != 1 or body["outputs"][output["name"]] != state:
            return None
        target, = target
        reader, = reader
        if (target["global_id"] != output["global_id"] or reader["global_id"] == output["global_id"]
                or target["descriptor"] != output["descriptor"] or reader["descriptor"] != output["descriptor"]
                or sum(value == destination for name in update["regions"]
                       for value in _external_consumers(regions[name])) != 1):
            return None
        roles.append((interface["image_sha256"], target["position"], reader["position"], output["descriptor"]))
    if any(role != roles[0] for role in roles[1:]):
        return None
    return second_destination


def _first_cycle_entry_ports(rows, regions):
    """Separate the first producer's export ordinal from its recurring role."""
    first, incoming, steady = rows[:3]
    if any(row["signature"] != steady["signature"] for row in rows[3:]):
        return {}
    if len(incoming["signature"]) != len(steady["signature"]):
        return {}
    entry = {}
    for index, (before, after) in enumerate(zip(incoming["signature"], steady["signature"], strict=True)):
        if before[:3] != after[:3] or len(before[3]) != len(after[3]):
            return {}
        for port, (initial, recurring) in enumerate(zip(before[3], after[3], strict=True)):
            if initial == recurring:
                continue
            if (initial[:2] != ("region_output", 1) or recurring[:2] != ("region_output", 1)
                    or initial[2] != recurring[2]):
                return {}
            producer = initial[2]
            startup = regions[first["regions"][producer]]
            repeated = regions[incoming["regions"][producer]]
            start = startup["interface"]["port_bindings"]["outputs"][initial[3]]
            result = repeated["interface"]["port_bindings"]["outputs"][recurring[3]]
            if (any(start[field] != result[field] for field in ("descriptor", "logical_dtype"))
                    or startup["outputs"][start["name"]] != incoming["connections"][index, port]
                    or repeated["outputs"][result["name"]] != steady["connections"][index, port]):
                return {}
            entry[index, port] = initial[3]
    if entry:
        incoming["signature"] = list(steady["signature"])
    return entry


def _record_recurrence_failure(path, rows, regions, destination_changes):
    """Keep the earliest actual compiled differences when no period can be proved."""
    from itertools import combinations, zip_longest

    from tt_finetune.text_data.core import write_json

    def describe(row, index, signature, changed_ports):
        if signature is None:
            return None
        name = row["regions"][index]
        region = regions[name]
        interface = region["interface"]
        ports = interface["port_bindings"]["inputs"]
        return dict(region=name, phase=interface.get("training_phase"), image_sha256=signature[0],
                    metadata=region["module"]["metadata"], program_index=signature[2],
                    inputs=len(ports), differing_inputs=[dict(port=ports[port],
                        value=region["inputs"][ports[port]["name"]], binding=signature[3][port])
                        for port in changed_ports if port < len(ports)])

    comparisons = []
    # The first update may have a distinct initialization body.
    for left, right in combinations(range(1, min(len(rows), 5)), 2):
        for index, (a, b) in enumerate(zip_longest(rows[left]["signature"], rows[right]["signature"])):
            if a == b:
                continue
            changed_ports = [port for port, pair in enumerate(zip_longest(
                a[3] if a is not None else (), b[3] if b is not None else ())) if pair[0] != pair[1]][:4]
            comparisons.append(dict(left_update=left + 1, right_update=right + 1, region_ordinal=index,
                left=describe(rows[left], index, a, changed_ports),
                right=describe(rows[right], index, b, changed_ports)))
            break
    write_json(path, dict(region_counts=[len(row["signature"]) for row in rows],
                          optimizer_destination_binds=len(destination_changes),
                          first_unequal_regions=comparisons), overwrite=False)


def infer_direct_recurrence(regions, *, updates, initializer_recipes, failure_receipt=None, input_markers=(),
                            phased_seed_advances=None):
    """Infer recurring update bodies from an expanded Source-free graph.

    Every update gives its ordered regions and explicit frame and scalar
    inputs. Relative producer ordinals identify state carried from earlier
    updates. Changing seeds are checked against the original serial protocol.
    """
    if len(updates) < 5:
        raise ValueError("Direct recurrence needs at least five symbolic update bodies")
    from tt_finetune.runtime.native_threefry_inputs import DIRECT_ROLE_PREFIX

    phased_roles = {}
    for update_index, update in enumerate(updates, start=1):
        for role, value in update["update_inputs"].items():
            if role.startswith(DIRECT_ROLE_PREFIX):
                if value in phased_roles:
                    raise ValueError("Distinct updates cannot pre-stage the same ThreeFry frame owner")
                phased_roles[value] = update_index
    from .direct_phased_recurrence import prove_phased_input_rows

    startup_ports = prove_phased_input_rows(regions, updates, initializer_recipes, input_markers,
                                            phased_seed_advances)
    external_destination = _optimizer_destination_role(regions, updates)
    producers = {}
    seen_regions = []
    literal_generations = {}
    for step, update in enumerate(updates):
        for name in update["regions"]:
            for value in _external_consumers(regions[name]):
                recipe = initializer_recipes.get(value, {})
                if "literal_initializer_role" in recipe or "dense_seed_identity" in recipe:
                    literal_generations.setdefault(value, set()).add(step)
    rows = []
    destination_changes = []
    for step, update in enumerate(updates):
        body = update["regions"]
        formals = {value: name for name, value in update["update_inputs"].items()}
        if not body or len(formals) != len(update["update_inputs"]):
            raise ValueError("Invalid declared Native update body or input roles")
        seen_regions.extend(body)
        signature = []
        seeds = {}
        dense_seed_first_uses = {}
        connections = {}
        for index, name in enumerate(body):
            region = regions[name]
            interface = region["interface"]
            image = region["module"]["image"]
            if image["sha256"] != interface["image_sha256"]:
                raise ValueError("Region no longer identifies its compiled Native image")
            operands = []
            for port in interface["port_bindings"]["inputs"]:
                value = region["inputs"][port["name"]]
                if value in formals:
                    binding = ("update_input", formals[value])
                elif value in phased_roles:
                    raise ValueError(
                        f"Update {step + 1} region {name} reads ThreeFry frame {value} "
                        f"from update {phased_roles[value]} at compiler input {port['position']} "
                        f"of image {image['sha256']}"
                    )
                elif value in producers:
                    previous, producer, ordinal = producers[value]
                    if value in startup_ports and step > previous:
                        if previous != 0:
                            raise ValueError("A fixed startup port changes its producer generation")
                        # Preserve the original structural.remap prefix identity. The physical cell
                        # and its consumers remain in the unmodified runtime liveness graph.
                        binding = ("fixed", value)
                    else:
                        binding = ("region_output", step - previous, producer, ordinal)
                elif value in initializer_recipes and initializer_recipes[value].get("streamed_seed_role") is not None:
                    recipe = initializer_recipes[value]
                    layer, space, serial = _seed_protocol(recipe)
                    seed = (recipe["streamed_seed_role"], layer, space, tuple(recipe["shape"]), recipe["dtype"])
                    if seed in seeds and seeds[seed] != serial:
                        raise ValueError("Two live serials claimed the same recurring seed role")
                    seeds[seed] = serial
                    binding = ("streamed_seed", seed)
                elif len(literal_generations.get(value, ())) == 1:
                    recipe = initializer_recipes[value]
                    identity = recipe.get("dense_seed_identity")
                    if identity is not None:
                        # The original dense owner recreates a private destination
                        # with invariant bytes, even as its tensor wrapper changes.
                        first_use = dense_seed_first_uses.setdefault(value, (index, port["position"]))
                        binding = ("fresh_dense_identity", first_use, identity["namespace"], identity["serial"],
                                   tuple(recipe["shape"]), recipe["dtype"])
                    else:
                        binding = ("fresh_literal", recipe["literal_initializer_role"], recipe["sha256"],
                                   tuple(recipe["shape"]), recipe["dtype"])
                else:
                    # Persistent owners must keep their exact identity,
                    # including initialization-region results and frozen tensors.
                    binding = ("fixed", value)
                if external_destination is not None and value == update["destination"]:
                    destination_changes.append((step, index, len(operands), binding))
                    binding = ("external_optimizer_destination",)
                operands.append(binding)
                connections[(index, port["position"])] = value
            signature.append((image["sha256"], region["module"]["metadata"]["sha256"],
                              interface["program_index"], tuple(operands)))
            for port in interface["port_bindings"]["outputs"]:
                value = region["outputs"][port["name"]]
                if value in producers or value in initializer_recipes:
                    raise ValueError("Compiled recurrence must preserve distinct producer generations")
                producers[value] = (step, index, port["position"])
        if set(formals) - set(connections.values()):
            raise ValueError("Declared update input has no compiler consumer")
        rows.append(dict(signature=signature, seeds=seeds, connections=connections, regions=body))

    if len(set(seen_regions)) != len(seen_regions) or list(regions)[-len(seen_regions):] != seen_regions:
        raise ValueError("Update regions must preserve the original compiled instruction order")
    entry_ports = _first_cycle_entry_ports(rows, regions)
    try:
        prefix, period = infer_source_period(rows)
        if external_destination is not None and (prefix, period) != (1, 1):
            # Recovery uses the original single-body transport contract only.
            # Preserve the exact previous recurrence analysis elsewhere.
            for step, index, position, original in destination_changes:
                signature = rows[step]["signature"]
                *prefix_fields, operands = signature[index]
                signature[index] = (*prefix_fields, (*operands[:position], original, *operands[position + 1:]))
            external_destination = None
            prefix, period = infer_source_period(rows)
    except AssertionError as error:
        if failure_receipt is not None:
            try:
                _record_recurrence_failure(failure_receipt, rows, regions, destination_changes)
            except OSError as receipt_error:
                error.add_note(f"Unable to save the compiled recurrence differential: {receipt_error}")
        raise ValueError("Direct regions have no verified recurrent signature") from error
    if period > 1:
        owner_serials = {}
        for recipe in initializer_recipes.values():
            if "streamed_seed_role" in recipe:
                layer, namespace, serial = _seed_protocol(recipe)
                owner_serials.setdefault((layer, namespace), []).append(serial)
        if any(serials != list(range(1, len(serials) + 1)) for serials in owner_serials.values()):
            raise ValueError("Periodic streamed seed changes its complete original owner sequence")
    variants = []
    seed_sequences = {}
    for phase in range(period):
        instances = rows[prefix + phase::period]
        if len(instances) < 3:
            raise ValueError("Recurring initializer stride needs at least three matching symbolic generations")
        prototype, second = instances[:2]
        form = prototype["seeds"]
        if any(other["seeds"].keys() != form.keys() for other in instances[1:]):
            raise ValueError("Recurring stream seed roles changed")
        strides = {seed: second["seeds"][seed] - serial for seed, serial in form.items()}
        for seed, stride in strides.items():
            serials = [instance["seeds"][seed] for instance in instances]
            if stride <= 0 or any(serial != serials[0] + index * stride
                                  for index, serial in enumerate(serials)):
                raise ValueError("Recurring stream seed serial progression changed")
            _, layer, space, _, _ = seed
            original_stride, residues = seed_sequences.setdefault((layer, space), (stride, set()))
            residue = serials[0] % stride
            if stride != original_stride or residue in residues:
                raise ValueError("Recurring streamed owners reuse a destination identity")
            residues.add(residue)
        counts = Counter(binding[0] for _, _, _, operands in prototype["signature"] for binding in operands)
        carry_ports = []
        carry_depths = {}
        fresh_literals = {}
        seed_inputs = {}
        for region_index, (_, _, _, operands) in enumerate(prototype["signature"]):
            for port_index, binding in enumerate(operands):
                if binding[0] == "region_output" and binding[1] > 0:
                    _, age, producer_index, output_port = binding
                    producer_phase = (phase - age) % period
                    key = producer_phase, producer_index, output_port
                    carry_depths[key] = max(carry_depths.get(key, 0), age)
                    carry = dict(region=region_index, input_port=port_index, producer_phase=producer_phase,
                                            producer_updates_back=age, producer_region=producer_index,
                                            output_port=output_port)
                    if (region_index, port_index) in entry_ports:
                        carry["entry_output_port"] = entry_ports[region_index, port_index]
                    carry_ports.append(carry)
                elif binding[0] in ("fresh_literal", "fresh_dense_identity"):
                    name = prototype["connections"][(region_index, port_index)]
                    fresh_literals[name] = initializer_recipes[name]
                elif binding[0] == "streamed_seed":
                    seed = binding[1]
                    name = prototype["connections"][(region_index, port_index)]
                    _, layer, namespace, shape, dtype = seed
                    seed_inputs[name] = dict(layer=layer, namespace=namespace, shape=list(shape), dtype=dtype,
                                             serial_at_origin=form[seed], serial_stride_per_period=strides[seed],
                                             runtime_step_origin=prefix + phase + 1, runtime_step_period=period)
        variants.append(dict(
            regions=list(prototype["regions"]), validated_generations=len(instances),
            update_inputs=dict(updates[prefix + phase]["update_inputs"]), carry_ports=carry_ports,
            carry_depths=[dict(producer_phase=key[0], producer_region=key[1], output_port=key[2],
                               max_updates_back=depth) for key, depth in carry_depths.items()],
            fresh_literals=fresh_literals,
            seed_inputs=seed_inputs,
            operand_kinds=dict(counts),
            seeds=[dict(role=seed[0], layer=seed[1], namespace=seed[2], shape=list(seed[3]), dtype=seed[4],
                        serial_at_origin=form[seed], serial_stride_per_period=stride)
                   for seed, stride in strides.items()],
        ))
    return dict(prefix=prefix, period=period, variants=variants,
                entry_optimizer_destination=external_destination,
                startup_regions=[list(row["regions"]) for row in rows[:prefix]],
                symbolic_updates=len(updates), verified_operand_joins=sum(len(row["connections"]) for row in rows))
