"""Bind a Source-free evaluation graph to the existing compiler's live owners."""

from collections import defaultdict
from itertools import accumulate, product

from .direct_lowering import lower_direct_regions
from .direct_regions import layout_transport_required
from .direct_schedule import _readback, _regions_and_cells
from .liveness import backward
from .structural import module_documents


TERMINAL_CONTRACT = "DIRECT_COMPILED_TERMINAL_FORWARD_ONLY_EVALUATION_V1"
MULTIPHASE_CAPABILITY = "direct_compiled_multiphase_evaluation_v1"
INITIAL_CAPABILITY = "direct_compiled_initial_evaluation_v1"
INITIAL_BODY = "initialization"
CAUSAL_HELDOUT_INPUTS = dict(attention_mask="right_padding_causal", capabilities=[])


def evaluation_recordings(evaluation):
    """Index the primary and any alternate recordings by their training body."""
    primary = evaluation["entry_body"]
    additional = evaluation.get("additional_recordings", {})
    if primary in additional:
        raise ValueError("Duplicate held-out recording for the same completed optimizer body")
    return {primary: evaluation, **additional}


def verify_optimizer_read_only(fragment, *, state, loss):
    """Check the compiled held-out body for writes through the live AdamW owner."""
    from .compiled_tensor_effects import summarize

    modules = module_documents(fragment)
    root = fragment["external_cells"][state]["cell"]
    aliases = {root}
    observed = False
    for op in fragment["blocks"]["first"]:
        inputs = op["inputs"]
        protected = {("arg", index) for index, cell in enumerate(inputs) if cell in aliases}
        aliases.difference_update(op["outputs"])
        if not protected:
            continue
        if op["kind"] == "toLayout":
            # Keep all conversion results as potential aliases here.
            aliases.update(op["outputs"])
            continue
        if op["kind"] != "submit":
            raise ValueError("Held-out optimizer owner crossed an unproved instruction")
        doc = modules[op["binary_id"]]["programs"][op["program"]]
        effects = summarize(doc, {})
        if protected & effects["writes"]:
            raise ValueError("Held-out compiler image can mutate the live AdamW owner")
        aliases.update(cell for cell, origins in zip(op["outputs"], effects["results"], strict=True)
                       if protected & origins)
        observed = True
    if not observed or root not in aliases or fragment["result_cells"][loss] in aliases:
        raise ValueError("Held-out inference cannot replace the state or publish an alias as its loss")


def _outputs(region):
    for port in region["interface"]["port_bindings"]["outputs"]:
        yield region["outputs"][port["name"]], port


def _inputs(region):
    for port in region["interface"]["port_bindings"]["inputs"]:
        yield region["inputs"][port["name"]], port


def bind_terminal_frontier(compiled, heldout, *, updates, recurrence, initializers,
                           compiler_root, record_after=None, initial=False, other_regions=()):
    """Lower inference against either the initial or the witnessed recurrent generation.

    Static graph inputs retain their original roles. Output generations use
    the compiler's witnessed producer order and signed ports. The result is a
    logical frontier for the existing planner and grants no physical alias or
    lifetime credit.
    """
    prefix, period = recurrence["prefix"], recurrence["period"]
    if not initial and len(updates) < prefix + 3 * period:
        raise ValueError("Held-out placement needs verified recurring optimizer generations")
    if not initial and record_after is None and period != 1:
        raise ValueError("Held-out placement needs its recorded optimizer window phase")
    phase = None if initial else (len(updates) - prefix - 1) % period
    if record_after is not None and (record_after <= prefix
                                     or (record_after - prefix - 1) % period != phase):
        raise ValueError("Held-out graph differs from the recorded optimizer window phase")
    evaluation = {name: compiled[name] for name in heldout["regions"]}
    final = None if initial else updates[-1]
    prototype = None if initial else updates[prefix + phase]
    expected_state = updates[0]["state_input"] if initial else final["state_output"]
    if heldout["state"] != expected_state:
        raise ValueError("Held-out graph does not observe the required compiled AdamW generation")

    training_names = {name for update in updates for name in update["regions"]}
    produced = {}
    for step, update in enumerate(updates):
        for ordinal, name in enumerate(update["regions"]):
            for value, port in _outputs(compiled[name]):
                produced[value] = step, ordinal, port
    private_regions = set(evaluation).union(other_regions)
    initialized = {value: port for name, region in compiled.items()
                   if name not in training_names and name not in private_regions
                   for value, port in _outputs(region)}

    external = {}
    roles = {}
    defined = set()
    data_roles = {heldout["labels"]: "labels", heldout["token_lookup"]: "token_lookup_rows"}
    for name, region in evaluation.items():
        for value, port in _inputs(region):
            if value in defined:
                continue
            if value not in roles:
                if value in data_roles:
                    source = port
                    role = dict(kind="input", provider=data_roles[value])
                elif value in produced:
                    step, ordinal, source = produced[value]
                    if initial or step != len(updates) - 1:
                        raise ValueError(f"Held-out owner crosses an unproved optimizer generation: {value}")
                    witness = compiled[final["regions"][ordinal]]
                    target = compiled[prototype["regions"][ordinal]]
                    if (witness["interface"]["image_sha256"] != target["interface"]["image_sha256"]
                            or witness["module"]["metadata"]["sha256"] != target["module"]["metadata"]["sha256"]
                            or witness["interface"]["program_index"] != target["interface"]["program_index"]):
                        raise ValueError(f"Held-out recurrence producer differs for {value}")
                    recurrent, recurrent_port = list(_outputs(target))[source["position"]]
                    if (source["descriptor"] != recurrent_port["descriptor"]
                            or source["logical_dtype"] != recurrent_port["logical_dtype"]):
                        raise ValueError(f"Held-out recurrence port differs for {value}")
                    if value == heldout["state"] and recurrent != prototype["state_output"]:
                        raise ValueError("Held-out recurrence does not own the actual committed AdamW output")
                    role = dict(kind="completed_update", value=recurrent, region=prototype["regions"][ordinal],
                                ordinal=source["position"], optimizer_state=value == heldout["state"])
                elif value in initialized:
                    source = initialized[value]
                    role = dict(kind="initialized_owner", value=value)
                elif value in initializers:
                    source = port
                    role = dict(kind="initializer", value=value)
                else:
                    raise ValueError(f"Held-out compiler operand has no declared owner: {value}")
                roles[value] = role
                external[value] = dict(shape=source["descriptor"]["shape"],
                                       dtype=source["logical_dtype"], descriptor=source["descriptor"])
                for key in ("signed_input_range", "bool_creator_layout"):
                    if key in source:
                        external[value][key] = source[key]
            contract = external[value]
            layout_transport_required(dict(contract, logical_dtype=contract["dtype"]), port,
                                      edge=f"held-out {value} to {name}.{port['name']}")
        defined.update(value for value, _ in _outputs(region))
    required = set(data_roles) | {heldout["state"]}
    if not required <= roles.keys() or heldout["loss"] not in defined:
        raise ValueError("Held-out graph omitted its state, input frame or scalar")

    fragment = lower_direct_regions(evaluation, external_values=external, state_carry=(),
                                    outputs=[heldout["loss"]], compiler_root=compiler_root)
    verify_optimizer_read_only(fragment, state=heldout["state"], loss=heldout["loss"])
    local = {name: initializers[name] for name in heldout["initializers"] if name in roles}
    return dict(fragment=fragment, frontier=roles, state=heldout["state"], loss=heldout["loss"],
                recurrence_phase=phase, initializers=local)


def restore_initial_scratch(compiled, heldout, initializers):
    """Bind post-evaluation consumers to the original, restored scratch buffers."""
    initial_regions = set(heldout["regions"])
    published = {value: port for name in initial_regions for value, port in _outputs(compiled[name])}
    external = heldout["lowered"]["fragment"]["external_cells"]
    aliases = heldout["destination_rebindings"]
    result = dict(compiled)
    changes = {}
    for name, region in compiled.items():
        if name in initial_regions:
            continue
        inputs = dict(region["inputs"])
        for port in region["interface"]["port_bindings"]["inputs"]:
            role = port["name"]
            value = inputs[role]
            if value not in published:
                continue
            origin = value
            seen = set()
            while origin in aliases and origin not in seen:
                seen.add(origin)
                origin = aliases[origin]
            receipt = initializers.get(origin, {})
            descriptor = external.get(origin, {})
            if ("dense_seed_identity" not in receipt
                    or descriptor.get("descriptor") != published[value]["descriptor"]
                    or descriptor.get("dtype") != published[value]["logical_dtype"]):
                raise ValueError(f"Initial evaluation would replace an unproved scratch owner: {value}")
            inputs[role] = origin
            witnesses = changes.setdefault(value, dict(original=origin, consumers=[]))
            witnesses["consumers"].append(name)
        if inputs != region["inputs"]:
            result[name] = dict(region, inputs=inputs)
    return result, changes


def bind_evaluation_phase(lowered, numerical_graph, phase):
    """Resolve the same held-out consumer to another witnessed optimizer frontier.

    Align existing compiler regions by their position in the training phase
    and microbatch. Inference borrows the completed window's destinations,
    so the microbatch position is relative to the last actual frame.
    """
    source_phase = lowered["recurrence_phase"]
    if phase == source_phase:
        return lowered
    prefix, period = (numerical_graph["recurrence"][key] for key in ("prefix", "period"))
    if type(phase) is not int or not 0 <= phase < period:
        raise ValueError("Held-out evaluation needs a proven optimizer window phase")
    regions = numerical_graph["regions"]
    source = numerical_graph["updates"][prefix + source_phase]
    target = numerical_graph["updates"][prefix + phase]

    def sections(update):
        interfaces = [(name, regions[name]["interface"]) for name in update["regions"]]
        final_micro = max(port.get("microbatch_index", 0) for _, port in interfaces)
        groups, positions = defaultdict(list), {}
        for name, interface in interfaces:
            stage = interface["training_phase"]
            micro = 0 if stage == "optimizer" else interface.get("microbatch_index", 0) - final_micro
            group = stage, micro
            positions[name] = group, len(groups[group])
            groups[group].append(name)
        return groups, positions

    def image(name):
        region = regions[name]
        return (region["interface"]["image_sha256"], region["module"]["metadata"]["sha256"],
                region["interface"]["program_index"])

    source_groups, positions = sections(source)
    target_groups, _ = sections(target)
    frontier = {}
    for value, owner in lowered["frontier"].items():
        if owner["kind"] != "completed_update":
            frontier[value] = owner
            continue
        group, index = positions[owner["region"]]
        if len(source_groups[group]) != len(target_groups[group]):
            raise ValueError("Held-out optimizer phase changes its witnessed producer section")
        name = target_groups[group][index]
        if image(owner["region"]) != image(name):
            raise ValueError("Held-out optimizer phase changes its actual producer image")
        producer, port = list(_outputs(regions[name]))[owner["ordinal"]]
        descriptor = lowered["fragment"]["external_cells"][value]
        if (descriptor["descriptor"] != port["descriptor"]
                or descriptor["dtype"] != port["logical_dtype"]
                or owner["optimizer_state"] and producer != target["state_output"]):
            raise ValueError("Held-out optimizer phase changed its signed producer port")
        frontier[value] = dict(owner, value=producer, region=name)
    return dict(lowered, frontier=frontier, recurrence_phase=phase)


def plan_heldout_owners(fragment, schedule, lowered):
    """Give the existing planner the exact inference owners before placement."""
    from .direct_initializers import attach_direct_initialization
    from .liveness import compile_liveness

    existing = schedule.get("direct_heldout_initializer_cells", {})
    scratch = {name: recipe for name, recipe in lowered.get("initializers", {}).items()
               if name not in fragment["external_cells"] and name not in existing}
    if not scratch:
        return fragment, schedule

    source = lowered["fragment"]
    external = {name: source["external_cells"][name] for name in scratch}
    if any(recipe.get("kind") != "streamed_seed" or "dense_seed_identity" not in recipe
           or lowered["frontier"][name]["kind"] != "initializer"
           for name, recipe in scratch.items()):
        raise ValueError("Held-out initialization needs independent original dense destinations")
    local = {row["cell"] for row in external.values()}
    seeded = attach_direct_initialization(dict(source, external_cells=external,
        external_layouts={key: value for key, value in source["external_layouts"].items()
                          if int(key) in local}, first_live_in=sorted(local)),
        initializer_recipes=scratch, tensors={}, output=fragment["CPU_initializer_source"]["path"])
    initialization = seeded["blocks"]["initialization"]
    modules = list(fragment["modules"])
    layouts = list(schedule["layouts"])
    cells = list(schedule["cell_labels"])
    next_binary = max(module["image"]["binary_id"] for module in modules) + 1
    next_layout = max((row["label"] for row in layouts), default=-1) + 1
    next_cell = max(cells) + 1
    mapped_cells = {cell: next_cell + index for index, cell in enumerate(
        cell for op in initialization for cell in op["outputs"])}
    cells.extend(mapped_cells.values())
    local_layouts = {row["label"]: row for row in seeded["layouts"]}
    local_modules = {row["image"]["binary_id"]: row for row in seeded["modules"]}
    added_modules, added_layouts = {}, {}
    ops = []
    for op in initialization:
        moved = dict(op, inputs=[mapped_cells[cell] for cell in op["inputs"]],
                     outputs=[mapped_cells[cell] for cell in op["outputs"]])
        if op["kind"] == "toLayout":
            old_layout = op["layout"]
            if old_layout not in added_layouts:
                layout = local_layouts[old_layout]
                old_binary = layout["binary_id"]
                if old_binary not in added_modules:
                    module = local_modules[old_binary]
                    modules.append(dict(module, image=dict(module["image"], binary_id=next_binary)))
                    added_modules[old_binary] = next_binary
                    next_binary += 1
                layouts.append(dict(layout, label=next_layout, binary_id=added_modules[old_binary]))
                added_layouts[old_layout] = next_layout
                next_layout += 1
            moved["layout"] = added_layouts[old_layout]
        ops.append(moved)
    if set(scratch).intersection(fragment["initializers"]):
        raise ValueError("Held-out initializer would replace a training owner")
    fragment = dict(fragment, modules=modules,
                    initializers={**fragment["initializers"], **seeded["initializers"]})
    roots = {**existing, **{name: mapped_cells[row["cell"]] for name, row in external.items()}}
    pins = schedule["bootstrap_cache_input_cells_retained_through_device_close"]
    schedule = dict(schedule, layouts=layouts, cell_labels=cells, direct_heldout_initializer_cells=roots,
        blocks=dict(schedule["blocks"], initialization=[*schedule["blocks"]["initialization"], *ops]),
        bootstrap_cache_input_cells_retained_through_device_close=sorted(set(pins) | set(roots.values())))
    return fragment, compile_liveness(schedule)


def bind_completed_optimizer_cells(lowered, numerical_graph, program, *, phase=None):
    """Resolve held-out operands against the finalized recurrent body.

    Check the post-link layout and the planner's completion keep set. This
    binding cannot extend an allocation or recover a retired training owner.
    """
    phase = lowered.get("recurrence_phase", 0) if phase is None else phase
    if phase != lowered.get("recurrence_phase", 0):
        lowered = bind_evaluation_phase(lowered, numerical_graph, phase)
    _, values = _regions_and_cells(numerical_graph["fragment"], numerical_graph["regions"])
    boundaries = program["direct_physical_boundaries"]
    if phase is None:
        block = INITIAL_BODY
        state_cell = boundaries["initial_optimizer_cell"]
        produced = {}
    else:
        cycle = program["variant_schedule"]["cycle"][phase]
        block = cycle["block"]
        if set(cycle["completion_keep_cells"]) != set(
                program["experimental_compile_load_lifetimes"]["variant_completion_keep_cells"][block]):
            raise ValueError("Held-out evaluation needs the same completion owners as physical preparation")
        kept = set(cycle["completion_keep_cells"])
        state_cell = boundaries["terminal_optimizer_cells"][block]

    modules = module_documents(program)
    layouts = {row["label"]: modules[row["binary_id"]]["programs"][row["program"]]["inputs"][row["port"]]["desc"]
               for row in program["layouts"]}

    def descriptors(instructions):
        result = {}
        for op in instructions:
            if op["kind"] == "toLayout":
                ports = [layouts[op["layout"]]]
            elif op["kind"] == "submit":
                ports = [port["desc"] for port in modules[op["binary_id"]]["programs"][op["program"]]["outputs"]]
            else:
                continue
            result.update(zip(op["outputs"], ports, strict=True))
        return result

    initialized = descriptors(program["blocks"]["initialization"])
    if phase is None:
        kept = initialized_evaluation_owners(program)
    else:
        produced = descriptors(program["blocks"][block][:cycle["completion_index"]])
    bound = []
    for value, role in lowered["frontier"].items():
        if role["kind"] == "input":
            continue
        position = lowered["fragment"]["external_cells"][value]
        cell = program.get("direct_heldout_initializer_cells", {}).get(value, values.get(role["value"]))
        owners = produced if role["kind"] == "completed_update" else initialized
        if cell not in kept or cell not in owners:
            raise ValueError(f"Held-out owner is unavailable at actual completion: {value}")
        if owners[cell] != position["descriptor"]:
            raise ValueError(f"Held-out owner changed its physical layout during training linking: {value}")
        if (value == lowered["state"] or role.get("optimizer_state")) and cell != state_cell:
            raise ValueError("Held-out state cannot bind an earlier optimizer generation")
        bound.append(dict(value=value, evaluation_cell=position["cell"], training_cell=cell))
    return dict(body=block, optimizer_state_cell=state_cell, bindings=bound)


def initialized_evaluation_owners(program):
    """Check the actual physical initialization cut used before command recording."""
    policy = program["experimental_compile_load_lifetimes"]["owner_policy"]
    points = [row for row in policy["points"] if row["block"] == INITIAL_BODY]
    if len(points) != 1 or points[0]["before_event"] != len(program["blocks"][INITIAL_BODY]):
        raise ValueError("Initial evaluation requires the measured initialization completion cut")
    point, = points
    if policy.get("keep_cell_encoding") == "block_delta_v1":
        if point["remove_keep_cells"]:
            raise ValueError("Initial evaluation cannot use a noninitial keep delta")
        return set(point["add_keep_cells"])
    return set(point["keep_cells"])


def attach_terminal_evaluation(program, lowered, bindings, *, frame_indices, additional_bindings=()):
    """Compose the original terminal inference blocks without touching training bodies."""
    from .direct_initializers import _creator_spec

    if (program["device_schedule"]["mode"] != "full_step_resident"
            or any(key in program for key in ("evaluation_schedule", "terminal_evaluation",
                                               "experimental_epoch_disjoint_reset_targets"))):
        raise ValueError("The selected program has no compatible terminal evaluation boundary")
    frame_indices = tuple(frame_indices)
    if (not frame_indices or any(type(frame) is not int or frame < 0 for frame in frame_indices)
            or tuple(sorted(set(frame_indices))) != frame_indices):
        raise ValueError("Terminal evaluation frames must be distinct and ordered")
    fragment = lowered["fragment"]
    wire = {port["role"]: port for port in program["ports"]}
    providers = {value: role["provider"] for value, role in lowered["frontier"].items()
                 if role["kind"] == "input"}
    if set(providers.values()) != {"labels", "token_lookup_rows"}:
        raise ValueError("Held-out evaluation requires the complete frozen lookup and labels")
    metadata_creators = []
    for role in ("input_ids", "attention_mask"):
        creator, = [op for op in program["blocks"]["first"] if op.get("dynamic_role") == role]
        if (creator["kind"] != "create_owned_host" or creator["inputs"]
                or any(creator[key] != wire[role][key]
                       for key in ("shape", "stride", "data_type_enum", "itemsize", "bytes"))):
            raise ValueError(f"Held-out metadata changes the physical {role} input contract")
        metadata_creators.append(creator)
    externals = fragment["external_cells"]
    loss = fragment["result_cells"][lowered["loss"]]
    registry = module_documents(fragment)
    producer, = [op for op in fragment["blocks"]["first"] if loss in op["outputs"]]
    loss_descriptor = registry[producer["binary_id"]]["programs"][producer["program"]]["outputs"][
        producer["outputs"].index(loss)]["desc"]
    if loss_descriptor["shape"] != []:
        raise ValueError("Terminal evaluation needs one scalar observation")

    modules = list(program["modules"])
    first_binary = max(module["image"]["binary_id"] for module in modules) + 1
    binaries = {module["image"]["binary_id"]: index
                for index, module in enumerate(fragment["modules"], first_binary)}
    modules.extend(dict(module, image=dict(module["image"], binary_id=binaries[module["image"]["binary_id"]]))
                   for module in fragment["modules"])
    layouts = list(program["layouts"])
    first_layout = max(row["label"] for row in layouts) + 1
    labels = {row["label"]: index for index, row in enumerate(fragment["layouts"], first_layout)}
    layouts.extend(dict(row, label=labels[row["label"]], binary_id=binaries[row["binary_id"]])
                   for row in fragment["layouts"])
    indexed_layouts = {(row["binary_id"], row["program"], row["port"]): row["label"] for row in layouts}
    external_layouts = {int(cell): target for cell, target in fragment["external_layouts"].items()}
    next_layout = first_layout + len(labels)

    cells = list(program["cell_labels"])
    blocks = dict(program["blocks"])
    next_cell = max(cells) + 1
    recordings = {}
    for owner in (bindings, *additional_bindings):
        name = owner["body"]
        records = {row["evaluation_cell"]: row["training_cell"] for row in owner["bindings"]}
        if name in recordings or records.get(externals[lowered["state"]]["cell"]) != owner["optimizer_state_cell"]:
            raise ValueError("Held-out command body is not bound to its unique committed AdamW owner")
        recordings[name] = dict(optimizer_state_cell=owner["optimizer_state_cell"], frames=[], records=records)
    for (owner, recording), frame in product(recordings.items(), frame_indices):
        records = recording["records"]
        local = dict(records)
        for old in fragment["cell_labels"]:
            if old not in local:
                local[old] = next_cell
                cells.append(next_cell)
                next_cell += 1
        creators = []
        for value, role in providers.items():
            source = externals[value]
            cell = source["cell"]
            binary, entry, port = external_layouts[cell]
            layout_key = binaries[binary], entry, port
            if layout_key not in indexed_layouts:
                indexed_layouts[layout_key] = next_layout
                layouts.append(dict(label=next_layout, binary_id=layout_key[0], program=entry, port=port))
                next_layout += 1
            _, spec = _creator_spec(source)
            if any(wire[role].get(key) != item for key, item in spec.items()):
                raise ValueError(f"Held-out provider changes the physical {role} input contract")
            creator = next_cell
            cells.append(creator)
            next_cell += 1
            creators.extend([
                dict(kind="create_owned_host", inputs=[], outputs=[creator], dynamic_role=role, **spec),
                dict(kind="toLayout", inputs=[creator], outputs=[local[cell]],
                     layout=indexed_layouts[layout_key], retain_option=1),
            ])
        # Preserve the original ABI consumers for the IDs used by the gather
        # and for the mask checked by prepared data. Neither adds a submit.
        for creator in metadata_creators:
            creators.append(dict(creator, outputs=[next_cell]))
            cells.append(next_cell)
            next_cell += 1
        body = list(creators)
        for op in fragment["blocks"]["first"]:
            instruction = dict(op, inputs=[local[cell] for cell in op["inputs"]],
                               outputs=[local[cell] for cell in op["outputs"]])
            if op["kind"] == "submit":
                instruction["binary_id"] = binaries[op["binary_id"]]
            elif op["kind"] == "toLayout":
                instruction["layout"] = labels[op["layout"]]
            else:
                raise ValueError("Held-out graph must lower to typed modules and layout edges")
            body.append(instruction)
        body.append(_readback(loss_descriptor, local[loss], next_cell))
        cells.append(next_cell)
        next_cell += 1
        if backward(body, set()) != set(records.values()):
            raise ValueError("Held-out command body has missing or unexpected live owners")
        name = (f"terminal_evaluation_{frame}" if owner == bindings["body"] and owner != INITIAL_BODY
                else f"terminal_evaluation_{owner}_{frame}")
        if name in blocks:
            raise ValueError("Held-out recording reuses a compiled block name")
        blocks[name] = body
        recording["frames"].append(dict(frame=frame, block=name, completion_index=len(body) - 1,
            geometry=dict(B=program["geometry"]["B"], S=program["geometry"]["S"]),
            ports=[wire[key] for key in ("token_lookup_rows", "input_ids", "attention_mask", "labels")]))
    for recording in recordings.values():
        del recording["records"]
    primary = recordings.pop(bindings["body"])
    evaluation = dict(contract=TERMINAL_CONTRACT,
                      entry_body=bindings["body"], optimizer_updates=0,
                      heldout_input_tape_not_training_cursor=True, **primary)
    if recordings:
        evaluation["additional_recordings"] = recordings
    return dict(program, blocks=blocks, modules=modules, layouts=layouts, cell_labels=cells,
                terminal_evaluation=evaluation)


def prepare_terminal_evaluation(program, numerical_graph, *, request, directory):
    """Keep the original physical admission and seal the added terminal blocks."""
    from tt_finetune.runtime.native_literal_constants import source_creator_census
    from tt_finetune.text_data.core import write_json
    from .evaluation_tensor_effects import writable_inputs
    from .memory_policy import pre_model_command_capacity
    from .modular_phase_resource_geometry_001 import device_bytes, instruction_dram_sizes
    from .planning import _ordered_blocks_identity
    from .structural import pin

    capabilities = request["runtime_contract"]["runtime_capabilities"]
    if ("direct_compiled_terminal_evaluation_v1" not in capabilities
            or program["numerical_images_modified"] is not False):
        raise ValueError("Source-free terminal evaluation requires a compatible sealed training program")
    start = numerical_graph.get("initial_heldout")
    if start is not None and INITIAL_CAPABILITY not in capabilities:
        raise ValueError("Initial Resident evaluation requires the device boundary scheduler")
    heldout = numerical_graph.get("heldout", start)
    bindings = bind_completed_optimizer_cells(heldout, numerical_graph, program)
    policy = request.get("direct_evaluation_policy")
    schedule = program["variant_schedule"]
    cycle = schedule["cycle"]
    prefix = 1 + len(schedule["startup"])
    record_after = request.get("direct_evaluation_record_after")
    if record_after is not None and (record_after <= prefix
            or cycle[(record_after - prefix - 1) % len(cycle)]["block"] != bindings["body"]):
        raise ValueError("Held-out layout is not bound to the actual recording phase")
    additional = []
    if policy is not None:
        if "direct_compiled_periodic_evaluation_v1" not in capabilities:
            raise ValueError("Resident periodic evaluation requires the device boundary scheduler")
        boundaries = request["direct_evaluation_boundaries"]
        if not boundaries or any(type(update) is not int or update != 0 and update <= prefix
                                 for update, _ in boundaries):
            raise ValueError("Resident evaluation requires a compiled held-out owner for the selected update")
        if "heldout" in numerical_graph:
            phases = {(update - prefix - 1) % len(cycle) for update, _ in boundaries if update}
            primary = heldout["recurrence_phase"]
            if primary not in phases:
                raise ValueError("The compiled held-out owner is absent from the requested event cadence")
            alternate = sorted(phases - {primary})
            if alternate and MULTIPHASE_CAPABILITY not in capabilities:
                raise ValueError("Resident evaluation has no device scheduler for different optimizer phases")
            additional = [bind_completed_optimizer_cells(heldout, numerical_graph, program, phase=phase)
                          for phase in alternate]
    candidate = attach_terminal_evaluation(program, heldout, bindings,
        frame_indices=request["terminal_evaluation_frames"], additional_bindings=additional)
    evaluation = candidate["terminal_evaluation"]
    if start is not None and heldout is not start:
        initial_binding = bind_completed_optimizer_cells(start, numerical_graph, program)
        base = {key: value for key, value in candidate.items() if key != "terminal_evaluation"}
        candidate = attach_terminal_evaluation(base, start, initial_binding,
            frame_indices=request["terminal_evaluation_frames"])
        initial_recording = candidate["terminal_evaluation"]
        evaluation.setdefault("additional_recordings", {})[INITIAL_BODY] = {
            key: initial_recording[key] for key in ("optimizer_state_cell", "frames")
        }
        candidate["terminal_evaluation"] = evaluation
        additional.append(initial_binding)
    # Static causal inference can ignore suffix positions. The public held-out
    # tape must verify the actual padding, labels, positions and segment scope.
    evaluation["input_semantics"] = CAUSAL_HELDOUT_INPUTS.copy()
    if len(cycle) > 1:
        # The recorded inference commands and recurrent optimizer transfers
        # coexist. Give the original persistent-state snapshot allocator its
        # measured owner pool before the private workspace consumes the DRAM.
        candidate["experimental_owned_forward"] = dict(candidate["experimental_owned_forward"],
            preallocate_persistent_state_phi_snapshots=True)
    def scratch_proof(owner):
        source = start if owner["body"] == INITIAL_BODY else heldout
        external = source["fragment"]["external_cells"]
        writable = writable_inputs(source["fragment"], geometry=program["geometry"])
        restored = {row["original"] for row in source.get("restored_shared_scratch", {}).values()}
        if not restored <= writable:
            raise ValueError("A restored initial scratch root has no compiler-proven writable owner")
        writable_cells = sorted({binding["training_cell"] for binding in owner["bindings"]
                                 if binding["value"] in writable})
        if owner["optimizer_state_cell"] in writable_cells:
            raise ValueError("Held-out writes can reach the committed optimizer owner")
        if policy is None:
            return dict(potentially_written_shared_cells=writable_cells, scratch_snapshots=None)
        snapshots = {}
        for binding in owner["bindings"]:
            cell = binding["training_cell"]
            if cell not in writable_cells:
                continue
            descriptor = external[binding["value"]]["descriptor"]
            memory = descriptor["layout"]["memory_desc"]
            dtype = memory["data_type"]
            if (dtype not in ("BFloat16", "Float32") or descriptor["mesh_shape"] != [1, 1]
                    or descriptor["shard_status"] != "Unsharded"
                    or memory["tile_shape"] != {"x": 32, "y": 32}
                    or memory.get("memory_config") != {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"}):
                raise ValueError("Periodic Resident scratch requires the original tiled DRAM copy ABI")
            snapshot = dict(cell=cell, bytes=device_bytes({"desc": descriptor}),
                            page_bytes=2048 if dtype == "BFloat16" else 4096)
            if snapshots.setdefault(cell, snapshot) != snapshot:
                raise ValueError("A periodic scratch owner has inconsistent compiled views")
        return dict(potentially_written_shared_cells=writable_cells, scratch_snapshots=list(snapshots.values()))

    owner_proof = scratch_proof(bindings)
    if policy is not None:
        evaluation.update(periodic_policy=policy, scratch_snapshots=owner_proof["scratch_snapshots"])
    additional_proofs = {}
    for owner in additional:
        recording = evaluation["additional_recordings"][owner["body"]]
        scratch = scratch_proof(owner)
        recording["scratch_snapshots"] = scratch["scratch_snapshots"]
        additional_proofs[owner["body"]] = dict(bindings=owner["bindings"],
            state_cell=owner["optimizer_state_cell"], frames=recording["frames"], **scratch)
    blocks = {frame["block"]: candidate["blocks"][frame["block"]]
              for recording in evaluation_recordings(evaluation).values() for frame in recording["frames"]}
    restricted = dict(candidate, blocks=blocks)
    census = source_creator_census(restricted)
    if census["unprotected_record_HOST_creation_sites"]:
        raise ValueError("Evaluation contains an unplanned HOST creation in recorded execution")
    capacity = pre_model_command_capacity(candidate, request["allocator"])
    if capacity is None or not capacity["full_command_possible"]:
        raise ValueError("Terminal evaluation has no feasible pre-model command reservation")
    sizes = instruction_dram_sizes(restricted, module_documents(restricted))
    interface_bytes = {
        block: sum(sizes[cell] for cell in {cell for op in body for cell in op["outputs"]})
        for block, body in blocks.items()
    }
    proof = directory / "TERMINAL_EVALUATION_PLANNING.json"
    write_json(proof, dict(contract=TERMINAL_CONTRACT, body=bindings["body"],
        state_cell=bindings["optimizer_state_cell"], bindings=bindings["bindings"],
        **owner_proof,
        input_semantics=evaluation["input_semantics"],
        periodic_policy=evaluation.get("periodic_policy"),
        early_phi_snapshot_reservation=len(cycle) > 1,
        evaluation_blocks_sha256=_ordered_blocks_identity(blocks), command_reservation=capacity,
        typed_output_descriptor_bytes=interface_bytes, sdk_workspace_and_command_guards_required=True,
        physical_fit_verified=False,
        **({"additional_recordings": additional_proofs} if additional_proofs else {})), overwrite=False)
    evaluation["preparation"] = pin(proof)
    return candidate


def verify_terminal_evaluation(program):
    """Verify the terminal extension independently of the training plan seal."""
    from .planning import _ordered_blocks_identity
    from .structural import pin, read

    evaluation = program["terminal_evaluation"]
    identity = evaluation["preparation"]
    if pin(identity["path"]) != identity:
        raise ValueError("Held-out physical preparation proof changed")
    proof = read(identity["path"])
    block = proof["body"]
    cycles = program["variant_schedule"]["cycle"]
    boundaries = program["direct_physical_boundaries"]
    states = dict(boundaries["terminal_optimizer_cells"])
    keep_by_body = {row["block"]: set(row["completion_keep_cells"]) for row in cycles}
    recordings = evaluation_recordings(evaluation)
    if INITIAL_BODY in recordings:
        states[INITIAL_BODY] = boundaries["initial_optimizer_cell"]
        keep_by_body[INITIAL_BODY] = initialized_evaluation_owners(program)
    if block not in keep_by_body:
        raise ValueError("Held-out proof does not name a compiled optimizer generation")
    state = states[block]
    bound = {binding["training_cell"] for binding in proof["bindings"]}
    writable = set(proof.get("potentially_written_shared_cells", ()))
    blocks = {}
    for recording in recordings.values():
        for frame in recording["frames"]:
            name = frame["block"]
            if name in blocks:
                raise ValueError("Held-out phases cannot share a recorded command block")
            blocks[name] = program["blocks"][name]
    additional_proofs = proof.get("additional_recordings", {})
    if set(additional_proofs) != set(recordings) - {evaluation["entry_body"]}:
        raise ValueError("Held-out proof differs from the selected recording phases")
    if additional_proofs and "periodic_policy" not in evaluation:
        raise ValueError("Alternate held-out phases require a periodic invocation")
    primary_frames = [(row["frame"], row["geometry"], row["ports"]) for row in evaluation["frames"]]
    for name, saved in additional_proofs.items():
        recording = recordings[name]
        owner = states[name]
        live = {binding["training_cell"] for binding in saved["bindings"]}
        writes = set(saved["potentially_written_shared_cells"])
        frames = recording["frames"]
        if (recording["optimizer_state_cell"] != owner or saved["state_cell"] != owner
                or owner not in live or writes - live or owner in writes
                or live - keep_by_body[name]
                or frames != saved["frames"]
                or [(row["frame"], row["geometry"], row["ports"]) for row in frames] != primary_frames
                or recording["scratch_snapshots"] != saved["scratch_snapshots"]
                or {row["cell"] for row in recording["scratch_snapshots"]} != writes):
            raise ValueError("Held-out phase differs from its recorded optimizer and scratch owners")
    if (evaluation["contract"] != TERMINAL_CONTRACT or proof["contract"] != TERMINAL_CONTRACT
            or evaluation["entry_body"] != block or proof["body"] != block
            or evaluation["optimizer_state_cell"] != state or proof["state_cell"] != state
            or state not in bound or bound - keep_by_body[block]
            or state in writable or writable - bound
            or proof.get("input_semantics") != evaluation.get("input_semantics")
            or ("input_semantics" in evaluation and evaluation["input_semantics"] != CAUSAL_HELDOUT_INPUTS)
            or proof.get("periodic_policy") != evaluation.get("periodic_policy")
            or proof.get("scratch_snapshots") != evaluation.get("scratch_snapshots")
            or (len(cycles) > 1 and (proof.get("early_phi_snapshot_reservation") is not True
                or program["experimental_owned_forward"].get("preallocate_persistent_state_phi_snapshots") is not True))
            or ("periodic_policy" in evaluation and
                {row["cell"] for row in evaluation["scratch_snapshots"]} != writable)
            or evaluation["optimizer_updates"] != 0
            or evaluation["heldout_input_tape_not_training_cursor"] is not True
            or program["device_schedule"]["mode"] != "full_step_resident"
            or proof["evaluation_blocks_sha256"] != _ordered_blocks_identity(blocks)
            or proof["command_reservation"]["full_command_possible"] is not True
            or proof["sdk_workspace_and_command_guards_required"] is not True):
        raise ValueError("Held-out plan differs from its completed optimizer or physical contract")
    return identity


def bind_periodic_events(evaluation, training_input_metadata, *, steps, initial, prefix, cycle,
                         accumulation=1, resume_micro=None):
    """Schedule the existing read-only body against the actual optimizer clock."""
    from tt_finetune.runtime.native_evaluation_schedule import input_evaluation_boundaries

    first = training_input_metadata["initial_state"]
    last = training_input_metadata["speculative_terminal_state"]
    micro = first["completed_microbatches"]
    expected_micro = initial * accumulation if resume_micro is None else resume_micro
    if (first["completed_optimizer_updates"] != initial
            or type(micro) is not int or micro != expected_micro
            or not initial <= micro <= initial * accumulation
            or last["completed_optimizer_updates"] != initial + steps):
        raise ValueError("Periodic Resident evaluation differs from the typed input clock")
    if accumulation > 1:
        frames = training_input_metadata["frames"]
        counts = [len(frame["geometries"]) for frame in frames]
        if (training_input_metadata["framing"] != "VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1"
                or len(frames) != steps or any(not 1 <= count <= accumulation for count in counts)):
            raise ValueError("Periodic Resident evaluation needs all actual typed optimizer windows")
    else:
        counts = [1] * steps
    clocks = tuple(accumulate(counts, initial=micro))
    if clocks[-1] != last["completed_microbatches"]:
        raise ValueError("Periodic Resident evaluation differs from the complete typed input prefix")
    events = input_evaluation_boundaries(evaluation["periodic_policy"], training_input_metadata,
                                        initial=initial, steps=steps)
    if not events or any(0 < update <= prefix for update, _ in events):
        raise ValueError("A due event has no compiled completed optimizer owner")
    recordings = evaluation_recordings(evaluation)
    result = []
    for index, (update, reason) in enumerate(events):
        body = cycle[(update - prefix - 1) % len(cycle)]["block"] if update else INITIAL_BODY
        if body not in recordings:
            raise ValueError("A due event has no compiled completed optimizer owner")
        event = dict(event_id=index, after_local_updates=update,
                     absolute_optimizer_step=initial+update, absolute_micro_step=clocks[update], reason=reason)
        if len(recordings) > 1:
            event["entry_body"] = body
        result.append(event)
    return result
