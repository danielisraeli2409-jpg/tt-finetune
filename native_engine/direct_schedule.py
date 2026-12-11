"""Emit Native cell bindings and completion liveness for a direct update graph."""

from collections import Counter, defaultdict
from math import prod

from .direct_counter import SCALAR_FIELDS
from .liveness import backward, compile_liveness, simulate
from .structural import initializer_role, pin, qualify_terminal_layout_transport, read


def _physical_boundaries(update, regions, spans, prelude, instructions, *, accumulated):
    phases = {
        "forward": 0,
        "replay": 1,
        "loss": 1,
        "backward": 2,
        "optimizer": 3,
    }
    names = ("forward", "head_loss_and_top_gradient", "backward_with_rematerialization",
             "gradient_processing_clipping_and_AdamW")
    if accumulated:
        names = ("first_microbatch_forward", "first_microbatch_head_loss_and_top_gradient",
                 "first_backward_and_remaining_microbatch_training_accumulation", names[-1])
    end = len(prelude)
    cuts = [0]
    previous = 0
    for name in update["regions"]:
        interface = regions[name]["interface"]
        phase = 2 if interface.get("microbatch_index", 0) else phases[interface["training_phase"]]
        if phase != previous:
            if phase != previous + 1:
                raise ValueError("Compiler regions changed the original execution phase order")
            cuts.append(end)
        previous = phase
        end += len(spans[name])
    cuts.append(len(instructions))
    if len(cuts) != len(names) + 1 or any(left >= right for left, right in zip(cuts, cuts[1:])):
        raise ValueError("Compiler regions do not cover the complete training phases")
    return [dict(phase=name, start_event=start, end_event_exclusive=stop)
            for name, start, stop in zip(names, cuts[:-1], cuts[1:], strict=True)]


def _optimizer_scratch_destination(creator, conversion, spans, users, regions, first_use):
    if (creator["kind"] != "create_owned_host" or not creator.get("initializer", "").startswith("optimizer.seed.")
            or conversion.get("kind") != "toLayout" or conversion["inputs"] != creator["outputs"]
            or conversion["retain_option"] != 1 or len(conversion["outputs"]) != 1):
        return False
    cell, = conversion["outputs"]
    if users[cell] != 1:
        return False
    region = first_use[cell]
    interface = regions[region]["interface"]
    submit = spans[region][-1]
    if interface["training_phase"] != "optimizer" or cell not in submit["inputs"]:
        return False
    ports = interface["port_bindings"]
    source = ports["inputs"][submit["inputs"].index(cell)]
    return any(all(out[key] == source[key] for key in ("descriptor", "global_id", "logical_dtype"))
               for out in ports["outputs"])


def _place_scratch_seeds(creators, spans, initializers, regions, *, defer_optimizer_scratch):
    """Materialize fresh scratch along the compiled dependency order."""
    first_use = {}
    users = Counter()
    for region, instructions in spans.items():
        for op in instructions:
            for cell in op["inputs"]:
                first_use.setdefault(cell, region)
                if defer_optimizer_scratch:
                    users[cell] += 1
    # These creator/conversion pairs are emitted by attach_direct_initialization.
    # Keep the finite input tape, counter and persistent owners at their boundaries.
    pending = defaultdict(list)
    prelude = []
    index = 0
    while index < len(creators):
        op = creators[index]
        recipe = initializers.get(op.get("initializer"), {})
        kind = recipe.get("kind")
        tagged = kind in ("source_defined_streamed_identity_v1", "source_defined_periodic_streamed_identity_v1",
                          "source_defined_dense_identity_v1")
        conversion = creators[index + 1] if index + 1 < len(creators) else {}
        if kind == "original_literal_prefix_zero_tail_v1" and op["data_type_enum"] in (0, 2):
            prefix = bytes(recipe["literal_prefix"])
            if len(prefix) == 11 * op["itemsize"]:
                try:
                    tagged = initializer_role(op, prefix)["role"] == "STREAMED_DESTINATION_IDENTITY_TAG_V1"
                except AssertionError:
                    pass  # Other literals keep their original position.
            # The original compiler uploads a private clipping destination at
            # the writing call. Keeping it in the prelude extends device
            # lifetime through the vocabulary loss even though it has no use there.
            if defer_optimizer_scratch and not tagged:
                tagged = _optimizer_scratch_destination(op, conversion, spans, users, regions, first_use)
        if tagged:
            factory = "create_borrowed_host" if kind == "source_defined_dense_identity_v1" else "create_owned_host"
            if (op["kind"] != factory or op["inputs"]
                    or len(op["outputs"]) != 1 or op["outputs"][0] in first_use
                    or conversion.get("kind") != "toLayout"
                    or conversion["inputs"] != op["outputs"]
                    or len(conversion["outputs"]) != 1
                    or conversion["outputs"][0] not in first_use):
                raise ValueError("Direct scratch seed has no unique typed placement consumer")
            pending[first_use[conversion["outputs"][0]]].extend((op, conversion))
            index += 2
        else:
            prelude.append(op)
            index += 1
    ordered = {region: [*pending[region], *instructions] for region, instructions in spans.items()}
    return prelude, ordered


def _regions_and_cells(fragment, regions):
    """Use instruction spans and cell positions recorded by direct lowering."""
    instructions = fragment["blocks"]["first"]
    ends = fragment["first_region_ends"]
    if ends.keys() != regions.keys():
        raise ValueError("Lowered instructions do not cover the compiled regions")
    spans = {}
    repeated_outputs = {}
    values = {role: value["cell"] for role, value in fragment["external_cells"].items()}
    start = 0
    for name, region in regions.items():
        end = ends[name]
        if not start < end <= len(instructions):
            raise ValueError("Invalid lowered instruction range")
        span = instructions[start:end]
        instruction = span[-1]
        if (instruction["kind"] != "submit"
                or instruction["binary_id"] != region["module"]["image"]["binary_id"]
                or instruction["program"] != region["interface"]["program_index"]):
            raise ValueError("Direct scheduler changed compiled region order")
        outputs = region["interface"]["port_bindings"]["outputs"]
        for port, cell in zip(outputs, instruction["outputs"], strict=True):
            value = region["outputs"][port["name"]]
            if value in values:
                raise ValueError("Direct schedule redefines a compiled owner")
            position = port.get("repeated_output_position")
            if position is not None:
                if type(position) is not int or not 0 <= position < port["position"]:
                    raise ValueError("Direct schedule has an invalid repeated compiled output position")
                original = outputs[position]
                if ("repeated_output_position" in original or any(port[key] != original[key]
                        for key in ("global_id", "descriptor", "logical_dtype"))):
                    raise ValueError("Direct schedule repeated output disagrees with its compiled tensor")
                # Keep the full return arity and the original compiler's one
                # logical generation. No physical alias permission is inferred.
                owner = instruction["outputs"][position]
                if cell != owner:
                    repeated_outputs[cell] = owner
                cell = owner
            values[value] = cell
        spans[name] = span
        start = end
    if start != len(instructions):
        raise ValueError("Unexpected instructions after the last direct region")
    if repeated_outputs:
        for name, span in spans.items():
            spans[name] = [dict(op,
                inputs=[repeated_outputs.get(cell, cell) for cell in op["inputs"]],
                outputs=[repeated_outputs.get(cell, cell) for cell in op["outputs"]]) for op in span]
    return spans, values


def _port(region, direction, ordinal):
    port = region["interface"]["port_bindings"][direction][ordinal]
    if port["position"] != ordinal:
        raise ValueError("Native schedule changed a compiled port position")
    return region[direction][port["name"]], port["descriptor"]


def _result(regions, update, value):
    for name in reversed(update["regions"]):
        region = regions[name]
        for port in region["interface"]["port_bindings"]["outputs"]:
            if region["outputs"][port["name"]] == value:
                return port["descriptor"]
    raise ValueError("Native update result has no compiled producer")


def state_lanes(value):
    """Keep the existing singleton ABI while accepting ordered typed lanes."""
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def _parallel_cell_bindings(pairs, *, include_identity=False):
    bindings = {}
    for destination, source in pairs:
        if bindings.setdefault(destination, source) != source:
            raise ValueError("Parallel assignment has conflicting owner sources")
    return [dict(kind="cell", destination=destination, source=source)
            for destination, source in bindings.items() if include_identity or destination != source]


def _optimizer_read_boundary(update, regions, spans, layouts, user, old_port):
    from .normalization import converted_input_effects

    name, conversion = user
    region = regions[name]
    if conversion["kind"] != "toLayout" or conversion["retain_option"] != 1:
        return None
    boundary, = conversion["outputs"]
    submit = spans[name][-1]
    users = [op for name in update["regions"] for op in spans[name] if boundary in op["inputs"]]
    if users != [submit] or submit["inputs"].count(boundary) != 1:
        return None
    position = submit["inputs"].index(boundary)
    _, row_major = _port(region, "inputs", position)
    layout = next(item for item in layouts if item["label"] == conversion["layout"])
    if (layout["binary_id"], layout["program"], layout["port"]) != (
            submit["binary_id"], submit["program"], position):
        return None
    if row_major["layout"]["memory_desc"]["tile_shape"] != {"x": 1, "y": 1}:
        return None
    descriptor = old_port["descriptor"]
    try:
        qualify_terminal_layout_transport(row_major, descriptor, physical_shape=descriptor["shape"],
                                          state_dtype=old_port["logical_dtype"])
    except ValueError:
        return None
    metadata = read(region["module"]["metadata"]["path"])
    if converted_input_effects(metadata["programs"][submit["program"]], {position: row_major}) is None:
        return None
    return boundary


def _optimizer_state_transport(update, regions, spans, values, layouts, first_repeat, repeat, reserve,
                               *, entry_destination=None):
    """Retain the original row-major boundary and its distinct AdamW device leaf."""
    old, destination, result = (values[update[field]] for field in ("state_input", "destination", "state_output"))
    bindings, entries = dict(repeat), dict(first_repeat)
    holder = bindings.get(destination)
    if len({old, destination, result}) != 3 or bindings.get(old) != result:
        return None
    if entry_destination is None:
        if (holder in (old, destination, result) or bindings.get(holder) != result
                or entries.get(holder) != old
                or [target for target, source in repeat if source == holder] != [destination]
                or any(source == holder for _, source in first_repeat)):
            return None
    elif (entry_destination != update["destination"] or destination in bindings or destination in entries
          or any(source == destination for _, source in (*first_repeat, *repeat))):
        return None

    optimizer_name = update["regions"][-1]
    optimizer = regions[optimizer_name]
    step = spans[optimizer_name][-1]
    inputs = optimizer["interface"]["port_bindings"]["inputs"]
    outputs = optimizer["interface"]["port_bindings"]["outputs"]
    old_ports = [port for port in inputs if optimizer["inputs"][port["name"]] == update["state_input"]]
    if len(old_ports) != 1 or len(outputs) != 1 or step["outputs"] != [result]:
        return None
    old_port, = old_ports
    (published,) = outputs
    writers = [port for port in inputs if port["global_id"] == published["global_id"]]
    descriptor = old_port["descriptor"]
    if (len(writers) != 1 or writers[0]["descriptor"] != descriptor
            or descriptor["layout"]["memory_desc"]["tile_shape"] != {"x": 32, "y": 32}
            or published["descriptor"] != descriptor or step["inputs"][old_port["position"]] != old
            or step["inputs"][writers[0]["position"]] != destination
            or step["inputs"].count(old) != 1):
        return None

    users = [(name, op) for name in update["regions"] for op in spans[name] if old in op["inputs"]]
    if len(users) < 2 or users[-1] != (optimizer_name, step):
        return None
    if regions[users[0][0]]["interface"]["training_phase"] != "forward":
        return None
    # Forward and rematerialization may both read the current generation.
    # Keep their separate conversions and prove each caller is read-only.
    read_boundaries = [_optimizer_read_boundary(update, regions, spans, layouts, user, old_port)
                       for user in users[:-1]]
    if None in read_boundaries:
        return None
    boundary = read_boundaries[0]

    # Both the optimizer and the next destination consume the same old words.
    # The tiled leaf keeps those words in a third owner, as in the original
    # schedule, so the runtime can order the recurring transfers without a swap.
    layout = max(row["label"] for row in layouts) + 1
    layouts.append(dict(label=layout, binary_id=step["binary_id"], program=step["program"],
                        port=old_port["position"]))
    retained = reserve()
    inputs = list(step["inputs"])
    inputs[old_port["position"]] = retained
    spans[optimizer_name] = [*spans[optimizer_name][:-1],
        dict(kind="toLayout", inputs=[boundary], outputs=[retained], layout=layout, retain_option=1),
        dict(step, inputs=inputs)]
    if entry_destination is not None:
        return (first_repeat + [(destination, destination)], repeat + [(destination, retained)])
    return ([(target, source) for target, source in first_repeat if target != holder],
            [(target, retained if target == destination else source)
             for target, source in repeat if target != holder])


def _readback(descriptor, cell, output):
    storage = descriptor["layout"]["memory_desc"]
    types = {"BFloat16": (2, 2), "Float32": (0, 4)}
    if storage["storage_type"] != "Device" or storage["data_type"] not in types:
        raise ValueError("Native training outputs need a typed device readback")
    type_enum, itemsize = types[storage["data_type"]]
    shape = descriptor["shape"]
    return dict(kind="to_host", inputs=[cell], outputs=[output], blocking=True, untilize=True,
                readbacks=[dict(shape=shape, data_type_enum=type_enum, itemsize=itemsize,
                                bytes=prod(shape) * itemsize)])


def _scheduled_destination(owner, old_state, state, layout, *, lane=None):
    """Bind the actual scheduled optimizer publisher's destination."""
    from tt_finetune.runtime.native_state_dtype import physical_publication_plan

    ports = owner["interface"]["port_bindings"]
    output, = [port for port in ports["outputs"] if owner["outputs"][port["name"]] == state]
    writer, = [port for port in ports["inputs"] if port["global_id"] == output["global_id"]
               and port["descriptor"] == output["descriptor"]]
    destination = owner["inputs"][writer["name"]]
    if destination != old_state:
        return destination

    # The original publisher reads each old page before replacing that same
    # page. Admit that compiled alias only for this exact terminal operation.
    rows, columns = layout["physical_optimizer_shape"]
    if columns != 32 or rows % 96:
        raise ValueError("Scheduled AdamW state alias lacks its exact packed publication layout")
    regions = tuple((plane * (rows // 96) + row["page_offset"],
                     *row["physical_shape"], *row["logical_shape"])
                    for plane in range(3) for row in layout["regions"] if row["parameter_name"] is not None)
    expected = physical_publication_plan(layout, rows, regions).kernel_source()
    metadata = owner["module"]["metadata"]
    if pin(metadata["path"]) != metadata:
        raise ValueError("Scheduled AdamW compiler metadata changed")
    program = read(metadata["path"])["programs"][owner["interface"]["program_index"]]
    operations = [op for op in program["operations"] if op["type_type"] != "DeallocateOp"]
    if lane is None:
        terminal = operations[-1]
    else:
        from tt_finetune.runtime.native_plural_terminal import _publication

        proof = _publication(program, lane=lane, port=output["position"])
        if proof["old_state_input_port"] != writer["position"]:
            raise ValueError("Typed AdamW aliases a different lane's input")
        terminal = operations[proof["publication_operation_index"]]
    if terminal["type_type"] != "GenericOp":
        raise ValueError("Scheduled AdamW aliased output must end with the physical publisher")
    publish = terminal["type"]
    operands = publish["io_tensors"]
    descriptor = publish["program"]
    kernel, = descriptor["kernels"]
    address_args = [dict(arg_type="KernelArgBufferAddressOfTensor", arg=dict(operand_index=i))
                    for i in range(3)]
    if (len(operands) != 3 or operands[0]["global_id"] != output["global_id"]
            or operands[2]["global_id"] != output["global_id"]
            or operands[1]["global_id"] == output["global_id"]
            or any(port["desc"] != output["descriptor"] for port in operands)
            or kernel["source"] != expected or kernel["common_rt_args"] != dict(args=address_args)
            or kernel["config_type"] != "ReaderKernelConfig" or kernel["rt_args"]
            or descriptor["semaphores"]):
        raise ValueError("Scheduled AdamW state alias differs from the original page-local publisher")
    return destination


def scheduled_destinations(regions, update, layout):
    from tt_finetune.runtime.native_plural_terminal import lane_layout, typed_manifest

    states = state_lanes(update["state_output"])
    old_states = state_lanes(update["state_input"])
    if len(states) == 1:
        return (_scheduled_destination(regions[update["regions"][-1]], old_states[0], states[0], layout),)
    lanes = typed_manifest(layout)["lanes"]
    destinations = []
    for old, state, lane in zip(old_states, states, lanes, strict=True):
        owner, = [regions[name] for name in update["regions"] if state in regions[name]["outputs"].values()]
        destinations.append(_scheduled_destination(owner, old, state, lane_layout(lane), lane=lane))
    if len(set(destinations)) != len(destinations):
        raise ValueError("Distinct AdamW lanes cannot publish to the same destination")
    return tuple(destinations)


def _counter_bindings(fragment, counter, update, creators, values):
    inputs = update["update_inputs"]
    decay_role = inputs["decay"]
    decay, = [op for op in creators if op.get("initializer") == decay_role]
    layout, = [op for op in creators if op["kind"] == "toLayout" and op["inputs"] == decay["outputs"]]
    initializer = fragment["initializers"][decay_role]
    if (decay_role not in counter["decay_roles"] or decay["shape"] != [32, 32] or decay["data_type_enum"] != 2
            or layout["outputs"] != [values[decay_role]] or initializer["bytes"] != 2048
            or initializer["sha256"] != counter["decay_sha256"]):
        raise ValueError("Qualified packed AdamW needs the original BF16 decay conversion")
    factory = dict(decay, kind="create_borrowed_host")
    destinations = [values[inputs[field]] for field in SCALAR_FIELDS] + decay["outputs"]
    if len(set(destinations)) != 3:
        raise ValueError("Qualified counter outputs cannot share scalar owners")
    bindings = [dict(kind="scalar", destination=cell, port=port)
                for port, cell in enumerate(destinations)]
    return [op for op in creators if op is not decay], bindings, factory


def _stationary_carry(chosen, regions, recurrence, values, reserve):
    # Prepare all reads and transfers before the recurrent cells are rebound.
    prefix = recurrence["prefix"]
    recurrence_body, = recurrence["variants"]
    first_repeat, repeat = [], []
    history = {}
    for producer in recurrence_body["carry_depths"]:
        key = producer["producer_region"], producer["output_port"]
        depth = producer["max_updates_back"]
        if producer["producer_phase"] != 0 or not 0 < depth <= prefix:
            raise ValueError("Direct recurrence is missing a startup state generation")
        result, descriptor = _port(regions[chosen[-1]["regions"][key[0]]], "outputs", key[1])
        candidates = [values[result]]
        for age in range(1, depth):
            holder = reserve()
            original, observed = _port(regions[chosen[prefix - age]["regions"][key[0]]], "outputs", key[1])
            if observed != descriptor:
                raise ValueError("Startup carry changed the recurrent producer layout")
            first_repeat.append((holder, values[original]))
            repeat.append((holder, candidates[-1]))
            candidates.append(holder)
        history[key] = candidates, descriptor
    prototype = chosen[-1]
    for carry in recurrence_body["carry_ports"]:
        index, position = carry["region"], carry["input_port"]
        region = regions[prototype["regions"][index]]
        port = region["interface"]["port_bindings"]["inputs"][position]
        destination = region["inputs"][port["name"]]
        key = carry["producer_region"], carry["output_port"]
        age = carry["producer_updates_back"]
        roots, descriptor = history[key]
        entry_port = carry.get("entry_output_port", key[1])
        if entry_port != key[1] and (prefix, age) != (1, 1):
            raise ValueError("A distinct first export requires the original entry binding")
        expected, observed = _port(regions[chosen[prefix - age]["regions"][key[0]]], "outputs", entry_port)
        if destination != expected or observed != descriptor:
            raise ValueError("Direct recurrence changes a startup handoff")
        cell = values[destination]
        prior = roots[age - 1]
        if cell != prior:
            first_repeat.append((cell, values[expected]))
        repeat.append((cell, prior))
    return first_repeat, repeat


def _periodic_carry(chosen, regions, recurrence, values):
    """Resolve compiled external readers to the original recurring producers."""
    prefix, period = recurrence["prefix"], recurrence["period"]
    result = []
    for phase, variant in enumerate(recurrence["variants"]):
        prototype = prefix + phase
        entry, repeat = [], []
        for carry in variant["carry_ports"]:
            consumer = regions[chosen[prototype]["regions"][carry["region"]]]
            destination, _ = _port(consumer, "inputs", carry["input_port"])
            age, producer = carry["producer_updates_back"], carry["producer_region"]
            if not 0 < age <= period or prototype < age:
                raise ValueError("Periodic Direct carry exceeds the original live phase history")
            source_phase = (phase - age) % period
            if source_phase != carry["producer_phase"]:
                raise ValueError("Periodic Direct carry changed its compiler producer phase")
            port = carry["output_port"]
            incoming, initial_descriptor = _port(regions[chosen[prototype - age]["regions"][producer]],
                "outputs", carry.get("entry_output_port", port))
            recurring, recurring_descriptor = _port(regions[chosen[prefix + source_phase]["regions"][producer]],
                "outputs", port)
            if destination != incoming or initial_descriptor != recurring_descriptor:
                raise ValueError("Periodic Direct carry changes its compiled value or typed layout")
            entry.append((values[destination], values[incoming]))
            repeat.append((values[destination], values[recurring]))
        result.append((entry, repeat))
    return result


def emit_direct_schedule(fragment, regions, *, updates, recurrence, initialization, update_creators, losses,
                         qualified_counter=None, emit_physical_boundaries=False, scheduled_state_layout=None,
                         defer_optimizer_scratch=False):
    """Emit the original liveness ABI from verified repeating compiled bodies."""
    prefix, period = recurrence["prefix"], recurrence["period"]
    chosen = updates[:prefix + period]
    if ([update["regions"] for update in chosen[:prefix]] != recurrence["startup_regions"]
            or [update["regions"] for update in chosen[prefix:]] != [row["regions"] for row in recurrence["variants"]]
            or len(chosen) != prefix + period or len(update_creators) != len(chosen) or len(losses) != len(chosen)):
        raise ValueError("Direct update body no longer matches the recurrence proof")
    spans, values = _regions_and_cells(fragment, regions)
    labels = list(dict.fromkeys([*fragment["cell_labels"],
                                *(cell for ops in (initialization, *update_creators)
                                  for op in ops for cell in (*op["inputs"], *op["outputs"]))]))
    next_cell = max(labels) + 1

    def reserve():
        nonlocal next_cell
        cell = next_cell
        next_cell += 1
        labels.append(cell)
        return cell

    if period == 1:
        carry = [_stationary_carry(chosen, regions, recurrence, values, reserve)]
    else:
        carry = _periodic_carry(chosen, regions, recurrence, values)

    final_layouts = tuple(_result(regions, chosen[-1], state)
                          for state in state_lanes(chosen[-1]["state_output"]))
    plural = len(final_layouts) > 1
    final_device = tuple(reserve() for _ in final_layouts)
    final_host = tuple(reserve() for _ in final_layouts)
    blocks = {}
    schedule = []
    loss_slots = []
    layouts = list(fragment["layouts"])
    physical_phases = {}
    terminal_states = {}
    state_destinations = {}
    loss_observations = {}
    accumulated = "input_window_variants" in fragment
    names = ["first", *(f"startup_{step}" for step in range(2, prefix + 1)),
             *(f"cycle_{phase}" for phase in range(period))]
    for ordinal, (update, creators, window_losses, name) in enumerate(
            zip(chosen, update_creators, losses, names, strict=True)):
        states = state_lanes(update["state_output"])
        if tuple(_result(regions, update, state) for state in states) != final_layouts:
            raise ValueError("Terminal optimizer state changed layout between updates")
        completion = reserve()
        if isinstance(window_losses, str):  # Also accept legacy single-update diagnostic callers.
            window_losses = [window_losses]
        descriptors = [_result(regions, update, loss) for loss in window_losses]
        if any(descriptor["shape"] != [] for descriptor in descriptors):
            raise ValueError("A Direct update needs the actual scalar loss boundary")
        repeating = ordinal >= prefix
        first_repeat, repeat = carry[ordinal - prefix] if repeating else ([], [])
        scalar_bindings = []
        dynamic = repeating and qualified_counter is not None
        if dynamic:
            creators, scalar_bindings, decay_factory = _counter_bindings(
                fragment, qualified_counter, update, creators, values)
        prelude, update_spans = _place_scratch_seeds(
            creators, {region: spans[region] for region in update["regions"]},
            fragment["initializers"], regions, defer_optimizer_scratch=defer_optimizer_scratch)
        if repeating and period == 1 and update["destination"] is not None:
            entry_destination = recurrence.get("entry_optimizer_destination")
            transport = _optimizer_state_transport(
                update, regions, update_spans, values, layouts, first_repeat, repeat, reserve,
                entry_destination=entry_destination)
            if entry_destination is not None and transport is None:
                raise ValueError("Direct recurrence cannot verify the original optimizer destination transport")
            if transport is not None:
                first_repeat, repeat = transport
        observations = []
        for loss, descriptor in zip(window_losses[:-1], descriptors[:-1], strict=True):
            (producer,) = [region for region, span in update_spans.items()
                           if values[loss] in span[-1]["outputs"]]
            observation = _readback(descriptor, values[loss], reserve())
            update_spans[producer] = [*update_spans[producer], observation]
            observations.append(observation)
        body = [*prelude, *(op for span in update_spans.values() for op in span),
                _readback(descriptors[-1], values[window_losses[-1]], completion)]
        if accumulated:
            observations.append(body[-1])
            loss_observations[name] = [dict(micro=micro, event=body.index(op))
                                       for micro, op in enumerate(observations)]
        if not {cell for op in body for cell in (*op["inputs"], *op["outputs"])} <= set(labels):
            raise ValueError("A Direct update refers to an unknown runtime cell")
        blocks[name] = body
        if emit_physical_boundaries:
            physical_phases[name] = _physical_boundaries(update, regions, update_spans, prelude, body,
                                                         accumulated=accumulated)
            cells = [values[state] for state in states]
            terminal_states[name] = cells if plural else cells[0]
            destination = update["destination"]
            destinations = ((destination,) if destination is not None
                            else scheduled_destinations(regions, update, scheduled_state_layout))
            cells = [values[destination] for destination in destinations]
            state_destinations[name] = cells if plural else cells[0]
        if {row["destination"] for row in scalar_bindings} & {target for target, _ in (*repeat, *first_repeat)}:
            raise ValueError("Qualified scalar bindings overlap a carried activation or optimizer state")
        schedule.append(dict(block=name, completion_index=len(body)-1, dynamic_scalar=dynamic,
                             bindings=[*_parallel_cell_bindings(repeat), *scalar_bindings],
                             entry_bindings=[*_parallel_cell_bindings(first_repeat, include_identity=True),
                                             *scalar_bindings],
                             final_bindings=_parallel_cell_bindings(
                                 zip(final_device, (values[state] for state in states), strict=True))))
        loss_slots.append(completion)
    training_regions = {region for update in updates for region in update["regions"]}
    counter_regions = set(qualified_counter["scalar_regions"][prefix-1:]) if qualified_counter else set()
    blocks["initialization"] = [*initialization, *(op for name in regions if name not in training_regions | counter_regions
                                                  for op in spans[name])]
    blocks["finalization"] = [_readback(layout, cell, output)
                              for layout, cell, output in zip(final_layouts, final_device, final_host, strict=True)]
    first, startup, cycle = schedule[0], schedule[1:prefix], schedule[prefix:]
    last_prefix = (startup[-1] if startup else first)["final_bindings"]
    liveness_input = dict(
        schema="experimental_compact_training_program_variants_v3",
        blocks=blocks, cell_labels=labels, trace_replay=False,
        completion_indices={"first": first["completion_index"]},
        completion_keep_cells={"first": []}, all_submit_inputs_MAY_READ_WRITE=True,
        no_physical_alias_or_readonly_credit=True, bootstrap_cache_input_cells_retained_through_device_close=[],
        variant_schedule=dict(version=1, startup=startup, cycle=cycle, minimum_runtime_steps=prefix,
                              startup_final_bindings=last_prefix),
    )
    if period > 1 or plural:
        liveness_input["variant_schedule"]["startup_final_bindings_by_step"] = {
            str(index): row["final_bindings"] for index, row in enumerate(schedule[:prefix], 1)
        }
    plan = compile_liveness(liveness_input)
    unresolved = backward(blocks["initialization"],
                          backward(blocks["first"], plan["completion_keep_cells"]["first"]))
    if unresolved:
        # The recurring fixed point also keeps roots produced later in the
        # first traversal. Their readers execute after the cycle wraps.
        # Require a compiled writer and simulate the exact entry schedule.
        later_outputs = {cell for name in names[1:] for op in blocks[name] for cell in op["outputs"]}
        if period == 1 or unresolved - later_outputs:
            raise ValueError("Direct initialization leaves an unresolved live Native owner")
        simulate(plan, recurrence["symbolic_updates"])
    if "direct_phased_input_completion" in fragment:
        from .direct_phased_recurrence import PHASED_COMPLETION_CAPABILITY
        if accumulated:
            raise ValueError("Phased input markers cannot be used as accumulation variants")
        plan["direct_phased_input_completion"] = fragment["direct_phased_input_completion"]
        plan.setdefault("required_runtime_capabilities", []).append(PHASED_COMPLETION_CAPABILITY)
    plan["loss_cells"] = loss_slots
    if plural:
        plan["final_optimizer_cells"] = list(final_host)
    else:
        plan["final_optimizer_cell"] = final_host[0]
    plan["layouts"] = layouts
    if accumulated:
        plan.update(gradient_accumulation_steps=fragment["gradient_accumulation_steps"],
            input_window_variants=fragment["input_window_variants"],
            body_input_window_variant=dict(zip(names, fragment["update_window_slots"], strict=True)),
            body_loss_observations=loss_observations,
            source_phase_label_contract="ORDERED_MICROBATCH_SOURCE_REGIONS_V1",
            required_runtime_capabilities=["ordered_optimizer_update_windows_v1",
                                           "direct_ordered_optimizer_update_windows_v1"])
    if qualified_counter is not None:
        plan["scalar_module"] = qualified_counter["module"]
        plan["decay_factory"] = decay_factory
    if emit_physical_boundaries:
        initial = [values[state] for state in state_lanes(updates[0]["state_input"])]
        plan["direct_physical_boundaries"] = dict(
            phase_partitions=physical_phases, terminal_optimizer_cells=terminal_states,
            optimizer_destination_cells=state_destinations,
        )
        if plural:
            plan["direct_physical_boundaries"]["initial_optimizer_cells"] = initial
        else:
            plan["direct_physical_boundaries"]["initial_optimizer_cell"] = initial[0]
        if "module_predecoder_output_cell" in fragment:
            plan["direct_physical_boundaries"]["module_predecoder_output_cell"] = fragment[
                "module_predecoder_output_cell"]
    return plan
