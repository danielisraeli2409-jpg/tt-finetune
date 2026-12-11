"""Pass freshly compiled Native owners to the original physical planner."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from time import monotonic

from .direct_schedule import state_lanes
from .liveness import compile_liveness, simulate
from .original_frozen_lookup import FIRST_UPLOAD_POLICY, FROZEN, direct_lookup_upload
from .ownership import reserve_fixed_optimizer_snapshots, select_streamed_identity_resets
from .planning import DIRECT_FIXED_GEOMETRY_CONTRACT, _ordered_blocks_identity, verify_direct_placement
from .preparation_lifetimes import prepare as prepare_original_lifetimes
from .structural import pin, read


# These are the original direct schedule's separate command and physical
# safety reservations. The graph's optional retention shares their budget.
DIRECT_COMMAND_RESERVATION_BYTES = 1 << 30
DIRECT_SAFETY_RESERVATION_BYTES = 1 << 30


def _recordable_program(program, *, directory, tools, profile, original_recorded_full=None,
                        original_reader_scope=False):
    from tt_finetune.runtime.native_literal_constants import CREATOR_TOOL, hoist_source_literal_constants

    if CREATOR_TOOL not in tools["helpers"]:
        raise ValueError("Direct Resident planning requires the original typed creator linker")
    lowered = hoist_source_literal_constants(program, directory=directory / "literal-ports",
        tools=tools, profile=profile, original_recorded_full=original_recorded_full,
        device_bf16=(original_recorded_full is None
                     and program.get("original_frozen_static_upload_order") is True
                     and not program["variant_schedule"]["startup"]
                     and len(program["variant_schedule"]["cycle"]) == 1
                     and original_reader_scope))
    if "direct_phased_input_completion" in lowered:
        from .direct_phased_recurrence import bind_relocated_markers
        bind_relocated_markers(program, lowered)
    scope = lowered["source_HOST_creation_lowering"]
    retained = scope["original_paged_recorded_Full"]["site"] if original_recorded_full is not None else None
    if scope["after"]["unprotected_record_HOST_creation_sites"] != ([retained] if retained else []):
        raise ValueError("Direct Resident schedule retains an unplanned HOST creation")
    patches = lowered.get("experimental_source_literal_tensor_inputs", {}).get("patches", ())
    if not patches:
        return lowered
    inserted = {}
    for patch in patches:
        inserted.setdefault(patch["block"], []).append((patch["original_event"], 2 * len(patch["additions"])))
    boundaries = lowered["direct_physical_boundaries"]
    for block, rows in boundaries["phase_partitions"].items():
        for part in rows:
            for key in ("start_event", "end_event_exclusive"):
                index = part[key]
                part[key] += sum(count for event, count in inserted.get(block, ()) if event < index)
    return compile_liveness(lowered)


def bind_optimized_phases(original, linked, *, rederive_completion=False):
    """Seal the original linker's remapped phases for the physical planner."""
    owner = linked["experimental_owned_forward"]
    phase_plan = owner["phase_plan"]
    if pin(phase_plan["path"]) != phase_plan:
        raise ValueError("Original attention linker phase plan changed")
    phases = read(phase_plan["path"])["phase_partitions"]
    boundaries = original["direct_physical_boundaries"]
    if (linked["direct_physical_boundaries"] != boundaries
            or (not rederive_completion and original["completion_keep_cells"] != linked["completion_keep_cells"])
            or set(phases) != set(boundaries["phase_partitions"])):
        raise ValueError("Original attention linker changed direct update owners")
    if rederive_completion:
        from .liveness import simulate

        # The original outer-layout link keeps equivalent live generations.
        # Recompute declared wrapper keeps after those exact use edges change.
        # Recurrence, phase boundaries and external owners remain fixed.
        if any(original[name] != linked[name] for name in
               ("variant_schedule", "completion_keep_cells", "completion_indices",
                "bootstrap_cache_input_cells_retained_through_device_close")):
            raise ValueError("Original outer layout link changed recurrence or boundary owners")
        linked = compile_liveness(linked)
        for steps in (5, 24):
            simulate(linked, steps)
    blocks = {name: linked["blocks"][name] for name in phases}
    for name, terminal in boundaries["terminal_optimizer_cells"].items():
        published = {cell for op in blocks[name] if op["kind"] == "submit" for cell in op["outputs"]}
        if set(state_lanes(terminal)) - published:
            raise ValueError("Original attention linker changed a direct optimizer output")
    linked["direct_physical_boundaries"] = dict(boundaries, phase_partitions=phases)
    linked["direct_placement_scope"] = dict(original["direct_placement_scope"],
        ordered_blocks_sha256=_ordered_blocks_identity(blocks),
        phase_partitions_sha256=_ordered_blocks_identity(phases),
        variant_schedule_sha256=_ordered_blocks_identity(linked["variant_schedule"]))
    verify_direct_placement(linked, phases, blocks)
    return linked


def restore_original_static_upload_order(program, *, directory):
    """Stage fixed training-only uploads at their first original input port."""
    variants = program["variant_schedule"]
    if FROZEN not in program or variants["startup"] or len(variants["cycle"]) != 1:
        return program
    lookup = read(program[FROZEN]["binding"]["path"])
    if lookup["matrix_storage"] != program["CPU_initializer_source"]:
        return program
    matrix = lookup["BF16_weight_slice"]
    blocks = program["blocks"]
    initialization, first = blocks["initialization"], blocks["first"]
    shared = direct_lookup_upload(program, lookup) if program.get(FIRST_UPLOAD_POLICY) is True else None
    shared_upload = shared[2] if shared is not None and shared[0] == "initialization" else None
    owners = program["experimental_owned_forward"]
    protected = (set(owners["optimizer_state_cells"]) | set(owners["final_optimizer_state_cells"])
                 | set(program["bootstrap_cache_input_cells_retained_through_device_close"]))
    for variant in variants["cycle"]:
        protected.update(row["source"] for key in ("entry_bindings", "bindings", "final_bindings")
                         for row in variant[key] if row["kind"] == "cell"
                         and row["source"] != row["destination"])
    source_factories = {cell: op for op in initialization for cell in op["outputs"]}
    initial_uses = Counter(cell for op in initialization for cell in op["inputs"])
    training_uses = {cell for name, body in blocks.items() if name != "initialization"
                     for op in body for cell in op["inputs"]}
    writers = Counter(cell for body in blocks.values() for op in body for cell in op["outputs"])
    consumers = {}
    for index, op in enumerate(first):
        for port, cell in enumerate(op["inputs"]):
            consumers.setdefault(cell, (index, port, op["kind"]))
    deferred = defaultdict(list)
    retained = []
    for op in initialization:
        if (op["kind"] == "toLayout" and set(op) == {"kind", "inputs", "outputs", "layout", "retain_option"}
                and len(op["inputs"]) == len(op["outputs"]) == 1):
            source, = op["inputs"]
            target, = op["outputs"]
            factory = source_factories.get(source, {})
            recipe = program["initializers"].get(factory.get("initializer"), {})
            consumer = consumers.get(target)
            if (factory.get("kind") in {"create_owned_host", "create_borrowed_host"}
                    and not factory["inputs"] and recipe.get("kind") == "CPU_creator_segment"
                    and factory["data_type_enum"] in (0, 2) and factory["itemsize"] in (2, 4)
                    and (op is shared_upload
                         or (recipe["offset"], recipe["bytes"]) != (matrix["byte_offset"], matrix["bytes"]))
                    and source not in protected and source not in training_uses and initial_uses[source] == 1
                    and target not in protected and not initial_uses[target]
                    and writers[source] == writers[target] == 1 and consumer is not None
                    and consumer[2] == "submit"):
                index, port, _ = consumer
                deferred[index].append((port, op))
                continue
        retained.append(op)
    if not deferred:
        return program
    staged, remap = [], {}
    for index, op in enumerate(first):
        remap[index] = len(staged)
        staged.extend(row for _, row in sorted(deferred.get(index, ()), key=lambda row: row[0]))
        staged.append(op)
    remap[len(first)] = len(staged)
    changed = compile_liveness(dict(program,
        blocks=dict(blocks, initialization=retained, first=staged),
        completion_indices=dict(program["completion_indices"], first=remap[program["completion_indices"]["first"]])))
    if any(changed[key] != program[key] for key in ("completion_keep_cells", "variant_schedule")):
        raise ValueError("Original static upload placement changed the recurrent lifetime proof")
    boundaries = changed["direct_physical_boundaries"]
    phases = boundaries["phase_partitions"]
    phases["first"] = [dict(row, start_event=remap[row["start_event"]],
                            end_event_exclusive=remap[row["end_event_exclusive"]]) for row in phases["first"]]
    phase_path = directory / "ORIGINAL_STATIC_UPLOAD_PHASE_PLAN.json"
    phase_record = read(owners["phase_plan"]["path"])
    with phase_path.open("x") as stream:
        json.dump(dict(phase_record, phase_partitions=phases), stream, separators=(",", ":"))
        stream.write("\n")
    updated_owner = changed["experimental_owned_forward"]
    updated_owner.update(phase_plan=pin(phase_path), end_event_exclusive=remap[owners["end_event_exclusive"]])
    training = {name: changed["blocks"][name] for name in phases}
    changed["direct_placement_scope"].update(ordered_blocks_sha256=_ordered_blocks_identity(training),
                                            phase_partitions_sha256=_ordered_blocks_identity(phases))
    verify_direct_placement(changed, phases, training)
    for count in (5, 24):
        simulate(changed, count)
    return changed


def restore_packed_state_upload_order(program, *, stage_companion_uploads=True):
    """Place original packed state input uploads immediately before their consumers."""
    scope = program["experimental_owned_forward"]
    roots = scope["optimizer_state_cells"]
    if len(roots) != 3 or not program.get("original_finite_streamed_reset_horizon"):
        return program
    init = program["blocks"]["initialization"]
    if any(op["kind"] not in ("create_owned_host", "create_borrowed_host", "toLayout", "submit")
           for op in init):
        return program
    writers, users = defaultdict(list), defaultdict(list)
    for index, op in enumerate(init):
        for cell in op["outputs"]:
            writers[cell].append(index)
        for cell in op["inputs"]:
            users[cell].append(index)
    # Use the physical packed-state extent, including the original rank padding.
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    descriptors = []
    for cell in roots:
        indices = writers[cell]
        if len(indices) != 1 or (op := init[indices[0]])["kind"] != "submit":
            return program
        metadata = modules[op["binary_id"]]
        if pin(metadata["path"]) != metadata:
            raise ValueError("Packed state writer metadata changed")
        ports = read(metadata["path"])["programs"][op["program"]]["outputs"]
        descriptors.append(ports[op["outputs"].index(cell)]["desc"])
    shape = descriptors[0]["shape"]
    if (not all(d == descriptors[0] for d in descriptors)
            or descriptors[0]["layout"]["memory_desc"]["data_type"] != "BFloat16"
            or len(shape) != 2 or shape[0] % 3 or shape[1] != 32):
        return program
    lane_shape = [shape[0] // 3, shape[1]]
    other_uses = {cell for name, block in program["blocks"].items() if name != "initialization"
                  for op in block for cell in op["inputs"]}
    protected = (other_uses | set(roots) | set(scope["final_optimizer_state_cells"])
                 | set(program["bootstrap_cache_input_cells_retained_through_device_close"]))

    def private_upload(cell, accepted_shapes, dtype):
        if cell in protected or len(writers[cell]) != 1 or len(users[cell]) != 1:
            return None
        index, = writers[cell]
        upload = init[index]
        if (upload["kind"] != "toLayout" or upload["retain_option"] != 1
                or len(upload["inputs"]) != 1 or upload["outputs"] != [cell]):
            return None
        backing, = upload["inputs"]
        if backing in protected or len(writers[backing]) != 1 or users[backing] != [index]:
            return None
        creator_index, = writers[backing]
        consumer, = users[cell]
        creator = init[creator_index]
        recipe = program["initializers"].get(creator.get("initializer"), {})
        if (creator["kind"] not in ("create_owned_host", "create_borrowed_host")
                or creator["inputs"] or creator["outputs"] != [backing]
                or (creator["data_type_enum"], creator["itemsize"]) != dtype
                or creator["shape"] not in accepted_shapes or creator["bytes"] != recipe.get("bytes")
                or recipe.get("kind") not in ("CPU_creator_segment", "original_literal_prefix_zero_tail_v1")
                or init[consumer]["kind"] != "submit" or not creator_index < index < consumer):
            return None
        return consumer, (creator_index, index)

    pending, visited = defaultdict(dict), set()
    work = list(roots)
    while work:
        cell = work.pop()
        if cell in visited:
            continue
        visited.add(cell)
        indices = writers[cell]
        if len(indices) != 1:
            return program
        index, = indices
        op = init[index]
        if op["kind"] == "submit":
            work.extend(op["inputs"])
        elif op["kind"] == "toLayout":
            placement = private_upload(cell, (shape, lane_shape), (2, 2))
            if placement is not None:
                consumer, pair = placement
                pending[consumer][cell] = pair
    if not any(len(pairs) == 3 and all(init[i]["shape"] == lane_shape for i, _ in pairs.values())
               for pairs in pending.values()):
        return program

    if stage_companion_uploads:
        # The original packed initializer stages the scalar companion copies
        # alongside their compiled consumers. Keep only copies carried into the
        # same AdamW submit as the packed state in every training body.
        companion_cells = None
        for block, phases in program["direct_physical_boundaries"]["phase_partitions"].items():
            optimizer = phases[-1]
            updates = [op for op in program["blocks"][block][optimizer["start_event"]:optimizer["end_event_exclusive"]]
                       if op["kind"] == "submit" and set(roots).intersection(op["inputs"])]
            if len(updates) != 1:
                companion_cells = set()
                break
            inputs = set(updates[0]["inputs"])
            companion_cells = inputs if companion_cells is None else companion_cells & inputs
        for output in sorted((companion_cells or set()) - set(roots)):
            if len(writers[output]) != 1:
                continue
            consumer, = writers[output]
            call = init[consumer]
            if call["kind"] != "submit" or len(call["inputs"]) != 2 or call["outputs"] != [output]:
                continue
            identity = modules[call["binary_id"]]
            if pin(identity["path"]) != identity:
                raise ValueError("Packed optimizer companion metadata changed")
            compiled = read(identity["path"])["programs"][call["program"]]
            operations = compiled["operations"]
            if ([op["type_type"] for op in operations] != ["GenericOp", "DeallocateOp"]
                    or len(compiled["inputs"]) != 2 or len(compiled["outputs"]) != 1):
                continue
            destination, source = compiled["inputs"]
            result, = compiled["outputs"]
            descriptor = result["desc"]
            release = operations[-1]["type"]
            if (destination["global_id"] != result["global_id"]
                    or destination["desc"] != descriptor or source["desc"] != descriptor
                    or release["in"]["global_id"] != source["global_id"] or release["force"] is not False):
                continue
            dtype = {"BFloat16": (2, 2), "Float32": (0, 4)}.get(
                descriptor["layout"]["memory_desc"]["data_type"])
            if dtype is None:
                continue
            uploads = {cell: private_upload(cell, (descriptor["shape"],), dtype) for cell in call["inputs"]}
            if all(item is not None and item[0] == consumer for item in uploads.values()):
                pending[consumer].update({cell: item[1] for cell, item in uploads.items()})
    moved = {index for pairs in pending.values() for pair in pairs.values() for index in pair}
    staged = []
    for index, op in enumerate(init):
        if index not in moved:
            pairs = pending.get(index, {})
            for cell in dict.fromkeys(op["inputs"]):
                if cell in pairs:
                    staged.extend(init[i] for i in pairs[cell])
            staged.append(op)
    if len(staged) != len(init):
        raise ValueError("Packed state upload placement lost an initialization operation")
    changed = dict(program, blocks=dict(program["blocks"], initialization=staged))
    simulate(changed, scope["training_steps"])
    return changed


def link_direct_program(program, recurrence, *, directory, steps, tools, phase_timings, profile,
                        allow_original_paged=False, compiler_descriptor=None):
    """Link the compiled numerical program before per-invocation physical planning."""
    from .normalization import (
        DIRECT_PREPACKED_PRIVATE_OPTIONAL_PASSES,
        DIRECT_PHI_SNAPSHOT_CELLS, DIRECT_PREPACKED_PRIVATE_PASSES, DIRECT_PRIVATE_POSTLINK_PASSES,
        DIRECT_PRIVATE_PREFIX, defer_prepacked_private_inputs, direct_packed_phi_snapshot_cells,
        direct_prepacked_private_prefix_ports, direct_private_prefix_ports,
        normalize_private_inputs, qualified_private_input_policy,
    )
    from .optimization import (
        optimize_original_program, original_direct_window_modules, original_shared_packed_windows,
    )
    from .original_direct_paged import BINDING, qualify_creator, selected_scope
    from .original_attention_variants import direct_reader_transport_scope
    from .original_bounded_state_transfer import PAGED_STATE_PAIR

    geometry = program["geometry"]
    # These modules already match the original numerical and physical input
    # contracts. The original normalization linker preserves their exact
    # payload and independently proves private-copy and wrapper ownership.
    started = monotonic()
    selected, historical = selected_scope(program, recurrence, steps=steps) if allow_original_paged else (set(), None)
    scope = None
    if historical is None:
        selected, scope = qualified_private_input_policy(program, steps=steps, initial_optimizer_step=0)
    original_adaptive_owners = bool(scope and scope.get("transport") == "original_adaptive_L1_and_literal_identity")
    # The original window linker consumes the unwrapped packed allocator
    # port. The complete original private-input scope already owns its
    # matching packed ports via the qualified normalization prefix.
    windows = original_direct_window_modules(program)
    if not original_adaptive_owners and historical is None:
        selected.difference_update(windows)
    # Preserve the input layouts of the original packed-window and exact
    # shared-backward composition. Standalone prefixes change the producer
    # generations seen by that linker. An independently qualified complete
    # normalization scope still owns its declared physical input contracts.
    if (selected and windows and scope is None and historical is None and not program["variant_schedule"]["startup"]
            and original_shared_packed_windows(program)):
        selected.clear()
    if (selected and scope is None and historical is None and profile is not None
            and len(profile["devices"]) == 1 and defer_prepacked_private_inputs(program, steps=steps)):
        selected.clear()
    early_snapshot_roots = []
    if selected:
        lanes = () if profile is None else profile["devices"]
        if historical is not None:
            # This compiler scope selects the original paged command and
            # optimizer transfer contracts together. Preserve the two banks
            # as the bounded transfer owners during private input linking.
            initialized = {cell for op in program["blocks"]["initialization"] for cell in op["outputs"]}
            pair = direct_packed_phi_snapshot_cells(program, initialized_owners=initialized)
            if pair and program["direct_physical_boundaries"]["initial_optimizer_cell"] in initialized:
                program = dict(program, **{PAGED_STATE_PAIR: pair})
        if original_adaptive_owners:
            # The original adaptive plan already reserves its initialized
            # optimizer banks below. Expose that proof to the private ABI pass
            # before it has to preserve a layout copy for an unowned phi.
            initialized = {cell for op in program["blocks"]["initialization"] for cell in op["outputs"]}
            roots = direct_packed_phi_snapshot_cells(program, initialized_owners=initialized)
            initial_owner = program["direct_physical_boundaries"]["initial_optimizer_cell"]
            if roots and initial_owner in initialized:
                owner = dict(optimizer_state_cells=sorted([initial_owner, *roots]),
                             **{DIRECT_PHI_SNAPSHOT_CELLS: roots})
                candidate = dict(program, experimental_owned_forward=owner)
                reserve_fixed_optimizer_snapshots(candidate)
                if owner.get("preallocate_persistent_state_phi_snapshots") is True:
                    program, early_snapshot_roots = candidate, roots
        program = normalize_private_inputs(program, directory=directory / "private-inputs",
            only_modules=selected, trusted_metal_root=lanes[0]["metal_root"] if len(lanes) == 1 else None,
            offer_prepacked_snapshots=(scope is None and historical is None and len(lanes) == 1))
        if not early_snapshot_roots:
            early_snapshot_roots = program.get("experimental_owned_forward", {}).get(DIRECT_PHI_SNAPSHOT_CELLS, [])
        if early_snapshot_roots:
            # The early proof lives in the normalization parent. The runtime
            # still receives the complete original owner pool constructed below.
            del program["experimental_owned_forward"]
    recorded_full = None
    if historical is not None:
        normalization = read(directory / "private-inputs/RESULT.json")
        if {int(key) for key in normalization["selected_ports_by_binary"]} != selected:
            raise ValueError("Original paged private owner cohort did not fully normalize")
        recorded_full, creator = qualify_creator(program, historical, directory=directory / "paged-creator",
            normalization=directory / "private-inputs/RESULT.json", compiler_descriptor=compiler_descriptor)
        program[BINDING] = creator
    phase_timings["original_private_input_normalization_seconds"] = monotonic() - started
    # An exact typed initialization is a graph input. Relocate any compiled
    # HOST creation before deriving phase, retirement or allocation decisions.
    started = monotonic()
    original_reader_scope = (program.get("original_frozen_static_upload_order") is True
                             and recorded_full is None
                             and not program["variant_schedule"]["startup"]
                             and len(program["variant_schedule"]["cycle"]) == 1
                             and bool(direct_reader_transport_scope(program)))
    program = _recordable_program(program, directory=directory, tools=tools, profile=profile,
                                  original_recorded_full=recorded_full,
                                  original_reader_scope=original_reader_scope)
    phase_timings["literal_creator_link_seconds"] = monotonic() - started
    started = monotonic()
    select_streamed_identity_resets(program)
    boundaries = program["direct_physical_boundaries"]
    variants = program["variant_schedule"]
    names = ["first", *(row["block"] for row in variants["startup"] + variants["cycle"])]
    blocks = {name: program["blocks"][name] for name in names}
    prefix, period = recurrence["prefix"], recurrence["period"]
    terminal = boundaries["terminal_optimizer_cells"]
    destinations = boundaries["optimizer_destination_cells"]
    initial = state_lanes(boundaries.get("initial_optimizer_cells", boundaries.get("initial_optimizer_cell")))
    if (prefix != len(variants["startup"]) + 1 or period != len(variants["cycle"])
            or steps < 1 or recurrence["symbolic_updates"] < prefix + 3 * period
            or recurrence["verified_operand_joins"] <= 0
            or set(boundaries["phase_partitions"]) != set(names)
            or terminal.keys() != blocks.keys() or destinations.keys() != blocks.keys()):
        raise ValueError("Direct placement requires the complete compiler schedule and recurrence")
    initialized = {cell for op in program["blocks"]["initialization"] for cell in op["outputs"]}
    if set(initial) - initialized or len(set(initial)) != len(initial):
        raise ValueError("Direct placement requires the initialized packed optimizer owner")
    # Destination banks can be initialized once or supplied through a verified
    # recurrence edge. Sample the real initial banks before command recording.
    cycle_entries = {body["block"]: {row["destination"]: row["source"]
        for row in body["entry_bindings"] if row["kind"] == "cell"} for body in variants["cycle"]}
    initial_state_owners = set(initial)
    modules = {item["image"]["binary_id"]: item for item in program["modules"]}
    for name, terminal_state in terminal.items():
        entries = cycle_entries.get(name, {})
        for index, (state, destination) in enumerate(zip(
                state_lanes(terminal_state), state_lanes(destinations[name]), strict=True)):
            if len(state_lanes(terminal_state)) != len(initial):
                raise ValueError("Direct terminal state lost an optimizer lane")
            recurring_owners = {state_lanes(value)[index] for value in terminal.values()}
            owner = _destination_owner(blocks[name], modules, state, destination, entries)
            if owner in initialized:
                initial_state_owners.add(owner)
            elif owner not in recurring_owners and not (
                    "optimizer_data_inputs" in program
                    and any(op["kind"] in ("toLayout", "submit") and owner in op["outputs"]
                            for op in blocks[name][:_writer_index(blocks[name], state)])):
                raise ValueError("Direct terminal destination has no initialized or evolving owner")
    for count in sorted({prefix, prefix + period, recurrence["symbolic_updates"]}):
        simulate(program, count)

    # Use the actual compiled input conversion as the pre-forward boundary.
    # This planner handoff grants no diagnostic forward or hardware proof.
    input_role = "token_lookup_rows" if FROZEN in program else "input_ids"
    lookup, = [op for op in blocks["first"] if op.get("dynamic_role") == input_role]
    (boundary, conversion), = [
        (index + 1, op) for index, op in enumerate(blocks["first"])
        if op["kind"] == "toLayout" and op["inputs"] == lookup["outputs"]
    ]
    if any(op["kind"] == "submit" for op in blocks["first"][:boundary]):
        raise ValueError("Direct placement expects the original pre-forward input boundary")
    forward_labels = conversion["outputs"]
    if FROZEN not in program:
        # The integer transport precedes the module. Observe the actual
        # prepared hidden tensor at its existing writer, with no new call.
        label = boundaries["module_predecoder_output_cell"]
        (index, producer), = [(i, op) for i, op in enumerate(blocks["first"])
                              if label in op["outputs"]]
        module_input = program["source_evolving_module_input"]["binding"]
        metadata = modules[producer["binary_id"]]["metadata"] if producer["kind"] == "submit" else None
        if metadata is None or index < boundary or pin(metadata["path"]) != metadata or pin(module_input["path"]) != module_input:
            raise ValueError("Direct module hidden observation lacks its original compiled writer")
        port = read(metadata["path"])["programs"][producer["program"]]["outputs"][producer["outputs"].index(label)]
        if (port["desc"]["shape"] != read(module_input["path"])["hidden_shape"]
                or port["desc"]["layout"]["memory_desc"]["data_type"] not in ("BFloat16", "Float32")):
            raise ValueError("Direct module hidden observation changes the original shape or precision")
        boundary, forward_labels = index + 1, [label]

    phase_path = directory / "PHASE_PLAN.json"
    with phase_path.open("x", encoding="utf-8") as stream:
        json.dump(dict(phase_partitions=boundaries["phase_partitions"],
                       origin="FRESH_COMPILER_REGIONS",
                       labels_are_source_schedule_regions_NOT_exclusive_math=True), stream, indent=2)
        stream.write("\n")
    owned = dict(contract=DIRECT_FIXED_GEOMETRY_CONTRACT, training_steps=steps,
        end_event_exclusive=boundary, output_labels=forward_labels,
        optimizer_state_cells=sorted(initial_state_owners),
        final_optimizer_state_cells=list(state_lanes(terminal[names[-1]])),
        phase_plan=pin(phase_path), actual_allocator_safety_reserve_bytes=DIRECT_SAFETY_RESERVATION_BYTES,
        command_storage_bound_bytes=DIRECT_COMMAND_RESERVATION_BYTES, numerical_images_and_arithmetic_unchanged=True)
    proof = dict(contract=DIRECT_FIXED_GEOMETRY_CONTRACT,
                 ordered_blocks_sha256=_ordered_blocks_identity(blocks),
                 variant_schedule_sha256=_ordered_blocks_identity(variants),
                 phase_partitions_sha256=_ordered_blocks_identity(boundaries["phase_partitions"]),
                 optimizer_state_owners=sorted(initial_state_owners),
                 observed_symbolic_updates=recurrence["symbolic_updates"],
                 verified_operand_joins=recurrence["verified_operand_joins"],
                 prefix=prefix, period=period)
    if "direct_phased_input_completion" in program:
        proof["phased_input_completion_sha256"] = _ordered_blocks_identity(program["direct_phased_input_completion"])
    program.update(direct_placement_scope=proof, experimental_owned_forward=owned,
                   body_geometry={name: dict(geometry) for name in names},
                   owner_completion_retirement=dict(points=[]),
                   experimental_input_boundary_mode="none",
                   experimental_retain_input_diagnostic_target=False,
                   numerical_images_modified=recorded_full is not None)
    if recorded_full is None and program.get("original_frozen_static_upload_order") is True:
        program = restore_original_static_upload_order(program, directory=directory)
        program = restore_packed_state_upload_order(program, stage_companion_uploads=original_reader_scope)
    if original_adaptive_owners or early_snapshot_roots:
        final_owner = program["experimental_owned_forward"]
        if early_snapshot_roots and not original_adaptive_owners:
            final_owner[DIRECT_PHI_SNAPSHOT_CELLS] = early_snapshot_roots
        reserve_fixed_optimizer_snapshots(program)
        if early_snapshot_roots and (
                final_owner.get("preallocate_persistent_state_phi_snapshots") is not True
                or direct_packed_phi_snapshot_cells(program) != early_snapshot_roots):
            raise ValueError("Private input normalization lost its verified optimizer snapshot owners")
    phase_timings["logical_update_ownership_seconds"] = monotonic() - started
    started = monotonic()
    if recorded_full is not None:
        program = optimize_original_program(program, directory=directory / "original-paged-attention-link",
                                            metadata_helper=tools["helpers"]["metadata"])
        phase_timings["numerical_optimization_and_typed_linking_seconds"] = monotonic() - started
        from .original_paged_layout_reuse import prepare as bind_original_fp32_layouts

        started = monotonic()
        program = bind_original_fp32_layouts(program, directory=directory / "original-paged-layout-reuse")
        phase_timings["original_paged_FP32_layout_reuse_seconds"] = monotonic() - started
        return program
    scope = direct_private_prefix_ports(program)
    lanes = () if profile is None else profile["devices"]
    metal_root = lanes[0]["metal_root"] if len(lanes) == 1 else None
    allowed_passes = DIRECT_PRIVATE_POSTLINK_PASSES
    private_candidate = program
    if not scope:
        snapshot_program = None
        if roots := direct_packed_phi_snapshot_cells(program):
            snapshot = dict(program, experimental_owned_forward=dict(
                program["experimental_owned_forward"], **{DIRECT_PHI_SNAPSHOT_CELLS: roots}))
            reserve_fixed_optimizer_snapshots(snapshot)
            if snapshot["experimental_owned_forward"].get("preallocate_persistent_state_phi_snapshots") is True:
                snapshot_program = snapshot
                # Normalization may make an original round-trip layout alias
                # the state bank. Offer the existing snapshot owner before
                # the complete private-input selector rejects that scope.
                scope = direct_private_prefix_ports(snapshot_program)
                if scope:
                    private_candidate = snapshot_program
        if not scope:
            scope = direct_prepacked_private_prefix_ports(program, metal_root)
            allowed_passes = DIRECT_PREPACKED_PRIVATE_PASSES
            if scope and snapshot_program is not None:
                snapshot_scope = direct_prepacked_private_prefix_ports(snapshot_program, metal_root)
                if snapshot_scope and snapshot_scope != scope:
                    private_candidate, scope = snapshot_program, snapshot_scope
    normalized = None
    if scope:
        folder = directory / "direct-private-inputs"
        # Keep speculative private-input owners local until the entire
        # ordered optimization composition accepts this candidate.
        normalized = normalize_private_inputs(private_candidate, directory=folder, only_modules=scope,
            preserve_literal_roots=True,
            trusted_metal_root=metal_root if allowed_passes == DIRECT_PREPACKED_PRIVATE_PASSES else None)
        if read(folder / "RESULT.json")["selected_ports_by_binary"] != {str(k): v for k, v in scope.items()}:
            raise ValueError("Direct normalizer did not reproduce its complete typed input scope")
        normalized = dict(normalized, **{DIRECT_PRIVATE_PREFIX: pin(folder / "RESULT.json")})
    phase_timings["original_private_input_normalization_seconds"] += monotonic() - started
    started = monotonic()
    if normalized is not None:
        candidate = optimize_original_program(normalized, directory=directory / "original-private-input-link",
            metadata_helper=tools["helpers"]["metadata"])
        review = read(candidate["original_optimization_composition"]["path"])
        passes = {row["pass_name"] for row in review["selections"]}
        optional = (DIRECT_PREPACKED_PRIVATE_OPTIONAL_PASSES
                    if allowed_passes == DIRECT_PREPACKED_PRIVATE_PASSES else set())
        if allowed_passes <= passes <= allowed_passes | optional:
            program = candidate
    if DIRECT_PRIVATE_PREFIX not in program:
        program = optimize_original_program(program, directory=directory / "original-attention-link",
                                            metadata_helper=tools["helpers"]["metadata"],
                                            complete_private_layout=original_adaptive_owners)
    phase_timings["numerical_optimization_and_typed_linking_seconds"] = monotonic() - started
    from .normalization import prepare_postlink_private_prefix

    started = monotonic()
    program = prepare_postlink_private_prefix(program, directory=directory / "postlink-private-inputs",
                                              profile=profile)
    phase_timings["postlink_private_input_normalization_seconds"] = monotonic() - started
    return program


def _writer_index(block, state):
    index, = [index for index, op in enumerate(block) if op["kind"] == "submit" and state in op["outputs"]]
    return index


def _destination_owner(block, modules, state, destination, entries):
    producer = block[_writer_index(block, state)]
    metadata = modules[producer["binary_id"]]["metadata"]
    if pin(metadata["path"]) != metadata:
        raise ValueError("Direct terminal owner metadata changed")
    graph = read(metadata["path"])["programs"][producer["program"]]
    output = graph["outputs"][producer["outputs"].index(state)]
    aliases = [index for index, spec in enumerate(graph["inputs"])
               if spec["global_id"] == output["global_id"] and spec["desc"] == output["desc"]]
    if len(aliases) != 1 or producer["inputs"][aliases[0]] != destination:
        raise ValueError("Direct terminal state changed its original explicit destination port")
    return entries.get(destination, destination)


def bind_direct_placement(fragment, schedule, recurrence, *, directory, steps, tools, phase_timings,
                          profile=None, numerical_cache=None, retention_tools=None, resume=None,
                          original_finite_streamed_reset_horizon=False, allow_original_paged=False,
                          original_frozen_static_upload_order=False, runtime_capabilities=(),
                          isolated_runtime=False, compiler_descriptor=None):
    """Prepare a fixed-geometry ownership request without a Source capture."""
    from .numerical_preparation import prepare_direct
    from .original_frozen_lookup import FIRST_UPLOAD_CAPABILITY

    if not __debug__:
        raise RuntimeError("Direct placement needs the original lifetime simulation assertions")
    directory = Path(directory).resolve(strict=True)
    program = dict(schedule, geometry=fragment["geometry"],
                   modules=fragment["modules"],
                   ports=fragment["ports"], initializers=fragment["initializers"],
                   CPU_initializer_source=fragment["CPU_initializer_source"])
    if original_finite_streamed_reset_horizon:
        program["original_finite_streamed_reset_horizon"] = True
    if original_frozen_static_upload_order:
        program["original_frozen_static_upload_order"] = True
        if FIRST_UPLOAD_CAPABILITY in runtime_capabilities:
            program[FIRST_UPLOAD_POLICY] = True
    for authority in (FROZEN, "source_evolving_module_input", "original_compiled_threefry_inputs",
                      "original_splitmix_inputs", "direct_packed_optimizer_descriptor_manifest"):
        if authority in fragment:
            program[authority] = fragment[authority]
    periodic_seeds = [recipe for recipe in program["initializers"].values()
                      if recipe["kind"] == "source_defined_periodic_streamed_identity_v1"]
    if periodic_seeds:
        program["source_initializer_recipe_proof"] = dict(
            contract="ALL_OBSERVED_PERIODIC_STREAMED_IDENTITIES_V1",
            observed_steps=recurrence["symbolic_updates"], source_prefix=recurrence["prefix"],
            recurring_phase_period=recurrence["period"], all_zero_tails_verified=True,
            all_owner_sequences_and_typed_sites_verified=True,
            source_protocol="STREAMED_DESTINATION_IDENTITY_TAG_V1",
            selected_generator_recipes=len(periodic_seeds),
            owners=len({(row["layer"], row["namespace"]) for row in periodic_seeds}),
            prefix_only_creators_preserved_literal=True, captured_training_values_used=False)
    if "experimental_cache_free_instance_normalization" in fragment:
        program["experimental_cache_free_instance_normalization"] = fragment[
            "experimental_cache_free_instance_normalization"]
    program = prepare_direct(program, recurrence, directory=directory, steps=steps, tools=tools,
                             phase_timings=phase_timings, profile=profile, cache=numerical_cache,
                             allow_original_paged=allow_original_paged, compiler_descriptor=compiler_descriptor)
    if "ordinal_inputs" in fragment:
        from tt_finetune.runtime.native_ordinal_producer import bind_device_producer
        from .original_ordinal_dataflow import DIRECT_CAPABILITY, restore_direct

        program["ordinal_inputs"] = fragment["ordinal_inputs"]
        if DIRECT_CAPABILITY in runtime_capabilities:
            program = restore_direct(program, directory=directory / "original-ordinal-attention")
        bind_device_producer(program, dict(ordinal_inputs=fragment["ordinal_inputs"], resume_identity=resume), directory)
    from .attention_output_applicability import prepare_direct as prepare_output_tiles

    program = prepare_output_tiles(program, directory=directory / "original-attention-output-tiles",
                                   runtime_capabilities=runtime_capabilities)
    calibration = None
    if retention_tools is not None and "original_head_loss_owned_region" in program:
        from .direct_retention_options import prepare_calibration

        started = monotonic()
        program, calibration = prepare_calibration(program, tools=retention_tools,
            directory=directory, metadata_helper=tools["helpers"]["metadata"])
        phase_timings["original_retention_component_proof_seconds"] = monotonic() - started
    frozen_budget = profile if isolated_runtime and original_frozen_static_upload_order else None
    return prepare_direct_owners(program, directory=directory, phase_timings=phase_timings,
                                 isolated_frozen_budget=frozen_budget), calibration


def prepare_direct_owners(program, *, directory, phase_timings, isolated_frozen_budget=None):
    from tt_finetune.runtime.native_l1_plan import prepare_l1_policy

    from .bounded_initialization import prepare_static_backings
    from .preparation_lifetimes import restore_original_paged_recorded_ownership

    recorded = program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
    started = monotonic()
    program = prepare_original_lifetimes(program, directory=directory)
    if recorded is not None:
        program = restore_original_paged_recorded_ownership(program, directory=directory)
    else:
        preparation = program["experimental_compile_load_lifetimes"]
        program["owner_completion_retirement"] = dict(preparation["owner_policy"], points=[])
    phase_timings["logical_lifetime_and_retirement_seconds"] = monotonic() - started
    started = monotonic()
    if recorded is None:
        program = prepare_static_backings(program, directory=directory / "bounded-initialization",
                                          isolated_frozen_budget=isolated_frozen_budget)
    phase_timings["physical_initializer_backing_seconds"] = monotonic() - started
    # Paged preparation accounts for L1 after adding its compact initializer
    # programs. Other routes use the original independent normal-L1 query.
    if recorded is None:
        started = monotonic()
        program["experimental_adaptive_L1_workspace"] = prepare_l1_policy(program, directory)
        phase_timings["original_adaptive_l1_workspace_seconds"] = monotonic() - started
    return program
