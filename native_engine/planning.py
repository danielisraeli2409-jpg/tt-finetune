"""Original main-planner scheduling with existing supported contract extensions.

The original schedule/reduction/ownership rules are retained. Existing NEXT
extensions for typed adapters, periodic input/evaluation bodies and verified
runtime input windows are moved here so both frontends can use one planner.
No numerical kernels or new scheduling algorithm are introduced.
"""
import hashlib
import json
from pathlib import Path

from .original_ordinal_dataflow import DIRECT_CONTRACT as ORDINAL_COMPOSITION_CONTRACT


DIRECT_FIXED_GEOMETRY_CONTRACT = "DIRECT_COMPILED_FIXED_GEOMETRY_OWNERS_V1"
DIRECT_ATTN_COMPOSITION_CONTRACT = "DIRECT_ORIGINAL_RESIDENT_ATTENTION_COMPOSITION_V1"
DIRECT_RECTANGULAR_COMPOSITION_CONTRACT = "DIRECT_ORIGINAL_RECTANGULAR_STATISTICS_COMPOSITION_V1"
DIRECT_DENSE_COMPOSITION_CONTRACT = "DIRECT_ORIGINAL_DENSE_WINDOW_COMPOSITION_V1"
DIRECT_PHASED_PACKED_COMPOSITION_CONTRACT = "DIRECT_ORIGINAL_PHASED_PACKED_WINDOW_V1"
DIRECT_PRIVATE_PREFIX_COMPOSITION = "DIRECT_ORIGINAL_PRIVATE_PREFIX_COMPOSITION_V1"
DIRECT_DENSE_PREFIX_COMPOSITIONS = frozenset({
    DIRECT_DENSE_COMPOSITION_CONTRACT,
    DIRECT_PHASED_PACKED_COMPOSITION_CONTRACT,
    DIRECT_PRIVATE_PREFIX_COMPOSITION,
    ORDINAL_COMPOSITION_CONTRACT,
})


def _ordered_blocks_identity(blocks):
    return hashlib.sha256(json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def device_module_clock(blocks):
    """Bind the original optional device profiler to selected instructions."""
    identifiers = {op["binary_id"] for block in blocks for op in block if op["kind"] == "submit"}
    return dict(contract="SOURCE_BOUND_ORDERED_DEVICE_MODULE_CLOCK_V1",
                selected_modules=[dict(binary_id=value, label=f"source_module_{value}")
                                  for value in sorted(identifiers)])


def verify_direct_placement(program, phase_partitions, blocks):
    """Verify the compiler's physical handoff before selecting or binding it."""
    from .normalization import DIRECT_PHI_SNAPSHOT_CELLS, direct_packed_phi_snapshot_cells

    owner = program["experimental_owned_forward"]
    if DIRECT_PHI_SNAPSHOT_CELLS in owner and (
            owner.get("preallocate_persistent_state_phi_snapshots") is not True
            or owner[DIRECT_PHI_SNAPSHOT_CELLS] != direct_packed_phi_snapshot_cells(program)
            or not owner[DIRECT_PHI_SNAPSHOT_CELLS]):
        raise ValueError("Direct optimizer snapshot roots changed after preparation")
    scope = program["direct_placement_scope"]
    variants = program["variant_schedule"]
    prefix = len(variants["startup"]) + 1
    period = len(variants["cycle"])
    digest = _ordered_blocks_identity(blocks)
    phased = "direct_phased_input_completion" in program
    if phased:
        from .direct_phased_recurrence import verify_runtime_markers
        verify_runtime_markers(program, blocks, phase_partitions, _ordered_blocks_identity)
    if (scope.get("contract") != DIRECT_FIXED_GEOMETRY_CONTRACT
            or program["experimental_owned_forward"]["contract"] != DIRECT_FIXED_GEOMETRY_CONTRACT
            or any(key in program for key in ("source_execution_variants", "geometry_variants",
                                               "experimental_owned_geometry_schedule"))
            or variants.get("version") != 1 or variants.get("minimum_runtime_steps") != prefix
            or scope.get("prefix") != prefix or scope.get("period") != period or not 1 <= period <= 64
            or period > 1 and "input_window_variants" not in program and not phased
            or scope.get("observed_symbolic_updates", 0) < prefix + 3 * period
            or scope.get("verified_operand_joins", 0) <= 0
            or scope.get("optimizer_state_owners") != program["experimental_owned_forward"]["optimizer_state_cells"]
            or program.get("body_geometry") != {name: program["geometry"] for name in blocks}
            or scope.get("variant_schedule_sha256") != _ordered_blocks_identity(variants)
            or scope.get("phase_partitions_sha256") != _ordered_blocks_identity(phase_partitions)
            or scope.get("ordered_blocks_sha256") != digest):
        raise ValueError("Direct placement differs from its fixed-geometry compiler proof")
    if "input_window_variants" in program:
        from tt_finetune.runtime.native_update_contract import split_microbatch_role

        windows = program["input_window_variants"]
        mapping = program["body_input_window_variant"]
        accumulation = program["gradient_accumulation_steps"]
        if (type(accumulation) is not int or accumulation < 2
                or not windows or mapping.keys() != blocks.keys()
                or any(type(slot) is not int or not 0 <= slot < len(windows) for slot in mapping.values())
                or set(mapping.values()) != set(range(len(windows)))
                or program.get("source_phase_label_contract") != "ORDERED_MICROBATCH_SOURCE_REGIONS_V1"):
            raise ValueError("Direct optimizer windows differ from their compiled schedule")
        counts = [len(row["microbatch_geometries"]) for row in windows]
        if (len(set(counts)) != len(counts) or not 1 <= min(counts) <= max(counts) <= accumulation
                or any(split_microbatch_role(port["role"])[0] >= max(counts) for port in program["ports"])
                or any(row["microbatch_geometries"] != [program["geometry"]] * count
                       or row["ports"] != [port for port in program["ports"]
                                           if split_microbatch_role(port["role"])[0] < count]
                       for row, count in zip(windows, counts, strict=True))):
            raise ValueError("Direct optimizer windows differ from their ordered typed ports")
    for body in variants["cycle"]:
        first_ports = {row["destination"] for row in body["entry_bindings"]}
        if any(row["destination"] not in first_ports for row in body["bindings"]):
            raise ValueError("Direct Resident recurrence has a transfer without a fixed entry owner")
    return digest


def verify_direct_attention_images(program, ordered_blocks_digest):
    """Bind a modified direct invocation to the verified original linker output."""
    from .original_optimizer_loader import original_scope

    with original_scope(program.get("original_optimizer_resources")):
        return _verify_direct_attention_images(program, ordered_blocks_digest)


def _verify_direct_attention_images(program, ordered_blocks_digest):
    from .attention_output_applicability import DIRECT_CONTRACT as TILES_CONTRACT, DIRECT_PROOF as TILES_PROOF
    from .source_prefix_initialization import EPOCH_CAPACITY_PREFIX_PROOF, verify_epoch_capacity_prefix

    if TILES_PROOF in program and EPOCH_CAPACITY_PREFIX_PROOF not in program:
        from .attention_output_applicability import verify_schedule

        proof = program[TILES_PROOF]
        parent = verify_schedule(program, proof)
        owner = program["experimental_owned_forward"]
        before = dict(parent["experimental_owned_forward"], numerical_images_and_arithmetic_unchanged=False,
                      original_numerical_contract_retained_by_component_evidence=True)
        reservations = {"actual_allocator_safety_reserve_bytes", "command_storage_bound_bytes"}
        if (ordered_blocks_digest != program["direct_placement_scope"]["ordered_blocks_sha256"]
                or parent["numerical_images_modified"] is not False
                or program["numerical_images_modified"] is not True
                or program["no_physical_alias_or_readonly_credit"] is not True
                or any(owner.get(key) != before.get(key) for key in (owner.keys() | before.keys()) - reservations)):
            raise ValueError("Direct attention scheduling changed its compiled owners")
        return dict(contract=TILES_CONTRACT, composition=program["original_optimization_composition"],
                    ordered_blocks_sha256=ordered_blocks_digest, **{TILES_PROOF: proof},
                    phase_plan_sha256=owner["phase_plan"]["sha256"])

    from .original_rms_row_replicas import CONTRACT as RMS_CONTRACT, PROOF as RMS_PROOF, verify as verify_RMS

    if RMS_PROOF in program:
        if ordered_blocks_digest != program["direct_placement_scope"]["ordered_blocks_sha256"]:
            raise ValueError("Direct RMS row replicas lost their physical schedule")
        before = verify_RMS(program)
        proof = verify_direct_attention_images(before, ordered_blocks_digest)
        if proof is None:
            proof = dict(contract=RMS_CONTRACT, composition=program["original_optimization_composition"],
                         ordered_blocks_sha256=ordered_blocks_digest,
                         phase_plan_sha256=program["experimental_owned_forward"]["phase_plan"]["sha256"])
        return dict(proof, **{RMS_PROOF: program[RMS_PROOF]})
    from .direct_static_tile import CONTRACT as STATIC_TILE_CONTRACT, PROOF as STATIC_TILE_PROOF, verify as verify_tile

    if STATIC_TILE_PROOF in program:
        if ordered_blocks_digest != program["direct_placement_scope"]["ordered_blocks_sha256"]:
            raise ValueError("Direct static Tile32 lost its original schedule")
        before = verify_tile(program)
        proof = verify_direct_attention_images(before, ordered_blocks_digest)
        if proof is None:
            proof = dict(contract=STATIC_TILE_CONTRACT, composition=program["original_optimization_composition"],
                         ordered_blocks_sha256=ordered_blocks_digest,
                         phase_plan_sha256=program["experimental_owned_forward"]["phase_plan"]["sha256"])
        return dict(proof, **{STATIC_TILE_PROOF: program[STATIC_TILE_PROOF]})
    if EPOCH_CAPACITY_PREFIX_PROOF in program and "direct_placement_scope" in program:
        if ordered_blocks_digest != program["direct_placement_scope"]["ordered_blocks_sha256"]:
            raise ValueError("Original epoch prefix lost its physical instruction identity")
        parent = verify_epoch_capacity_prefix(program)
        proof = verify_direct_attention_images(parent, parent["direct_placement_scope"]["ordered_blocks_sha256"])
        return None if proof is None else dict(proof, ordered_blocks_sha256=ordered_blocks_digest)

    from .source_prefix_initialization import GENERATED_STARTUP, verify_ordinary_generated_startup

    if GENERATED_STARTUP in program:
        parent = verify_ordinary_generated_startup(program)
        return verify_direct_attention_images(parent, ordered_blocks_digest)
    from .normalization import DIRECT_PRIVATE_PREFIX, POSTLINK_PRIVATE_PREFIX, verify_postlink_private_prefix

    if POSTLINK_PRIVATE_PREFIX in program:
        if ordered_blocks_digest != program["direct_placement_scope"]["ordered_blocks_sha256"]:
            raise ValueError("Postlink normalization lost its verified direct schedule")
        before, _ = verify_postlink_private_prefix(program)
        proof = verify_direct_attention_images(before, ordered_blocks_digest)
        if proof is None:
            proof = dict(composition=before["original_optimization_composition"],
                         ordered_blocks_sha256=ordered_blocks_digest,
                         phase_plan_sha256=before["experimental_owned_forward"]["phase_plan"]["sha256"])
        return dict(proof, contract=DIRECT_PRIVATE_PREFIX_COMPOSITION,
                    **{DIRECT_PRIVATE_PREFIX: program[DIRECT_PRIVATE_PREFIX]})
    from .original_ordinal_dataflow import DIRECT_CONTRACT as ORDINAL_CONTRACT, DIRECT_PROOF as ORDINAL_PROOF, verify_direct

    if ORDINAL_PROOF in program:
        if ordered_blocks_digest != program["direct_placement_scope"]["ordered_blocks_sha256"]:
            raise ValueError("Direct ordinal attention lost its verified compiler schedule")
        from .packed_optimizer_layout import NONALIAS

        proof = verify_direct(program)
        checks = {NONALIAS: program[NONALIAS]} if NONALIAS in program else {}
        return dict(contract=ORDINAL_CONTRACT, composition=program["original_optimization_composition"],
                    ordered_blocks_sha256=ordered_blocks_digest, **{ORDINAL_PROOF: proof}, **checks,
                    phase_plan_sha256=program["experimental_owned_forward"]["phase_plan"]["sha256"])

    from .adjacent_backward_reuse import PASS_NAME as adjacent_pass
    from .bf16_loss_layout import DIRECT_PASS as tiled_loss_pass, PROOF as tiled_loss_proof
    from .direct_bf16_shared_slices import (
        PASS as slice_pass, SHARED_BACKWARD_LAYOUT, standalone_window_transport,
        verify as verify_shared_slices,
    )
    from .head_tile_transport import PASS_NAME as head_tile_pass
    from .optimization import (
        EXACT_LAYERNORM_VALUE_REUSE, checked_reference, original_direct_dense_window_scope,
        original_direct_window_modules, original_pass_root, read, verify_layernorm_value_reuse,
    )
    from .normalization import (
        DIRECT_PREPACKED_PRIVATE_OPTIONAL_PASSES,
        DIRECT_PREPACKED_PRIVATE_PASSES, DIRECT_PRIVATE_POSTLINK_PASSES,
        INITIAL_PACKER_PASS, direct_prepacked_private_prefix_ports, verify_direct_private_prefix, verify_initial_packer,
    )
    from .original_attention_variants import PASS_NAME as attention_pass
    from .original_attention_variants import READER_TRANSPORT_PASS, verify_direct_reader_transport
    from .original_bounded_optimizer import PASS_NAME as optimizer_pass
    from .original_decoder_retention import DIRECT_PASS_NAME as retention_pass
    from .original_direct_paged import BINDING as PAGED_BINDING, COMPOSITION as PAGED_COMPOSITION, PASSED, verify_composition
    from .original_fp32_group_handoff import PASS_NAME as group_pass
    from .original_head_loss_compaction import (
        PASS_NAME as head_loss_compaction_pass, POINTWISE_PASS_NAME as head_loss_pointwise_pass,
    )
    from .original_head_loss_transport import PASS_NAME as head_loss_reader_pass
    from .projection_row_schedule import PASS_NAME as projection_pass
    from .source_prefix_initialization import (
        DIRECT_STREAMED_PASS, DYNAMIC_PREFIX, FROZEN_PREFIX_PROOF,
        MIXED_PREFIX, PREFIX_POLICY, SOURCE_PREFIX_PROOF,
    )

    if program["numerical_images_modified"] is False:
        if PAGED_BINDING in program:
            raise ValueError("Direct paged attention must retain the original modified-image composition")
        prefix = program.get(PREFIX_POLICY, {})
        late_proofs = ("original_direct_dense_prefix", EPOCH_CAPACITY_PREFIX_PROOF,
                       FROZEN_PREFIX_PROOF, SOURCE_PREFIX_PROOF)
        if (prefix.get("contract") in (DYNAMIC_PREFIX, MIXED_PREFIX)
                and not any(key in program for key in late_proofs)):
            _verify_unmodified_streamed_prefix(program, DIRECT_STREAMED_PASS, PREFIX_POLICY)
        return None
    from .original_paged_layout_reuse import PROOF as PAGED_LAYOUT_REUSE

    parent = None
    if PAGED_BINDING in program and "original_direct_paged_prefix" in program:
        from .source_prefix_initialization import original_direct_paged_composition_input

        parent = original_direct_paged_composition_input(program)
    elif PAGED_BINDING in program and PAGED_LAYOUT_REUSE in program:
        from .original_paged_layout_reuse import verify as verify_paged_layout_reuse

        parent, _ = verify_paged_layout_reuse(program)
    if parent is not None:
        if ordered_blocks_digest != program["direct_placement_scope"]["ordered_blocks_sha256"]:
            raise ValueError("Original paged physical program lost its actual compiled dependency digest")
        digest = parent["direct_placement_scope"]["ordered_blocks_sha256"]
        proof = verify_direct_attention_images(parent, digest)
        if (proof["contract"] != PAGED_COMPOSITION or proof[PAGED_BINDING] != program[PAGED_BINDING]
                or proof["phase_plan_sha256"] != program["experimental_owned_forward"]["phase_plan"]["sha256"]):
            raise ValueError("Original paged physical additions changed their typed logical ancestor")
        return dict(proof, ordered_blocks_sha256=ordered_blocks_digest)
    owner = program["experimental_owned_forward"]
    composition = program["original_optimization_composition"]
    record = read(checked_reference(composition)["path"])
    passes = {row["pass_name"] for row in record["selections"]}
    contract = DIRECT_ATTN_COMPOSITION_CONTRACT
    required = {"original_rectangular_attention_output_rows",
                "original_attention_statistics_rematerialization",
                "original_resident_attention_backward"}
    allowed = required | {"original_FP32_layout_flow",
                          "original_resident_backward_distributed_KV_and_column_DQ",
                          "original_shared_backward_value_reuse",
                          "original_outer_layout_generation_reuse",
                          DIRECT_STREAMED_PASS, optimizer_pass, attention_pass, projection_pass,
                          head_tile_pass, head_loss_compaction_pass, head_loss_pointwise_pass,
                          retention_pass, adjacent_pass, group_pass}
    scope_matches = (program.get("attention_output_rows_contract")
                     == "RECTANGULAR_COMPLETE_OUTPUT_ROWS_UNCHANGED_ORDER_V1"
                     and owner.get("original_numerical_contract_retained_by_component_evidence") is True)
    rectangular = {"original_rectangular_attention_output_rows",
                   "original_attention_statistics_rematerialization"}
    if (rectangular <= passes and "original_resident_attention_backward" not in passes
            and program.get("original_finite_streamed_reset_horizon") is True):
        contract = DIRECT_RECTANGULAR_COMPOSITION_CONTRACT
        required = rectangular | {"original_shared_backward_value_reuse", DIRECT_STREAMED_PASS}
        allowed = required | {"original_packed_matrix_transport", "original_FP32_layout_flow",
                              "original_outer_layout_generation_reuse", "original_direct_packed_windows"}
        scope_matches = (scope_matches and required <= passes
                         and _verify_rectangular_statistics_binding(program, record, DIRECT_STREAMED_PASS))
    if "original_packed_window_before_layout" in passes:
        contract = DIRECT_DENSE_COMPOSITION_CONTRACT
        required = {"original_packed_window_before_layout", "original_shared_backward_value_reuse"}
        allowed = required | {"original_packed_matrix_transport", "original_FP32_layout_flow",
                              "original_outer_layout_generation_reuse",
                              "original_BF16_attention_output_tiles", head_loss_reader_pass, READER_TRANSPORT_PASS,
                              head_loss_compaction_pass, head_loss_pointwise_pass, EXACT_LAYERNORM_VALUE_REUSE}
        parent_binding = read(checked_reference(record["input"])["path"])
        parent = read(checked_reference(parent_binding["program"])["path"])
        scope_matches = original_direct_dense_window_scope(parent)
        if ("original_shared_backward_value_reuse" not in passes
                and "original_packed_window_transport" in program):
            from .optimization import PACKED_WINDOW_CONTRACT, packed_window_runtime_contract

            window, = [row["result"] for row in record["selections"]
                       if row["pass_name"] == "original_packed_window_before_layout"]
            review = read(checked_reference(window)["path"])
            required = {"original_packed_window_before_layout"}
            scope_matches = (
                scope_matches and program["layout_transport_contract"] == PACKED_WINDOW_CONTRACT
                and program["experimental_layout_transport"] is True
                and program["original_packed_window_transport"] == packed_window_runtime_contract(program, review))
        if rectangular & passes:
            required |= rectangular
            allowed |= rectangular
            scope_matches = (scope_matches and required <= passes
                             and _verify_rectangular_statistics_binding(program, record, direct_parent=parent))
        for row in record["selections"]:
            checked_reference(row["result"])
            if row["pass_name"] == EXACT_LAYERNORM_VALUE_REUSE:
                verify_layernorm_value_reuse(row["result"])
    from .stochastic_attention import ordered_stochastic_window, WINDOW_FIELDS

    ordered = ordered_stochastic_window(program)
    if "original_packed_window_transport" in program and ("direct_phased_input_completion" in program or ordered):
        from .optimization import PACKED_WINDOW_CONTRACT, packed_window_runtime_contract, phased_packed_window_sources
        from .stochastic_attention import PASS_ORDER, phased_backward_dependencies, verify_phased_stochastic_modules

        # Ordered windows use ordinary dense transport. The periodic
        # completion contract only belongs to real phased marker schedules.
        contract = DIRECT_DENSE_COMPOSITION_CONTRACT if ordered else DIRECT_PHASED_PACKED_COMPOSITION_CONTRACT
        required = {"original_packed_window_before_layout"}
        allowed = required | {"original_outer_layout_generation_reuse", "original_FP32_layout_flow",
                              "original_packed_matrix_transport", *PASS_ORDER}
        receipt, = [row["result"] for row in record["selections"]
                    if row["pass_name"] == "original_packed_window_before_layout"]
        review = read(checked_reference(receipt)["path"])
        phased_packed_window_sources(review)
        parent = read(checked_reference(read(checked_reference(review["parent_run"])["path"])["program"])["path"])
        actual = read(checked_reference(review["program"])["path"])
        modules = {m["image"]["binary_id"]: m for m in parent["modules"]}
        changed = {row["binary_id"]: row for row in review["changed"]}
        selected = {m["image"]["binary_id"]: m for m in actual["modules"]}
        scope_matches = (
            program["layout_transport_contract"] == PACKED_WINDOW_CONTRACT
            and program["experimental_layout_transport"] is True
            and program["original_packed_window_transport"] == packed_window_runtime_contract(program, review)
            and (not ordered or all(parent[k] == program[k] for k in WINDOW_FIELDS))
            and verify_phased_stochastic_modules(actual, program, record["selections"], changed.keys())
            and parent["blocks"] == actual["blocks"]
            and len(modules) == len(parent["modules"]) and len(selected) == len(actual["modules"])
            and modules.keys() == selected.keys() and changed.keys() <= modules.keys()
            and all(modules[i] == row["original"] for i, row in changed.items())
            and all(selected[i] == modules[i] for i in modules.keys() - changed.keys()))
        backward = "original_shared_backward_value_reuse"
        if backward in passes:
            allowed.add(backward)
            dependency, = [row["result"] for row in record["selections"] if row["pass_name"] == backward]
            scope_matches = (scope_matches
                             and phased_backward_dependencies(parent, dependency) is not None
                             and phased_backward_dependencies(program, dependency) is not None)
    if slice_pass in passes:
        contract = DIRECT_DENSE_COMPOSITION_CONTRACT
        has_early_window = "original_packed_window_before_layout" in passes
        backward = "original_shared_backward_value_reuse"
        independent_window = has_early_window and backward not in passes and standalone_window_transport(program)
        slice_required = {slice_pass} if independent_window else {slice_pass, backward}
        slice_allowed = slice_required | {"original_packed_matrix_transport", "original_FP32_layout_flow",
                                          "original_direct_packed_windows", "original_outer_layout_generation_reuse",
                                          head_loss_reader_pass, tiled_loss_pass}
        receipt, = [row["result"] for row in record["selections"] if row["pass_name"] == slice_pass]
        slice_matches = ((independent_window or program.get("layout_transport_contract") == SHARED_BACKWARD_LAYOUT)
                         and program.get("experimental_layout_transport") is True
                         and verify_shared_slices(receipt))
        if has_early_window:
            required |= slice_required
            allowed |= slice_allowed
            scope_matches = scope_matches and slice_matches
        else:
            required, allowed, scope_matches = slice_required, slice_allowed, slice_matches
    if DIRECT_PRIVATE_PREFIX in program:
        contract = DIRECT_PRIVATE_PREFIX_COMPOSITION
        required = allowed = DIRECT_PRIVATE_POSTLINK_PASSES
        scope_matches = False
        prepacked = DIRECT_PREPACKED_PRIVATE_PASSES <= passes <= (
            DIRECT_PREPACKED_PRIVATE_PASSES | DIRECT_PREPACKED_PRIVATE_OPTIONAL_PASSES)
        if passes == required or prepacked:
            origin = read(checked_reference(record["input"])["path"])
            destination = read(checked_reference(record["output"])["path"])
            before = read(checked_reference(origin["program"])["path"])
            after = read(checked_reference(destination["program"])["path"])
            if prepacked:
                report = read(checked_reference(before[DIRECT_PRIVATE_PREFIX])["path"])
                parent = read(checked_reference(report["parent"])["path"])
                if direct_prepacked_private_prefix_ports(parent, report.get("trusted_metal_root")):
                    required = DIRECT_PREPACKED_PRIVATE_PASSES
                    allowed = required | DIRECT_PREPACKED_PRIVATE_OPTIONAL_PASSES
                    for row in record["selections"]:
                        if row["pass_name"] in DIRECT_PREPACKED_PRIVATE_OPTIONAL_PASSES:
                            review = read(checked_reference(row["result"])["path"])
                            if (review["status"] != "HOST_SOURCE_PROVEN_PRIVATE_COPIES;DEVICE_UNTESTED"
                                    or not review["changes"] or not review["effect_checks"]):
                                raise ValueError("Prepacked Direct layout lacks original private import evidence")
            scope_matches = (required <= passes <= allowed
                             and before[DIRECT_PRIVATE_PREFIX] == program[DIRECT_PRIVATE_PREFIX]
                             and after["incoming_BF16_guard_layout_labels"] == program["incoming_BF16_guard_layout_labels"]
                             and bool(verify_direct_private_prefix(before, linked=after)))
    if PAGED_BINDING in program:
        contract = PAGED_COMPOSITION
        required = allowed = set(PASSED)
        scope_matches = verify_composition(program, record)
    if head_loss_reader_pass in passes:
        reader_review, = [row["result"] for row in record["selections"]
                          if row["pass_name"] == head_loss_reader_pass]
        review = read(checked_reference(reader_review)["path"])
        if (review["pass_name"] != head_loss_reader_pass
                or review["original_arithmetic_and_memory_owners_preserved"] is not True
                or not review["stages"]):
            raise ValueError("Direct loss readers lack their original transport proof")
        for stage in review["stages"]:
            transport = read(checked_reference(stage)["path"])
            if (transport["contract"] != head_loss_reader_pass
                    or transport["no_math_or_FIFO_change"] is not True or not transport["changes"]):
                raise ValueError("Direct loss reader rewrite changed its original contract")
    if INITIAL_PACKER_PASS in passes and contract == DIRECT_DENSE_COMPOSITION_CONTRACT:
        receipt, = [row["result"] for row in record["selections"] if row["pass_name"] == INITIAL_PACKER_PASS]
        verify_initial_packer(program, receipt)
        allowed = allowed | {INITIAL_PACKER_PASS}
    if (program["numerical_images_modified"] is not True
            or record["schema"] != "ORIGINAL_CONTRACT_DRIVEN_OPTIMIZATION_COMPOSITION_V1"
            or not required <= passes <= allowed
            or not scope_matches
            or program["no_physical_alias_or_readonly_credit"] is not True):
        raise ValueError("Modified direct images lack a matching original composition proof")
    if retention_pass in passes:
        receipt, = [row["result"] for row in record["selections"] if row["pass_name"] == retention_pass]
        retained = read(checked_reference(receipt)["path"])
        if (retained["contract"] != "ORIGINAL_DIRECT_RETAINED_FRONTIER_V1"
                or not retained["changes"]
                or any(not row["all_declared_inputs_and_phi_sources_available"] for row in retained["simulations"])):
            raise ValueError("Modified direct retention lacks its original completion proof")
    binding = read(checked_reference(record["output"])["path"])
    linked = read(checked_reference(binding["program"])["path"])
    if READER_TRANSPORT_PASS in passes:
        receipt, = [row["result"] for row in record["selections"]
                    if row["pass_name"] == READER_TRANSPORT_PASS]
        verify_direct_reader_transport(parent, linked, receipt, source_root=original_pass_root())
    if (slice_pass in passes and "original_direct_packed_windows" not in passes
            and original_direct_window_modules(linked)):
        raise ValueError("Direct shared BF16 slices lack the applicable original packed-window link")
    if tiled_loss_pass in passes:
        from .bf16_loss_layout import verify as verify_tiled_loss

        receipt, = [row["result"] for row in record["selections"] if row["pass_name"] == tiled_loss_pass]
        if (program.get(tiled_loss_proof) != receipt or linked.get(tiled_loss_proof) != receipt):
            raise ValueError("Direct tiled loss proof differs from the original linker output")
        verify_tiled_loss(linked)
    elif tiled_loss_proof in program or tiled_loss_proof in linked:
        raise ValueError("Direct tiled loss lacks an original composition selection")
    if contract in DIRECT_DENSE_PREFIX_COMPOSITIONS and "original_direct_dense_prefix" in program:
        from .source_prefix_initialization import verify_direct_dense_prefixes

        linked = verify_direct_dense_prefixes(program, linked)
    fields = ("modules", "layouts", "initializers", "blocks", "ports", "variant_schedule",
              "completion_keep_cells", "experimental_device_prefix_initializers")
    if ordered and any(linked[k] != program[k] for k in WINDOW_FIELDS):
        raise ValueError("Direct window differs from the original stochastic linker output")
    linked_owner = linked["experimental_owned_forward"]
    memory_reservations = {"command_storage_bound_bytes", "actual_allocator_safety_reserve_bytes"}
    fixed_owner = {field: value for field, value in owner.items() if field not in memory_reservations}
    if (fixed_owner != {field: value for field, value in linked_owner.items() if field not in memory_reservations}
            or any(program[field] != linked[field] for field in fields
                   if field != "experimental_device_prefix_initializers")
            or program.get("experimental_device_prefix_initializers")
                != linked.get("experimental_device_prefix_initializers")
            or any(program.get(key) != linked.get(key) for key in
                   ("original_head_loss_owned_region", "original_head_loss_owned_regions"))):
        raise ValueError("Direct invocation differs from the sealed original compiler output")
    private = ({DIRECT_PRIVATE_PREFIX: program[DIRECT_PRIVATE_PREFIX]}
               if contract == DIRECT_PRIVATE_PREFIX_COMPOSITION else {})
    if contract == DIRECT_DENSE_COMPOSITION_CONTRACT and "original_packed_window_transport" in program:
        if linked.get("original_packed_window_transport") != program["original_packed_window_transport"]:
            raise ValueError("Direct packed window proof differs from the compiled output")
        private["original_packed_window_transport"] = program["original_packed_window_transport"]
    from .packed_optimizer_layout import MANIFEST, NONALIAS

    scopes = [row['packed_optimizer_layout_scope'] for row in record['selections']
              if 'packed_optimizer_layout_scope' in row and row['pass_name'] == 'original_outer_layout_generation_reuse']
    if scopes or NONALIAS in program or NONALIAS in linked:
        if len(scopes) != 1 or contract != DIRECT_PHASED_PACKED_COMPOSITION_CONTRACT:
            raise ValueError('Direct packed optimizer checks lack the selected whole-block layout proof')
        scope = read(checked_reference(scopes[0])['path'])
        if (checked_reference(scope[MANIFEST]) != program.get(MANIFEST) or scope[MANIFEST] != linked.get(MANIFEST)
                or scope[NONALIAS] != program.get(NONALIAS) or scope[NONALIAS] != linked.get(NONALIAS)):
            raise ValueError('Direct packed optimizer physical checks differ from the original linker scope')
        private[NONALIAS] = scope[NONALIAS]
    if contract == PAGED_COMPOSITION:
        private[PAGED_BINDING] = program[PAGED_BINDING]
    return dict(contract=contract, composition=composition,
                ordered_blocks_sha256=ordered_blocks_digest,
                phase_plan_sha256=owner["phase_plan"]["sha256"], **private)


def _verify_rectangular_statistics_binding(program, composition, prefix_pass=None, *, direct_parent=None):
    from .optimization import checked_reference, read

    def review(name):
        identity, = [row["result"] for row in composition["selections"] if row["pass_name"] == name]
        return identity, read(checked_reference(identity)["path"])

    if (program["trace_replay"] is not False or program["variant_schedule"]["startup"]
            or len(program["variant_schedule"]["cycle"]) != 1
            or program.get("experimental_attention_output_rows") is not True
            or program.get("experimental_normalization_only_rematerialization", {}).get("contract")
               != "LINKER_PROVEN_DEAD_RESULT_MAX_INVERSE_ONLY_V1"):
        return False
    row_id, rows = review("original_rectangular_attention_output_rows")
    _, statistics = review("original_attention_statistics_rematerialization")
    consumer = read(checked_reference(statistics["consumer_proof"])["path"])
    if (rows["all_instructions_bindings_initializers_and_retirement_points_unchanged"] is not True
            or rows["no_numerical_operation_or_order_change"] is not True
            or not rows["changed"]
            or statistics["selected"] is not True or statistics["original_row_selection"] != row_id
            or statistics["input"] != rows["program"] or statistics["only_qualified_kernel_sources_changed"] is not True
            or consumer["row_contract"] != row_id or consumer["forbidden"]
            or consumer["status"] != "LOGICAL_UNUSED_ATTENTION_RESULT_NO_OBSERVABLE_CONSUMER_PASS"
            or consumer["no_physical_alias_assumption_free_reuse_or_hardware_change"] is not True):
        return False
    if prefix_pass is not None:
        _, prefix = review(prefix_pass)
        if (prefix["qualification_scope"] != "EXACT_ORIGINAL_TAG_BYTES_AND_TYPED_DEVICE_PORTS"
                or prefix["generated_startup_recipes"] is not True or not prefix["ordinary_generated_startup_sites"]):
            return False
        for dependency in prefix["implementation_dependencies"]:
            checked_reference(dependency)

    original = {row["binary_id"]: row for row in rows["changed"]}
    changed = {row["image"]["binary_id"]: row for row in statistics["modules"]}
    selected = {row["image"]["binary_id"]: row for row in program["modules"]}
    if (len(original) != len(rows["changed"]) or len(changed) != len(statistics["modules"])
            or original.keys() != changed.keys() or any(selected.get(key) != image for key, image in changed.items())
            or set(consumer["selected_forward_modules"])
               != {key for key, row in original.items() if row["phase"] == "forward"}):
        return False
    # Reused reset layouts may refer to a rewritten attention module. Its
    # external ports must remain exact under both existing kernel rewrites.
    layouts = {item["label"]: item["binary_id"] for item in program["layouts"]}
    overlap = {layouts[op["layout"]] for block in program["blocks"].values() for op in block
               if "experimental_device_prefix_initializer" in op} & changed.keys()
    if direct_parent is not None:
        if not rows.get("unchanged_source_module_scope"):
            return False
        scope = read(checked_reference(rows["unchanged_source_module_scope"])["path"])
        fresh = {row["image"]["binary_id"]: row for row in direct_parent["modules"]}
        measured_rows = {row["binary_id"]: row for row in scope["changed"]}
        if (len(fresh) != len(direct_parent["modules"]) or measured_rows != original
                or len(measured_rows) != len(scope["changed"])
                or any(fresh.get(key) != row["original"] for key, row in original.items())):
            return False
        overlap |= changed.keys()
    for key in overlap:
        prior = read(checked_reference(original[key]["original"]["metadata"])["path"])["programs"]
        current = read(checked_reference(changed[key]["metadata"])["path"])["programs"]
        if len(prior) != len(current) or any(
                left[field] != right[field]
                for left, right in zip(prior, current, strict=True) for field in ("inputs", "outputs")):
            return False
    return True


def _verify_unmodified_streamed_prefix(program, pass_name, prefix_policy):
    """Verify physical initializer bindings independently of numerical image rewrites."""
    from .optimization import checked_reference, read

    composition = program.get("original_optimization_composition")
    if composition is None:
        raise ValueError("Direct streamed initializer is missing its original composition")
    record = read(checked_reference(composition)["path"])
    reviews = [row["result"] for row in record["selections"] if row["pass_name"] == pass_name]
    if len(reviews) != 1:
        raise ValueError("Direct streamed initializer is missing its unique original pass proof")
    review, = reviews
    proof = read(checked_reference(review)["path"])
    for item in proof["implementation_dependencies"]:
        checked_reference(item)
    binding = read(checked_reference(record["output"])["path"])
    linked = read(checked_reference(binding["program"])["path"])
    fields = ("modules", "layouts", "initializers", "blocks", "ports", "variant_schedule",
              "completion_keep_cells", prefix_policy)
    if (proof["qualification_scope"] != "EXACT_ORIGINAL_TAG_BYTES_AND_TYPED_DEVICE_PORTS"
            or proof["selected_sites"] <= 0 or linked["numerical_images_modified"] is not False
            or any(program[field] != linked[field] for field in fields)):
        raise ValueError("Direct streamed initializer differs from the sealed original binding")


def restore_measured_command_reservation(program):
    """Size the existing SDK command hole from compatible measured evidence."""
    schedule = program.get("device_schedule", {})
    if schedule.get("mode") != "full_step_resident":
        return
    path = Path(__file__).with_name("resources") / "original_command_storage.json"
    records = json.loads(path.read_text())
    matches = [record for record in records
               if schedule["ordered_blocks_sha256"] == record["ordered_blocks_sha256"]
               and schedule["runtime_identity"]["sha256"] == record["runtime_sha256"]]
    if not matches:
        return
    measured, = matches
    blocks = {name: program["blocks"][name] for name in schedule["regions"]}
    if _ordered_blocks_identity(blocks) != measured["ordered_blocks_sha256"]:
        raise ValueError("Measured command-storage scope changed its ordered blocks")
    if "module_identities_sha256" in measured:
        identities = [(row["image"]["binary_id"], row["image"]["sha256"], row["metadata"]["sha256"])
                      for row in program["modules"]]
        if _ordered_blocks_identity(identities) != measured["module_identities_sha256"]:
            return
    owner = program["experimental_owned_forward"]
    if owner["actual_allocator_safety_reserve_bytes"] != measured["safety_reserve_bytes"]:
        raise ValueError("Measured command-storage scope changed its physical reserve")
    # This is a separate owned SDK command hole. The runtime still budgets
    # the arena from actual free memory after both reservations.
    bound = max(owner["command_storage_bound_bytes"], measured["original_command_bytes"])
    alignment = measured["banks"] * 4096
    owner["command_storage_bound_bytes"] = (bound + alignment - 1) // alignment * alignment


def bounded_input_policy(runtime_contract, runtime_identity):
    """Select bounded input I/O within this same compiled execution plan.

    The cold compiler supplies this contract only after verifying the complete
    packaged source closure and actual built runtime, under explicit candidate
    admission. Capability describes implementation readiness, not qualification.
    Existing bindings and ordinary production selection remain unchanged.
    """
    if runtime_contract is None:
        return None
    contract=runtime_contract
    def sha(value):
        return (isinstance(value,str) and len(value)==64
                and all(c in '0123456789abcdef' for c in value))
    if (not isinstance(contract,dict)
            or contract.get('schema')!='VERIFIED_NATIVE_INPUT_WINDOW_CAPABILITY_V1'
            or contract.get('production_default_changed')is not False
            or not sha(contract.get('source_manifest_sha256'))
            or contract.get('runtime')!=runtime_identity
            or not sha(runtime_identity.get('sha256'))):
        raise ValueError('Bounded Native input policy needs its verified source/runtime')
    capabilities=contract.get('runtime_capabilities')
    if not isinstance(capabilities,list)or any(not isinstance(c,str)for c in capabilities):
        raise ValueError('Native runtime capabilities must come from its verified source manifest')
    if 'bounded_source_input_windows_v1'not in capabilities:
        return None
    return dict(contract='BOUNDED_SOURCE_TYPED_INPUT_IO_V1',window_size=4,
        source_manifest_sha256=contract['source_manifest_sha256'],
        runtime_sha256=runtime_identity['sha256'],
        selection='VERIFIED_NATIVE_SOURCE_RUNTIME_CAPABILITY',
        original_logical_provider_ABI=2,original_source_and_RNG_unchanged=True,
        explicit_completed_update_input_IO=True,unrestricted_streaming=False,
        numerical_acceptance=False,physical_acceptance=False,
        production_default_changed=False)


def input_window_for_invocation(policy, *, steps):
    """Bind the existing finite-prefix transport to this actual invocation.

    The existing ABI supports1..1024 slots. A known prefix within that range
    needs no input refill between updates. Longer invocations retain the
    original bounded policy. Allocation/capacity and completion checks are
    still performed by the same runtime before training can launch.
    """
    if type(steps)is not int or steps<1:
        raise ValueError('Input planning requires the actual positive update count')
    if policy is None:
        return None
    if policy.get('contract')!='BOUNDED_SOURCE_TYPED_INPUT_IO_V1':
        raise ValueError('Input planning requires the existing source-typed transport ABI')
    #1024 is the unchanged existing prepare_training_program ABI maximum,
    # not a model/rank/batch/sequence admission limit.
    if steps<=1024:
        return steps
    return policy['window_size']


def plan_device_schedule(
    program, phase_partitions, *, geometry, runtime_identity,
    full_step_available=False, policy="auto", max_region_command_bytes=128 * 1024**2,
    observed_command_bytes=None, largest_free_command_bytes=None,
    max_region_instructions=4096, runtime_contract=None,
):
    """Select device-owned scope inside the existing kernel/memory planner.

    This is a lowering refinement, not another engine or numerical authority.
    Regions preserve the literal instruction order and all physical owners.
    The current executor keeps the shared arena through terminal completion;
    splitting a command region does NOT claim to reduce its tensor peak.
    Command sizes guide partitioning only. Actual allocations remain decisive.
    """
    if policy not in ("auto", "bounded", "full"):
        raise ValueError("unknown device execution policy")
    if type(full_step_available) is not bool:
        raise ValueError("full-step capability must be explicit")
    if not isinstance(runtime_identity, dict) or not runtime_identity.get("sha256"):
        raise ValueError("execution schedule needs the exact runtime identity")
    if type(max_region_command_bytes) is not int or max_region_command_bytes <= 0:
        raise ValueError("command region target must be positive")
    if type(max_region_instructions) is not int or max_region_instructions <= 0:
        raise ValueError("lowered command region instruction target must be positive")
    for value in (observed_command_bytes, largest_free_command_bytes):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError("command observations must be positive bytes")
    if not isinstance(geometry, dict) or any(
        type(geometry.get(k)) is not int or geometry[k] <= 0
        for k in ("B", "actual_S", "physical_S")
    ):
        raise ValueError("explicit logical and physical geometry required")
    from tt_finetune.runtime.native_adapter_geometry import validate_rank
    validate_rank(geometry.get('R'),program.get('adapter_geometry'))
    physical = program["geometry"]
    if ((geometry["R"], geometry["B"], geometry["physical_S"]) !=
            (physical["R"], physical["B"], physical["S"]) or
            geometry["actual_S"] > geometry["physical_S"]):
        raise ValueError("schedule must preserve the actual lowered geometry")
    if program.get("trace_replay") is not False:
        raise ValueError("ordinary runtime Trace Replay is not permitted")
    if not program.get("all_submit_inputs_MAY_READ_WRITE"):
        raise ValueError("conservative module mutation ownership required")
    if not program.get("experimental_owned_forward"):
        raise ValueError("device-owned preparation and completion capability required")
    variants = program["variant_schedule"]
    if not variants["cycle"]:
        raise ValueError("source-owned schedule needs an explicit numerical cycle")
    names=["first",*[row["block"]for row in variants["startup"]+variants["cycle"]]]
    if len(set(names))!=len(names):
        raise ValueError("source numerical body names must be unique")
    blocks = {name: program["blocks"][name] for name in names}
    direct = program.get("direct_placement_scope")
    if direct is not None:
        direct_digest = verify_direct_placement(program, phase_partitions, blocks)
        if "direct_phased_input_completion" in program:
            from .direct_phased_recurrence import PHASED_COMPLETION_CAPABILITY
            if (runtime_contract is None or runtime_contract.get("runtime") != runtime_identity
                    or runtime_contract.get("candidate_admitted") is not True
                    or PHASED_COMPLETION_CAPABILITY not in runtime_contract.get("runtime_capabilities", ())):
                raise ValueError("Runtime lacks its qualified phased input-completion capability")
    elif variants["startup"]or len(variants["cycle"])!=1 or "geometry_variants"in program or "input_window_variants"in program:
        scope=program.get("experimental_owned_geometry_schedule",{})
        proof=scope.get("exact_source_join_proof",{})
        if (scope.get("contract")!="SOURCE_PROVEN_PERIODIC_BODIES_WITH_PRIVATE_RESET_PHI_BANKS_V1"
                or scope.get("arbitrary_unobserved_transitions_admitted")is not False
                or scope.get("actual_geometry_preserved_without_padded_numerical_work")is not True
                or proof.get("prefix")!=len(variants["startup"])+1 or proof.get("period")!=len(variants["cycle"])
                or proof.get("observed_steps",0)<5 or proof.get("all_observed_input_joins",0)<=0
                or not proof.get("wrong_phi_negative") or proof.get("symbolic_observed_expansion_exact")is not True):
            raise ValueError("additional cycle owners need their exact source carry proof")
        if 'input_window_variants'in program:
            rows=program['input_window_variants'];mapping=program.get('body_input_window_variant',{})
            for name in names:
                index=mapping.get(name)
                if (type(index)is not int or not 0<=index<len(rows)
                        or not rows[index]['microbatch_geometries']
                        or program.get('body_geometry',{}).get(name)!=rows[index]['microbatch_geometries'][0]):
                    raise ValueError('each numerical body needs its exact ordered input window')
            actual={tuple(row[key]for key in ('R','B','S'))
                    for variant in rows for row in variant['microbatch_geometries']}
        elif 'geometry_variants'in program:
            actual={tuple((row["geometry"][key])for key in ("R","B","S"))for row in program["geometry_variants"]}
        else:
            declared=program.get('source_execution_variants',{})
            if (declared.get('contract')!='SOURCE_PROVEN_PERIODIC_NUMERICAL_BODIES_V1'
                    or declared.get('geometry_or_precision_changed')is not False):
                raise ValueError('Periodic execution requires its explicit fixed-geometry Source contract')
            actual={tuple(physical[key]for key in ('R','B','S'))}
        if (set(program.get("body_geometry",{}))!=set(names)or any(
                tuple(program["body_geometry"][name][key]for key in ("R","B","S"))not in actual for name in names)):
            raise ValueError("each numerical body needs its actual declared geometry")
    if set(phase_partitions) != set(blocks):
        raise ValueError("phase partitions must cover the actual first and recurrent bodies")
    # An observed contiguity problem changes optional execution scope, never
    # public model admission, R/B/S, dtype, arithmetic or numerical selection.
    pressure = (observed_command_bytes is not None and
                largest_free_command_bytes is not None and
                observed_command_bytes > largest_free_command_bytes)
    full = policy == "full" or (policy == "auto" and full_step_available and not pressure)
    if full and not full_step_available:
        raise ValueError("full Resident execution capability is unavailable")
    mode = "full_step_resident" if full else "bounded_resident_regions"
    regions = {}
    for name, instructions in blocks.items():
        if not instructions:
            raise ValueError("empty training body")
        parts = phase_partitions[name]
        cursor = 0
        for part in parts:
            end = part["end_event_exclusive"]
            if (part["start_event"] != cursor or type(end) is not int or
                    not cursor < end <= len(instructions) or not part.get("phase")):
                raise ValueError("phase partitions omit, overlap or reorder training instructions")
            cursor = end
        if cursor != len(instructions):
            raise ValueError("phase partitions omit terminal training instructions")
        from tt_finetune.runtime.native_evaluation_schedule import observation_indices
        evaluation_reads=observation_indices(program,name,instructions)
        preparation_probe_reads=set()
        if name=='first'and 'source_first_gradient_observation'in program:
            from tt_finetune.runtime.native_first_gradient_audit import bind_first_gradient_audit
            checked=dict(program);bind_first_gradient_audit(checked)
            if (runtime_contract is None or runtime_contract.get('runtime')!=runtime_identity
                    or runtime_contract.get('candidate_admitted')is not True
                    or 'first_preclip_gradient_observation_v1'not in runtime_contract.get('runtime_capabilities',[])):
                raise ValueError('First gradient observation requires its verified runtime snapshot capability')
            from tt_finetune.runtime.native_initialized_inplace_state import CONTRACT as INPLACE,CAPABILITY
            if program.get('source_initial_optimizer_owner_proof',{}).get('contract')==INPLACE:
                if CAPABILITY not in runtime_contract.get('runtime_capabilities',[]):
                    raise ValueError('Initialized in-place state audit requires its verified runtime validation capability')
            preparation_probe_reads=set(program['source_first_gradient_observation']['discarded_preparation_probe_reads'])
        reads = [i for i, op in enumerate(instructions) if op["kind"] == "to_host"and i not in evaluation_reads and i not in preparation_probe_reads]
        if 'input_window_variants'in program:
            observed=program.get('body_loss_observations',{}).get(name,[])
            variant=program['input_window_variants'][program['body_input_window_variant'][name]]
            if ('ordered_optimizer_update_windows_v1'not in program.get('required_runtime_capabilities',[])
                    or not reads or reads[-1]!=len(instructions)-1
                    or len(observed)!=len(variant['microbatch_geometries'])
                    or [row.get('event')for row in observed]!=reads
                    or [row.get('micro')for row in observed]!=list(range(len(reads)))):
                raise ValueError('Source window reads require their exact device observation capability')
            for index in reads:
                op=instructions[index];specs=op.get('readbacks',[])
                if (op.get('blocking')is not True or len(specs)!=1 or specs[0].get('shape')!=[]
                        or (specs[0].get('data_type_enum'),specs[0].get('itemsize'),specs[0].get('bytes'))not in ((2,2,2),(0,4,4))):
                    raise ValueError('Device window observation must preserve the exact original scalar read')
        elif reads and reads != [len(instructions) - 1]:
            raise ValueError("unlowered intermediate HOST read requires an explicit capability")
        # The observed whole-program command total is a conservative bound for
        # either body. It is NOT an exact per-instruction byte attribution.
        target_events = min(len(instructions), max_region_instructions)
        if observed_command_bytes is not None:
            target_events = min(target_events, max(1,
                len(instructions) * max_region_command_bytes // observed_command_bytes))
        rows = []
        selected_parts = [dict(start_event=0, end_event_exclusive=len(instructions),
                               phase="complete_training_step")] if full else parts
        for part in selected_parts:
            start, end = part["start_event"], part["end_event_exclusive"]
            while start < end:
                stop = end if full else min(end, start + target_events)
                rows.append(dict(start_event=start, end_event_exclusive=stop,
                                 phase=part["phase"], execution="device_owned"))
                start = stop
        regions[name] = rows
    digest = direct_digest if direct is not None else _ordered_blocks_identity(blocks)
    epoch_reset_reuse = program.get('experimental_epoch_disjoint_reset_targets')
    if epoch_reset_reuse is not None and not full:
        raise ValueError('Original disjoint-epoch targets require full-step Resident execution')
    # This original lifetime proof binds a finite bootstrap and one recurrent
    # body. Preserve its pre-staged inputs instead of an independent window.
    direct_paged = not full and direct is not None and "original_direct_paged_binding" in program
    if direct_paged:
        from .original_runtime_authority import matches_recorded_paged_runtime

        recording = program["source_HOST_creation_lowering"]["original_paged_recorded_Full"]
        if not matches_recorded_paged_runtime(program, runtime_contract, recording):
            raise ValueError("Original paged input windows need their verified Direct runtime")
    input_policy = (None if epoch_reset_reuse is not None or (direct is not None and not direct_paged)
                    else bounded_input_policy(runtime_contract, runtime_identity))
    if direct_paged and input_policy is None:
        raise ValueError("Original paged runtime requires its bounded input window contract")
    return dict(
        **(dict(bounded_input_transport=input_policy)if input_policy is not None else{}),
        schema="native_device_schedule_v1", mode=mode, geometry=dict(geometry),
        runtime_identity=dict(runtime_identity), ordered_blocks_sha256=digest,
        regions=regions, policy=policy,
        boundary="none_inside_training" if full else "HOST_CQ0_COMPLETION_BETWEEN_REGIONS",
        tensor_ownership="SHARED_PHYSICAL_ROOT_RETAINED_THROUGH_TERMINAL_COMPLETION",
        global_workspace_reduction_claimed=False,
        max_region_command_bytes=max_region_command_bytes,
        max_region_instructions=max_region_instructions,
        observed_command_bytes=observed_command_bytes,
        command_partition_sizes_are_estimates=True,
        actual_allocator_and_ownership_checks_required=True,
        no_arithmetic_precision_RNG_or_optimizer_change=True,
        numerical_acceptance=False, physical_acceptance=False,
        production_default_changed=False,
    )
