"""Original ordinal attention dataflow eligibility from the accepted compiler."""

from copy import deepcopy
from pathlib import Path

DIRECT_PROOF = "direct_original_ordinal_composition"
DIRECT_CONTRACT = "DIRECT_ORIGINAL_ORDINAL_ATTENTION_COMPOSITION_V1"
DIRECT_CAPABILITY = "original_direct_ordinal_compiler_composition_v1"
SHARED_LAYOUT = "ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1"

def original_ordinal_attention_passes(descriptor):
    from .original_optimizer_loader import ACTIVE, original_module

    trial = deepcopy(descriptor)
    kernels = {kernel['config_type']: kernel for kernel in trial['kernels']}
    if len(kernels) != 3 or 'ReaderKernelConfig' not in kernels:
        return ()
    reader = kernels['ReaderKernelConfig']
    count = reader['source'].count('prepare_ordinal_probability(')
    if count not in (2, 3):
        return ()
    loader = ACTIVE.get()
    if loader is not None:
        loader.asset("ordinal_probability_register_cursor10454.hpp")
        loader.asset("modular-compiled-training-20261028-001/ORDINAL_TWIST_LOAD_DELTA10459.json")
    dead_zeros = original_module("prepare_dead_vector_zeros10436").rewrite
    twist_reuse = original_module("prepare_probability_twist_read_reuse10462").rewrite
    if count == 3:
        pair_copy = original_module("prepare_ordinal_pair_copy10415").rewrite
        writer_overlap = original_module("prepare_ordinal_writer_overlap10443").transform
        writer_cursor = original_module("prepare_probability_register_cursor10455").rewrite
    else:
        reader_cursor = original_module("prepare_probability_register_cursor10454").rewrite
    try:
        if count == 3:
            reader['source'] = pair_copy(reader['source'])
        reader['source'], _, _ = dead_zeros(reader['source'], trial)
        if count == 3:
            writer_overlap(trial)
            twist_reuse(writer_cursor(kernels['WriterKernelConfig']['source']))
        else:
            twist_reuse(reader_cursor(reader['source']))
    except (AssertionError, StopIteration):
        # These are the original read-only effect and descriptor predicates.
        # Every selected producer still performs its complete binary proof.
        return ()

    if count == 3:
        return ('prepare_ordinal_pair_copy10415.py', 'prepare_dead_vector_zeros10436.py',
                'prepare_ordinal_writer_overlap10443.py', 'prepare_probability_register_cursor10455.py',
                'prepare_probability_twist_read_reuse10462.py')
    return ('prepare_dead_vector_zeros10436.py', 'prepare_probability_register_cursor10454.py',
            'prepare_probability_twist_read_reuse10462.py')


def module_chain(document):
    """The original image rewrite owns exactly one Generic operation."""
    operations = [operation for program in document["programs"]
                  for operation in program["operations"]
                  if operation["type_type"] == "GenericOp"]
    if len(operations) != 1:
        return ()
    return original_ordinal_attention_passes(operations[0]["type"]["program"])


def restore_direct(program, *, directory):
    """Apply the original ordinal readers and packed transport when each is eligible."""
    from .optimization import (
        OriginalOptimizationPipeline, _seal_composition, checked_reference, packed_window_runtime_contract,
        pin, read, save,
    )
    from .packed_optimizer_layout import MANIFEST, NONALIAS
    from tt_finetune.runtime.native_kernel_variants import select_qualified_kernel_variants

    if (program.get("trace_replay") is not False or program.get("numerical_images_modified") is not False
            or program.get("layout_transport_contract") != SHARED_LAYOUT
            or program.get("no_physical_alias_or_readonly_credit") is not True):
        return program
    ordinal = checked_reference(program["ordinal_inputs"])
    composition = checked_reference(program["original_optimization_composition"])
    if not any(row["pass_name"] == "original_shared_backward_value_reuse"
               for row in read(composition["path"])["selections"]):
        return program
    has_attention_dataflow = any(
        module_chain(read(module["metadata"]["path"])) for module in program["modules"])
    if not has_attention_dataflow and MANIFEST not in program:
        return program
    from .original_optimizer_loader import original_source

    authority = original_source("prepare_dead_vector_zeros10436")
    if authority is None:
        raise ModuleNotFoundError("Original ordinal attention helper is unavailable")
    directory = Path(directory)
    pipeline = OriginalOptimizationPipeline(source_root=authority.resolve().parent, directory=directory)
    if MANIFEST in program and next(pipeline.packed_window_modules(program), None) is not None:
        layout_pipeline = OriginalOptimizationPipeline(
            source_root=pipeline.source_root, directory=directory / "original-reader-layout")
        before = layout_pipeline._binding(program, "input")
        passes = []
        revised, output = layout_pipeline.restore_outer_layout_reuse(
            program, before, passes, has_startup=bool(program["variant_schedule"]["startup"]),
            packed_window_inputs=True, reserve_shared_loss_inputs=has_attention_dataflow)
        if revised is not program and (has_attention_dataflow or NONALIAS in revised):
            layout_pipeline.record_selection(before, output, passes)
            program = _seal_composition(layout_pipeline, revised, preceding=composition)
            composition = checked_reference(program["original_optimization_composition"])
    if has_attention_dataflow:
        linked, changes = pipeline.restore_ordinal_attention_images(program)
        selected = dict(linked, modules=[dict(module) for module in linked["modules"]])
        select_qualified_kernel_variants(selected, directory=directory)
    elif NONALIAS in program:
        selected, changes = program, []
    else:
        return program
    window_proof = None
    packed = pipeline.restore_packed_windows(selected, stage="ordinal-")
    if packed is None and NONALIAS in selected:
        raise ValueError("The packed reader lifetime proof requires its original window transport")
    if packed is not None:
        windowed, window_receipt = packed
        window_proof = pin(window_receipt)
        if windowed.get("experimental_layout_transport") is not True:
            raise ValueError("Original packed-window linker did not declare its layout transport")
        window = packed_window_runtime_contract(windowed, read(window_receipt))
        selected = dict(selected, modules=windowed["modules"], original_packed_window_transport=window,
                        numerical_images_modified=True,
                        experimental_layout_transport=windowed["experimental_layout_transport"])
    schedule_proof = None
    if pipeline.attention_output_tiles_applicable(selected):
        scheduler = OriginalOptimizationPipeline(source_root=pipeline.source_root,
                                                 directory=directory / "original-output-schedule")
        schedule_passes = []
        selected, _ = scheduler.schedule_attention_output_tiles(
            selected, scheduler._binding(selected, "input"), schedule_passes)
        schedule_proof = schedule_passes[0]["result"]
    report = directory / "DIRECT_ORDINAL_COMPOSITION.json"
    save(report, dict(contract=DIRECT_CONTRACT, original_composition=composition, ordinal_inputs=ordinal,
                      original_modules=program["modules"], dataflow=changes, packed_window=window_proof,
                      output_schedule=schedule_proof,
                      qualified_kernel_variants=selected.get("qualified_kernel_variants", [])))
    selected[DIRECT_PROOF] = pin(report)
    selected["experimental_owned_forward"] = dict(
        selected["experimental_owned_forward"], numerical_images_and_arithmetic_unchanged=False,
        original_numerical_contract_retained_by_component_evidence=True)
    return selected


def verify_direct(program, *, dependencies=None):
    """Verify the fresh image chain and the original independently qualified variants."""
    from .original_optimizer_loader import ACTIVE, original_reference, original_source
    from .optimization import (
        checked_reference, packed_window_runtime_contract, phased_packed_window_sources, pin, read,
    )
    from tt_finetune.runtime.native_kernel_variants import verify_qualified_kernel_variant
    from .packed_optimizer_layout import NONALIAS, sealed_interval_scope

    def checked(identity):
        item = checked_reference(identity)
        if dependencies is not None:
            dependencies[item["path"]] = item["sha256"]
        return item

    def document(identity):
        return read(checked(identity)["path"])

    proof = program[DIRECT_PROOF]
    record = document(proof)
    if (record["contract"] != DIRECT_CONTRACT
            or record["original_composition"] != program["original_optimization_composition"]
            or record["ordinal_inputs"] != program["ordinal_inputs"]
            or record["qualified_kernel_variants"] != program.get("qualified_kernel_variants", [])
            or program.get("layout_transport_contract") != SHARED_LAYOUT
            or program["numerical_images_modified"] is not True
            or program["no_physical_alias_or_readonly_credit"] is not True
            or (not record["dataflow"] and (NONALIAS not in program or record["packed_window"] is None))):
        raise ValueError("Direct ordinal attention lacks its original composition proof")
    document(record["ordinal_inputs"])
    composition = document(record["original_composition"])
    parent = document(document(composition["output"])["program"])
    if NONALIAS in program or NONALIAS in parent:
        sealed_interval_scope(program, parent, composition["selections"])
        for item in composition["implementation_sources"]:
            checked(item)
    if parent["modules"] != record["original_modules"]:
        raise ValueError("Direct ordinal attention has a different compiled parent")
    if "original_direct_dense_prefix" in program:
        from .planning import _ordered_blocks_identity
        from .source_prefix_initialization import verify_direct_dense_prefixes

        # Check the physical initializer against the final numerical descriptors,
        # then verify the ordinal link against its original instruction stream.
        phases = parent["direct_physical_boundaries"]["phase_partitions"]
        digest = _ordered_blocks_identity({name: program["blocks"][name] for name in phases})
        if program["direct_placement_scope"] != dict(parent["direct_placement_scope"],
                                                      ordered_blocks_sha256=digest):
            raise ValueError("Compact prefix changed the original ordinal placement scope")
        logical = dict(program, blocks=parent["blocks"], initializers=parent["initializers"],
                       direct_placement_scope=parent["direct_placement_scope"])
        logical.pop("original_direct_dense_prefix")
        logical.pop("experimental_device_prefix_initializers")
        verify_direct_dense_prefixes(program, logical)
        program = logical
    fields = ("blocks", "layouts", "initializers", "variant_schedule", "ports",
              "completion_keep_cells", "direct_physical_boundaries", "direct_placement_scope")
    owner = program["experimental_owned_forward"]
    removable = {"actual_allocator_safety_reserve_bytes", "command_storage_bound_bytes"}
    before_owner = dict(parent["experimental_owned_forward"], numerical_images_and_arithmetic_unchanged=False,
                        original_numerical_contract_retained_by_component_evidence=True)
    if (any(program[key] != parent[key] for key in fields)
            or {key: value for key, value in owner.items() if key not in removable}
                != {key: value for key, value in before_owner.items() if key not in removable}):
        raise ValueError("Direct ordinal attention changed its compiler owners or schedule")

    patched = {row["binary_id"]: row for row in record["dataflow"]}
    variants = {row["binary_id"]: row for row in record["qualified_kernel_variants"]}
    before = {row["image"]["binary_id"]: row for row in parent["modules"]}
    after = {row["image"]["binary_id"]: row for row in program["modules"]}
    if (list(before) != list(after) or len(before) != len(parent["modules"])
            or len(after) != len(program["modules"]) or not (patched.keys() | variants.keys()) <= before.keys()
            or len(patched) != len(record["dataflow"]) or len(variants) != len(record["qualified_kernel_variants"])):
        raise ValueError("Direct ordinal attention changed the executable module roster")
    output_schedule = record.get("output_schedule")
    if output_schedule is not None:
        from .attention_output_applicability import verify_schedule

        scheduled_input = verify_schedule(program, output_schedule, dependencies=dependencies, fields=fields)
        after = {row["image"]["binary_id"]: row for row in scheduled_input["modules"]}
    compiler_output = after
    windows = record.get("packed_window")
    transport = program.get("original_packed_window_transport")
    if (windows is None) != (transport is None):
        raise ValueError("Direct ordinal attention lost its selected packed-window transport")
    if windows is not None:
        review = document(windows)
        for identity in phased_packed_window_sources(review):
            checked(identity)
        window_parent = document(document(review["parent_run"])["program"])
        window_output = document(review["program"])
        ordered = [row["image"]["binary_id"] for row in window_parent["modules"]]
        compiler_output = dict(zip(ordered, window_parent["modules"], strict=True))
        changed = {row["binary_id"]: row["original"] for row in review["changed"]}
        if (ordered != list(before) or patched.keys() & changed.keys() or variants.keys() & changed.keys()
                or window_output.get("experimental_layout_transport") is not True
                or program.get("experimental_layout_transport") is not True
                or window_output["modules"] != list(after.values())
                or any(window_parent[key] != program[key] or window_output[key] != program[key] for key in fields)
                or any(compiler_output.get(binary) != original for binary, original in changed.items())
                or any(compiler_output[binary] != after[binary] for binary in before.keys() - changed.keys())
                or packed_window_runtime_contract(program, review) != transport):
            raise ValueError("Direct ordinal packed windows changed another verified kernel or training instruction")
        for original in changed.values():
            checked({key: value for key, value in original["image"].items() if key != "binary_id"})
            checked(original["metadata"])
    for binary, module in before.items():
        target = compiler_output[binary]
        if binary not in patched and binary not in variants:
            if module != target:
                raise ValueError("Direct ordinal attention changed an unselected module")
            continue
        image = checked({key: value for key, value in module["image"].items() if key != "binary_id"})
        metadata = module["metadata"]
        if binary in patched:
            chain = module_chain(document(metadata))
            if not chain or len(chain) != len(patched[binary]["proofs"]):
                raise ValueError("Direct ordinal attention changed the original linker order")
            for step, reference in zip(chain, patched[binary]["proofs"], strict=True):
                review = document(reference)
                tool = original_source(Path(step).stem)
                producer = review["producer"]
                if ACTIVE.get() is not None:
                    producer = original_reference(producer)
                if (tool is None or producer != pin(tool)
                        or review["original_image"] != image
                        or review["original_metadata"] != metadata):
                    raise ValueError("Direct ordinal linker proof does not chain from the actual input")
                checked(producer)
                if "cursor_header" in review:
                    header = review["cursor_header"]
                    checked(original_reference(header) if ACTIVE.get() is not None else header)
                image = checked(review["candidate_image"])
                metadata = checked(review["candidate_metadata"])
        if binary in variants:
            variant = variants[binary]
            if (variant["source_image"] != dict(image, binary_id=binary)
                    or variant.get("source_metadata", metadata) != metadata):
                raise ValueError("Direct output-row variant has a different linked parent")
            verify_qualified_kernel_variant(target, image["path"], variant)
        elif target != dict(module, image=dict(image, binary_id=binary), metadata=metadata):
            raise ValueError("Direct ordinal output differs from the verified link")
    return proof
