"""Bind the original BF16 attention scheduler to its equal-QKV domain."""

from functools import partial
import re

from native_engine.original_optimizer_loader import original_module


def _attention_metadata_inputs(operation):
    """Identify the existing read-only probability and compact-mask ports."""
    kernels = operation["program"]["kernels"]
    readers = [kernel for kernel in kernels if kernel["config_type"] == "ReaderKernelConfig"]
    if len(readers) != 1:
        return set()
    reader, = readers
    io = operation["io_tensors"]
    metadata = set()
    for name, operand, slot in re.findall(
            r"const auto (probability_metadata|compact)=TensorAccessor\(TensorAccessorArgs<"
            r"tensor_accessor::detail::get_tensor_accessor_args_cta_offset<(\d+),\s*\d+>"
            r"\(\),(\d+)>\(\),get_common_arg_val<uint32_t>\(\3\),4096\);", reader["source"]):
        args = reader["common_rt_args"]["args"]
        operand, slot = int(operand), int(slot)
        if not (3 <= operand < len(io) and slot < len(args)
                and args[slot]["arg"].get("operand_index") == operand):
            raise ValueError("Attention output scheduling lost its metadata reader operand")
        descriptor = io[operand]["desc"]
        shape = descriptor["shape"]
        dtype = "Int32" if name == "probability_metadata" else "Float32"
        if (descriptor["layout"]["memory_desc"]["data_type"] != dtype
                or len(shape) != 2 or shape[1] != 32 or shape[0] <= 0 or shape[0] % 32
                or (name == "probability_metadata" and shape[0] != 32)):
            raise ValueError("Attention output scheduling changed its metadata reader ABI")
        metadata.add(operand)
    return metadata


def _independent_backward_rows(result, proof):
    """Extend the head scheduler to correction and dQ with complete inner reductions."""
    if (not proof.get("original_serial_owner") or not proof.get("inner_reduction_order_unchanged")
            or not proof.get("independent_output_partition_exact")):
        return result, proof
    from copy import deepcopy
    from tt_finetune.kernels.tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

    program = result["type"]["program"]
    kernels = program["kernels"]
    heads, rows, width = (proof[k] for k in ("heads", "sequence_tiles", "dimension_tiles"))
    jobs = heads * rows
    x0, y0 = proof["new_grid"]
    mx, my = BLACKHOLE_P150A_GRID
    workers, x, y = max((x*y, x, y) for x in range(1, mx+1) for y in range(1, my+1)
                        if x*y <= jobs)
    if workers <= x0*y0 or len(kernels) != 3 or program.get("semaphores"):
        return result, proof
    old = dict(core_ranges=[dict(start_coord=dict(x=0, y=0), end_coord=dict(x=x0-1, y=y0-1))])
    if (any(k['core_ranges'] != old for k in kernels)
            or any(cb['core_range'] != old or 'buffer' in cb for cb in program['cbs'])):
        return result, proof
    reader, compute, writer = (k["source"] for k in kernels)
    # Check the emitted phase, not the presence of a different adjoint in comments.
    phases = [i for i in (0, 1) if f'qi=({i}==2)?inner:outer;' in reader
              and f'ki=({i}==2)?outer:inner;' in reader]
    if len(phases) != 1 or 'for (uint32_t inner=0;inner<st;++inner)' not in compute:
        return result, proof
    phase, = phases
    span = 1 if phase == 0 else width
    if (('if (inner+1==st) publish_correction();' if phase == 0 else
         'gradient_mma<27,22,16,17,19,1,false>(0,d,inner);') not in compute
            or writer.count('noc.async_write(') != 1 or '.page_id=tile' not in writer):
        return result, proof
    # Every output job owns a contiguous row of destination tiles. No changes
    # to the handshakes, metadata access, math, inner order or per-worker CBs.
    sources = []
    for role, body in enumerate((reader, compute, writer)):
        worker = f'get_absolute_logical_y()*{x0}u+get_absolute_logical_x()'
        group_limit = 'bh' if role == 0 else f'{heads}u'
        before = (f'for (uint32_t group=attention_head_worker;group<{group_limit};'
                  f'group+={x0*y0}u) {{\n        ')
        after = (f'for (uint32_t output_job=attention_head_worker;output_job<{jobs}u;'
                 f'output_job+={workers}u) {{\n        ')
        if role == 2:
            before += f'for (uint32_t tile=group*{rows*span}u;tile<(group+1)*{rows*span}u;++tile) {{'
            after += f'for (uint32_t tile=output_job*{span}u;tile<(output_job+1)*{span}u;++tile) {{'
        else:
            before += 'for (uint32_t outer=0;outer<st;++outer) {'
            after += f'const uint32_t group=output_job/{rows}u;\n        {{ const uint32_t outer=output_job%{rows}u;'
        if (body.count(worker) != 1 or body.count(before) != 1
                or body.count('group=attention_head_worker') != 1):
            return result, proof
        sources.append(body.replace(worker, f'get_absolute_logical_y()*{x}u+get_absolute_logical_x()')
                       .replace(before, after))
    updated = deepcopy(result)
    grid = dict(core_ranges=[dict(start_coord=dict(x=0, y=0), end_coord=dict(x=x-1, y=y-1))])
    for kernel, source in zip(updated["type"]["program"]["kernels"], sources, strict=True):
        kernel.update(source=source, core_ranges=grid)
    for cb in updated["type"]["program"]["cbs"]:
        cb["core_range"] = grid
    return updated, dict(proof, new_grid=[x, y], previous_head_grid=[x0, y0],
                         complete_query_row_tiles=span,
                         new_aggregate_CB_bytes=workers * proof["CB_bytes_per_worker"])


def scheduled(operation, *, original_schedule=None):
    metadata = set()
    if operation['type_type'] == 'GenericOp':
        fields = operation["type"]
        io = fields["io_tensors"]
        inputs = io[:3]
        if len(inputs) == 3:
            query, key, value = (tensor['desc']['shape'] for tensor in inputs)
            if query != key or query != value:
                return None
        metadata = _attention_metadata_inputs(fields)
    if original_schedule is None:
        original_schedule = original_module("prepare_native_serial_attention_output10699").scheduled
    if not metadata:
        selected = original_schedule(operation)
        return None if selected is None else _independent_backward_rows(*selected)

    # The existing scheduler identifies the phase using the numerical arity.
    # Give it that view and keep every actual port, index and argument intact.
    numerical = dict(operation, type=dict(fields, io_tensors=[
        tensor for index, tensor in enumerate(io) if index not in metadata]))
    selected = original_schedule(numerical)
    if selected is None:
        return None
    result, proof = _independent_backward_rows(*selected)
    result["type"]["io_tensors"] = io
    return result, dict(proof, unchanged_read_metadata_operands=sorted(metadata))


OUTPUT_TILES = "experimental_independent_attention_output_tiles"
DIRECT_PROOF = "direct_original_attention_output_tiles_proof"
DIRECT_CONTRACT = "DIRECT_ORIGINAL_ATTENTION_OUTPUT_TILES_V1"
DIRECT_CAPABILITY = "original_direct_attention_output_tiles_v1"
FIXED_FIELDS = ("blocks", "layouts", "initializers", "variant_schedule", "ports",
                "completion_keep_cells", "direct_physical_boundaries", "direct_placement_scope",
                "original_compiled_threefry_inputs")


def verify_schedule(program, output_schedule, *, dependencies=None, fields=FIXED_FIELDS):
    """Verify the original output-tile linker and return its numerical parent."""
    from .optimization import checked_reference, pin, read

    def checked(identity):
        item = checked_reference(identity)
        if dependencies is not None:
            dependencies[item["path"]] = item["sha256"]
        return item

    def document(identity):
        return read(checked(identity)["path"])

    after = {row["image"]["binary_id"]: row for row in program["modules"]}
    schedule = document(output_schedule)
    scheduled_input = document(schedule["parent_program"])
    scheduled_output = document(schedule["candidate_program"])
    scheduled_modules = {row["image"]["binary_id"]: row for row in scheduled_input["modules"]}
    changes = {row["before"]["image"]["binary_id"]: row for row in schedule["module_changes"]}
    original = original_module("prepare_native_serial_attention_output10699")
    if (schedule["producer"] != pin(original.__file__)
            or schedule["all_math_kernels_inner_loops_IO_CB_formats_and_capacities_unchanged"] is not True
            or document(schedule["parent_run"])["program"] != schedule["parent_program"]
            or not changes or len(changes) != len(schedule["module_changes"])
            or len(scheduled_modules) != len(scheduled_input["modules"])
            or len(after) != len(program["modules"]) or list(scheduled_modules) != list(after)
            or not changes.keys() <= after.keys()
            or scheduled_output["modules"] != program["modules"]
            or scheduled_output[OUTPUT_TILES] != program[OUTPUT_TILES]
            or any(program.get(key) != scheduled_input.get(key) for key in fields)
            or {key: value for key, value in scheduled_output.items() if key not in ("modules", OUTPUT_TILES)}
               != {key: value for key, value in scheduled_input.items() if key not in ("modules", OUTPUT_TILES)}):
        raise ValueError("Direct attention scheduler changed its input contract")
    for identity in (schedule["producer"], schedule["overlay_build"], *schedule["scheduling_dependencies"]):
        checked(identity)
    for binary, module in scheduled_modules.items():
        change = changes.get(binary)
        if change is None:
            if module != after[binary]:
                raise ValueError("Direct attention scheduler changed an unselected module")
            continue
        if (change["before"] != module or change["after"] != after[binary]
                or not change["proofs"]
                or any(row["independent_output_partition_exact"] is not True
                       or row["inner_reduction_order_unchanged"] is not True for row in change["proofs"])):
            raise ValueError("Direct attention scheduler lost the independent output proof")
        for variant in (module, after[binary]):
            checked({key: value for key, value in variant["image"].items() if key != "binary_id"})
            checked(variant["metadata"])
        for identity in (change["patch"], *change["source_files"]):
            checked(identity)
    return scheduled_input


def prepare_direct(program, *, directory, runtime_capabilities):
    """Connect the original linker to an otherwise unchanged typed compiler output."""
    if (DIRECT_CAPABILITY not in runtime_capabilities
            or program.get("trace_replay") is not False
            or program.get("numerical_images_modified") is not False
            or program.get("no_physical_alias_or_readonly_credit") is not True):
        return program
    from pathlib import Path

    from .optimization import OriginalOptimizationPipeline, _seal_composition

    if not OriginalOptimizationPipeline.attention_output_tiles_applicable(program):
        return program
    original = original_module("prepare_native_serial_attention_output10699")
    pipeline = OriginalOptimizationPipeline(source_root=Path(original.__file__).resolve().parent,
                                            directory=directory)
    selections = []
    binding = pipeline._binding(program, "input")
    selected, result = pipeline.schedule_attention_output_tiles(program, binding, selections)
    proof = selections[0]["result"]
    verify_schedule(selected, proof)
    selected[DIRECT_PROOF] = proof
    selected["numerical_images_modified"] = True
    selected["experimental_owned_forward"] = dict(
        selected["experimental_owned_forward"], numerical_images_and_arithmetic_unchanged=False,
        original_numerical_contract_retained_by_component_evidence=True)
    result = pipeline._binding(selected, "typed-output", previous_binding=result)
    pipeline.record_selection(binding, result, selections)
    return _seal_composition(pipeline, selected, preceding=program.get("original_optimization_composition"))


if __name__ == '__main__':
    original = original_module("prepare_native_serial_attention_output10699")
    original.scheduled = partial(scheduled, original_schedule=original.scheduled)
    original.main()
