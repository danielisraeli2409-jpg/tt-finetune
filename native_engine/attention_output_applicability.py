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
        return original_schedule(operation)

    # The existing scheduler identifies the phase using the numerical arity.
    # Give it that view and keep every actual port, index and argument intact.
    numerical = dict(operation, type=dict(fields, io_tensors=[
        tensor for index, tensor in enumerate(io) if index not in metadata]))
    selected = original_schedule(numerical)
    if selected is None:
        return None
    result, proof = selected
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
