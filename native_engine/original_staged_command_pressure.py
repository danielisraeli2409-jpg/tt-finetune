"""Feed matching original SDK command-seal evidence into scope selection."""

from pathlib import Path
import re

from .numerical_preparation import _program_identity
from .structural import pin, read


CATALOG = Path(__file__).with_name("resources") / "original-staged-command-pressure.json"
PAGED = "original_paged_native_commands_v1"
_DRAM_FAILURE = re.compile(
    r"allocate (\d+) B DRAM buffer across (\d+) banks, where each bank needs to store "
    r"(\d+) B, but bank size is \d+ B \(allocated: \d+ B, free: (\d+) B, "
    r"largest free block: (\d+) B\)"
)


def command_seal_pressure(failure):
    """Read the original allocator's actual scope and contiguous limit."""
    message = failure.get("error", "")
    match = _DRAM_FAILURE.search(message)
    if (match is None or "MeshDeviceImpl::end_mesh_trace(" not in message
            or failure["worker_status"] != "failed"):
        return None
    total, banks, requested, free, largest = map(int, match.groups())
    if not (banks > 0 and total <= banks * requested and 0 < largest <= free
            and requested > largest):
        raise ValueError("Original command failure does not prove staged pressure")
    return dict(requested_total_bytes=total, banks=banks, requested_per_bank=requested,
                free_per_bank=free, largest_free_per_bank=largest, phase=failure["phase"],
                shortage_per_bank=requested-largest)


def _checked(seal):
    if pin(seal["path"]) != seal:
        raise ValueError("Original command-pressure authority changed")
    return read(seal["path"])


def _output_identity(program):
    """Compare the verified typed payloads across fresh optimizer directories."""
    program = dict(program)
    program.pop("original_optimization_composition", None)
    if "experimental_shared_backward_reuse" in program:
        # The original projection also excludes this pass receipt. Every
        # binding, instruction and ordered executable remains in the key.
        shared = dict(program["experimental_shared_backward_reuse"])
        shared.pop("proof", None)
        program["experimental_shared_backward_reuse"] = shared
    return _program_identity(program)


def find(program, *, scope, runtime, runtime_contract, observation):
    """Find a pointer to an exact full-scope command allocation failure.

    The scope selector evaluates paging and other execution capabilities
    separately. A match supplies no allocator credit or proof of another route.
    """
    if scope is None or observation is None or runtime_contract is None:
        return None
    candidates = [row for row in read(CATALOG) if row["runtime_sha256"] == runtime["sha256"]
                  and row["source_manifest_sha256"] == runtime_contract.get("source_manifest_sha256")
                  and row["preparation_scope"] == scope]
    if not candidates:
        return None
    current = _checked(observation)
    selection = program.get("original_optimization_composition")
    if selection is None:
        return None
    composition = _checked(selection)
    candidate_input = _program_identity(_checked(_checked(composition["input"])["program"]))
    for row in candidates:
        if row["numerical_input_identity"] != candidate_input:
            continue
        output = _checked(_checked(composition["output"])["program"])
        before = _checked(row["pre_model_observation"])
        if (current["physical_card"] != before["physical_card"]
                or current["actual_allocator_observation"] != before["actual_allocator_observation"]
                or current.get("runtime_libraries") != before.get("runtime_libraries")):
            continue
        failure = _checked(row["terminal_command_failure"])
        words = row["empty_observation"]
        if pin(words["path"]) != words or Path(words["path"]).stat().st_size:
            raise ValueError("Original command failure occurred after update observations")
        pressure = command_seal_pressure(failure)
        if pressure is None or failure["prepared_program_worker"]["runtime"]["sha256"] != runtime["sha256"]:
            raise ValueError("Original measured command-seal pressure has a different runtime")
        legacy = _checked(failure["prepared_program_worker"]["program"]["template"])
        old = legacy["device_schedule"]
        prior_composition = _checked(legacy["original_optimization_composition"])
        prior_input = _program_identity(_checked(_checked(prior_composition["input"])["program"]))
        prior_output = _checked(_checked(prior_composition["output"])["program"])
        from hashlib import sha256
        from .optimization_continuity import _projection

        if (old["mode"] != "full_step_resident" or prior_input != candidate_input
                or sha256(_projection(prior_output).encode()).hexdigest() != row["optimized_output_sha256"]):
            raise ValueError("Original command pressure is unrelated to this full-step graph")
        if (_output_identity(output) != _output_identity(prior_output)
                and sha256(_projection(output).encode()).hexdigest() != row["optimized_output_sha256"]):
            continue
        result = dict(observation=row["terminal_command_failure"], legacy_template=(
            failure["prepared_program_worker"]["program"]["template"]), allocator=pressure,
            same_typed_input_and_optimized_output=True, same_card_and_allocator_scope=True,
            alternative_physical_fit_verified=False)
        source = row.get("source_request")
        if source is not None:
            # Use the capture that produced the same optimized program and
            # whose device worker recorded the failure. The request layer
            # rechecks its input plan against the current user request.
            capture = Path(result["legacy_template"]["path"]).parent.parent / "capture/request.json"
            typed_request = _checked(source)
            if (Path(source["path"]) != capture
                    or typed_request["native_compile_options"] != scope["compile_options"]["requested"]):
                raise ValueError("Original command pressure has a different Source request")
            result["source_request"] = source
        return result
    return None
