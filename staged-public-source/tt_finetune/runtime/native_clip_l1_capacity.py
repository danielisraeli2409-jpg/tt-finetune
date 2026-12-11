"""Carry a verified Resident L1 budget to the existing packed clipping owner."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path


_BUDGET = ContextVar("native_grouped_clip_l1_budget", default=None)
_FRONTIER_ERROR = "private L1 root conflicts with known whole-program CB frontier"


class SourceClippingReplan(RuntimeError):
    """A closed preparation checked a smaller capacity for the source clip owner."""

    def __init__(self, witness, bytes_per_core, source_steps):
        super().__init__(f"Packed clipping needs the observed {bytes_per_core:,}-byte per-core budget")
        self.witness = witness
        self.source_steps = source_steps


class _NotClippingFrontier(ValueError):
    """The observed L1 boundary does not identify an applicable clip owner."""


def _read(item, inputs):
    from .native_input_tape import digest

    path = Path(item["path"])
    if not path.is_absolute() or path.resolve(strict=True) != path or digest(path) != item["sha256"]:
        raise ValueError("Native clipping L1 evidence has changed")
    inputs[str(path)] = item["sha256"]
    return path


def _one_log_record(lines, prefix):
    records = [json.loads(line.removeprefix(prefix)) for line in lines if line.startswith(prefix)]
    if len(records) != 1:
        raise ValueError("Expected one Native clipping allocator observation")
    return records[0]


def source_clip_budget(receipt, request, runtime, *, for_saved_reference=False):
    """Rebuild the budget from an exact previous request and completed worker."""
    from native_engine.private_l1_preparation import _geometry
    from native_engine.source_reuse import _config, _same_batches
    from ..kernels.tt_lang_grouped_gradient_l2_norm import GROUPED_NORM_CB_BUDGET as stock

    inputs = {}
    authority = json.loads(_read(receipt, inputs).read_bytes())
    if authority["schema"] != "NATIVE_PACKED_CLIP_L1_FRONTIER_V1":
        raise ValueError("Unrecognized Native clipping capacity evidence")
    prior = json.loads(_read(authority["source_request"], inputs).read_bytes())
    for key in ("config", "batches"):
        path = prior[key]
        _read(dict(path=path, sha256=prior["inputs"][path]), inputs)
    fields = ("data_plan", "device", "expected_lease_paths", "steps", "planned_optimizer_steps",
              "initial_optimizer_step", "resume_identity", "input_requirements",
              "source_numerical_policy", "native_compile_options", "runtime_libraries")
    if (any(prior.get(key) != request.get(key) for key in fields)
            or _config(prior["config"]) != _config(request["config"])
            or not _same_batches(prior["batches"], request["batches"])):
        raise ValueError("Native clipping L1 frontier belongs to another prepared request")

    terminal = json.loads(_read(authority["terminal"], inputs).read_bytes())
    metrics = json.loads(_read(authority["metrics"], inputs).read_bytes())
    log = _read(authority["worker_log"], inputs)
    words = _read(authority["step_words"], inputs)
    if (terminal.get("returncode") != 1 or terminal.get("safety_event") is not None
            or terminal.get("device") != prior["device"]
            or metrics.get("worker_status") != "failed" or metrics.get("status") != "FAILED"
            or metrics.get("device_close_failure_owners_quarantined") is not False
            or metrics.get("error") != _FRONTIER_ERROR or words.stat().st_size != 0
            or log.parent != Path(authority["terminal"]["path"]).parent):
        raise ValueError("Expected a closed Native L1 frontier failure before all updates")
    worker = metrics["prepared_program_worker"]
    if for_saved_reference:
        # The original runtime identity remains part of the saved reference
        # closure. This selection must never start a new recording.
        _read(worker["runtime"], inputs)
    elif worker["runtime"]["sha256"] != runtime["sha256"]:
        raise ValueError("Native clipping L1 measurement belongs to a different runtime")
    plan = worker["program"]
    template = json.loads(_read(plan["template"], inputs).read_bytes())
    if (template["device_schedule"]["mode"] != "full_step_resident"
            or template["source"] != authority["source_request"]):
        raise ValueError("Clipping budget requires a full-step Resident scope")
    lines = log.read_text().splitlines()
    if not any("Closing devices in cluster completed." in line for line in lines):
        raise ValueError("No completed device close evidence for the L1 frontier")
    measured = _one_log_record(lines, "PRIVATE_L1_PREPARATION_REQUESTS ")
    _one_log_record(lines, "PRELAUNCH_MEMORY ")
    peak = measured["peak_rounded4096_bytes_per_core"]
    maximum = measured["maximum_rounded4096_request_per_core"]
    if (not 0 < maximum <= peak or peak % 4096 or maximum % 4096 or not measured["requests"]):
        raise _NotClippingFrontier("Expected positive, aligned private Normal L1 requests")
    root = peak + 2 * maximum + 4096
    geometry, sdk_geometry, sdk_sources = _geometry()
    for identity in (sdk_geometry, *sdk_sources):
        inputs[identity["path"]] = identity["sha256"]
    # Use the original normal pool, the measured root, and one fewer byte for
    # the runtime's strict inequality. Whole-tile rounding leaves alignment
    # headroom here. The live runtime continues to verify actual CB placement.
    available = geometry["normal_L1_top_address"] - geometry["unreserved_CB_base"] - root - 1
    budget = min(stock, available // 4096 * 4096)
    if not 0 < budget < stock:
        raise _NotClippingFrontier("Native clipping measurement does not provide a smaller positive CB budget")

    # A large clipping GenericOp must be the permanent frontier in this
    # exact program. Avoid applying the budget after another kernel failed.
    terms = template["experimental_adaptive_L1_workspace"]["CB_frontier_terms"]
    biggest = max(terms, key=lambda row: row["total_descriptor_bytes"])
    module, = (module for module in template["modules"] if module["image"]["binary_id"] == biggest["binary_id"])
    metadata = json.loads(_read(module["metadata"], inputs).read_bytes())
    operation = metadata["programs"][biggest["program"]]["operations"][biggest["operation"]]
    if (biggest["total_descriptor_bytes"] <= available
            or operation["type_type"] != "GenericOp"
            or not any("Exact per-region BF16 square -> FP32-destination reduce -> sqrt." in kernel["source"]
                       for kernel in operation["type"]["program"]["kernels"] if isinstance(kernel["source"], str))):
        raise _NotClippingFrontier("Native clipping is not the conflicting planned CB owner")
    return budget, inputs


def observed_source_clipping_replan(program, failure, *, worker_log, report, words, runtime, directory):
    """Bind an actual, typed, zero-update frontier to the same Source request."""
    if (failure.get("error") != _FRONTIER_ERROR or worker_log is None
            or failure.get("device_close_failure_owners_quarantined") is not False
            or failure.get("status") != "FAILED"
            or program["device_schedule"]["mode"] != "full_step_resident"
            or not program.get("experimental_adaptive_L1_workspace", {}).get("CB_frontier_terms")
            or program.get("trace_replay") is not False):
        return None
    from native_engine.structural import pin

    source = program["source"]
    prior = json.loads(_read(source, {}).read_bytes())
    if prior["source_numerical_policy"].get("grouped_clip_l1_budget_bytes") is not None:
        return None
    log = _read(worker_log, {})
    witness = Path(directory) / "ORIGINAL_POSITIVE_CLIPPING_L1_FRONTIER.json"
    evidence = dict(schema="NATIVE_PACKED_CLIP_L1_FRONTIER_V1", source_request=source,
                    terminal=pin(log.with_name("supervision.json")), metrics=pin(report),
                    worker_log=worker_log, step_words=pin(words))
    with witness.open("x") as stream:
        json.dump(evidence, stream, indent=2)
        stream.write("\n")
    identity = pin(witness)
    try:
        budget, _ = source_clip_budget(identity, prior, runtime)
    except _NotClippingFrontier:
        return None
    steps = (prior.get("capture_step_policy") or {}).get("requested_steps")
    return SourceClippingReplan(identity, budget, steps)


@contextmanager
def grouped_clip_l1_scope(budget):
    token = _BUDGET.set(budget)
    try:
        yield
    finally:
        _BUDGET.reset(token)


def grouped_clip_l1_budget(*, use_normal_ceiling=True):
    from .native_l1_plan import normal_l1_cb_budget
    from ..kernels.tt_lang_grouped_gradient_l2_norm import GROUPED_NORM_CB_BUDGET

    explicit = _BUDGET.get()
    if explicit is not None or not use_normal_ceiling:
        return explicit
    ceiling = normal_l1_cb_budget()
    return None if ceiling is None else min(GROUPED_NORM_CB_BUDGET, ceiling)


def bound_source_clip_l1_budget(source_request, data_plan):
    """Read the packing budget from the already selected typed Source."""
    if source_request is None:
        return None
    from ..kernels.tt_lang_grouped_gradient_l2_norm import GROUPED_NORM_CB_BUDGET

    request = json.loads(_read(source_request, {}).read_bytes())
    if request["data_plan"] != data_plan:
        raise ValueError("Clipping budget belongs to a different prepared data plan")
    budget = request["source_numerical_policy"].get("grouped_clip_l1_budget_bytes")
    if budget is not None and (
            type(budget) is not int or not 0 < budget < GROUPED_NORM_CB_BUDGET or budget % 4096):
        raise ValueError("Original grouped clipping budget must be positive and L1-page aligned")
    return budget
