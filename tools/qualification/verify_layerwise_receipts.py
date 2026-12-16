"""Recheck the installed PJRT collector, physical placement and asynchronous retirement after close."""
from pathlib import Path

from compare_reference import closed, inside, pin, read, require, verified
from strategy_evidence import _layerwise_selection, LAYERWISE


def _drain(directory, role, physical):
    context = directory / "scope.json"
    supervision = read(directory / "supervision.json")
    require(read(context)["role"] == role and supervision["returncode"] == 0
            and supervision["safety_event"] is None, f"completed worker {role}")
    receipt = read(directory / "DRAINED.json")
    for file, key in ((context, "context"), (directory / "pjrt.resources.jsonl", "events")):
        require(verified(dict(path=str(file), sha256=receipt[key])) == file, "PJRT worker evidence")
    require(receipt["hardware"] is physical, f"execution boundary {role}")
    return pin(directory / "DRAINED.json")


def _tables(job, plan, completions):
    from native_engine.pjrt_resources import verify_bound

    root = job / "rotary"
    require(verified(plan["rotary"]) == root / "TABLES.json", "PJRT rotary tables")
    tables = read(root / "TABLES.json")
    bound, actual = root / "bound", root / "physical"
    proposal = read(bound / "PROPOSED.json")
    check = verify_bound(bound, proposal, completions)
    component = actual / "COMPONENT.json"
    require(read(component) == dict(proposal, contract="PJRT_BOUND_COMPONENT_CHECK_V1", bound=check)
            and verified(read(actual / "scope.json")["approval"]) == component,
            "rotary placement and worker receipt")
    measured = verify_bound(actual, proposal, completions, physical=True)
    require(verified(tables["verified"]) == actual / "VERIFIED.json"
            and measured == read(actual / "VERIFIED.json") == dict(check, hardware_run=True)
            and tables["request"] == read(job / "discovery/ROTARY_REQUEST.json")
            and tables["tables"] == read(actual / "ROTARY_WORDS.json")
            and sorted(map(int, tables["tables"])) == sorted(tables["request"]["widths"]),
            "original initialization and verified constants")
    for pair in tables["tables"].values():
        require(set(pair) == {"sin", "cos"}, "complete rotary pair")
        for identity in pair.values():
            inside(actual, verified(identity))
    if "kv_topology" in tables["request"]:
        require(verified(tables["kv_receipt"]) == actual / "KV_RECEIPT.json", "KV topology")
    return dict(receipt=pin(component), resources=measured, widths=tables["request"]["widths"])


def audit(trial):
    # Import the installed planner, never monkeypatch or rebuild it in the comparator.
    from native_engine.pjrt_placement import COMPLETIONS, approve, barriers
    from native_engine.pjrt_resources import verify_bound

    protocol, public = closed(trial, source=False)
    require(public["execution"]["selected_path"] == LAYERWISE and public["status"] == "returned"
            and public["public_train_called"] is True and public["case"] == protocol["case"],
            "ordinary public Layerwise training")
    metrics = trial / "run/training/training_metrics.json"
    selection = inside(trial / "run", _layerwise_selection(metrics.parent, metrics))
    job = selection.parent
    plan = read(job / "PLANNING.json")
    proof = read(job / "PHYSICAL.json")
    bound = job / "bound"
    require(verified(plan["approved"]) == job / "APPROVED.json" and verified(plan["selection"]) == selection
            and verified(plan["scope"]) == bound / "PROPOSED.json"
            and verified(read(job / "scope.json")["approval"]) == job / "APPROVED.json"
            and read(selection)["horizon"] == read(metrics)["global_steps"] == public["expected_updates"],
            "program and horizon pin")
    workers = [("discovery", "discovery", False)]
    rotary = None
    if plan.get("rotary"):
        workers.extend((("rotary/bound", "rotary-bound", False), ("rotary/physical", "component", True),
                        ("training-discovery", "discovery", False)))
        rotary = _tables(job, plan, COMPLETIONS)
    workers.extend((("bound", "bound", False), (".", "training", True)))
    drains = [_drain(job / name, role, physical) for name, role, physical in workers]
    worker, placer = "native_engine.layerwise_worker", "native_engine.pjrt_placement"
    require(public["worker_modules"] == [worker] * (len(workers) - 2) + [placer, worker, placer, worker],
            "worker identities and order")
    proposed = read(bound / "PROPOSED.json")
    rebuild = approve(proposed, bound, public["expected_updates"])
    require(rebuild == read(job / "APPROVED.json")
            and barriers(job) == rebuild["barriers"], "same approved completion boundaries")
    del rebuild
    observed = verify_bound(job, proposed, COMPLETIONS, physical=True)
    require(proof["report"] == observed and observed["unexpected"] == 0
            and proof["dispatch"] == read(job / "DISPATCH.json") and proof["dispatch"],
            "physical conformance")
    # SystemMemoryCQInterface subtracts DispatchMemMap::UNRESERVED (four
    # host-aligned pointers), then allocates a quarter of whole transfer pages
    # to completions. The header is part of the host CQ, outside both rings.
    headers = []
    for item in proof["dispatch"]:
        usable = item["issue"] + item["completion"]
        header = item["bytes"] - usable
        alignment = header // 4
        page = 1 << 12  # pinned TT-Metal DispatchSettings::LOG_TRANSFER_PAGE_SIZE
        require(min(item.values()) > 0 and header == 4 * alignment and alignment > 0
                and alignment & (alignment - 1) == 0
                and item["completion"] == (usable // page // 4) * page,
                "SDK dispatch header and issue/completion split")
        headers.append(header)
    return dict(workers=drains, rotary=rotary, host_CQ_header_bytes=headers, planned_DRAM_per_bank=proposed["peak_per_bank"],
                planned_L1_per_bank=proposed.get("l1_peak_per_bank", 0), placement=observed,
                held_partition_returns=len(proposed.get("retained_at", [])), dispatch=proof["dispatch"],
                times=proof["seconds"], plan=pin(job / "PLANNING.json"), actual=pin(job / "PHYSICAL.json"))


if __name__ == "__main__":
    import argparse
    from compare_reference import write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = audit(args.trial.resolve(strict=True))
    write(args.report, report)
    print(report["placement"])
