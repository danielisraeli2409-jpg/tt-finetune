"""Resolve saved acceptance evidence for the frozen 75-case validation roster."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path

ACCEPTANCE_KEYS = (
    "full_acceptance", "matched_acceptance", "full_case_acceptance", "acceptance_result",
    "physical_and_numerical_acceptance", "final_acceptance_evidence", "acceptance",
)
CASE_SOURCES = (
    ("CAMPAIGN.json", "BASE-", 50), ("EXTENDED_REQUESTS.json", "RBS-", 20),
    ("FOLLOW_ON_FIVE_RBS.json", "FOLLOW-ON-", 5),
)


@lru_cache(maxsize=256)
def load(path):
    with path.open() as stream:
        return json.load(stream)


@lru_cache(maxsize=4096)
def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identity(path):
    return dict(path=str(path), sha256=digest(path))


def path_of(ref):
    text = ref if isinstance(ref, str) else ref.get("path") if isinstance(ref, dict) else None
    if not text or not text.startswith("/"):
        return None
    return Path(text)


def check(ref):
    path = path_of(ref)
    if path is None or not path.is_file():
        raise FileNotFoundError(str(ref))
    if isinstance(ref, dict) and ref.get("sha256") and digest(path) != ref["sha256"]:
        raise ValueError(f"Historical identity differs: {path}")
    return path


def current_artifacts(value):
    """Follow explicit current-run evidence while excluding prior controls."""
    for key, entry in value.items():
        if key in ("request", "worker_request", "source_request"):
            continue
        if key.startswith(("original_", "previous_", "prior_", "source_", "independent_")):
            continue
        ref = path_of(entry)
        if ref is not None and ref.suffix == ".json":
            if key in ("clean", "exact", "comparison", "audit", "actual_plan", "training") or any(
                word in key for word in ("metrics", "fit", "binding", "evidence", "report",
                                         "measured", "timing", "run", "repeat", "state")
            ):
                yield entry
        elif isinstance(entry, dict):
            yield from current_artifacts(entry)
        elif isinstance(entry, list):
            for row in entry:
                if isinstance(row, dict):
                    yield from current_artifacts(row)


def inspect_case(row, root, commit, historical_rbs08):
    acceptance = []
    seeds = [row[k] for k in ACCEPTANCE_KEYS if isinstance(row.get(k), (str, dict))]
    if row["case"] == "RBS-08":
        seeds.append(historical_rbs08)
    report = dict(case=row["case"], checkpoint=row["checkpoint"], revision=row.get("revision"),
                  geometry=row.get("geometry"), original_ledger_status=row["status"],
                  request=identity(check(row["request"])), historical_acceptance=acceptance,
                  historical_training=[], canonical_validation="PENDING_FROZEN_CANONICAL_RUN",
                  inventory_snapshot_commit=commit, entry="NativeEngine.fit")
    problems = report["unresolved_evidence_links"] = []
    queue = []
    found = set()
    for seed in seeds:
        try:
            source = check(seed)
        except (FileNotFoundError, ValueError) as error:
            problems.append(str(error))
            continue
        if source in found:
            continue
        found.add(source)
        acceptance.append(identity(source))
        queue.append((source, 0))
        fit_result = source.with_name("FIT_RESULT.json")
        if fit_result.is_file():
            queue.append((fit_result, 0))
    for name in ("metrics", "training_metrics", "fit_result", "result_record"):
        if path_of(row.get(name)) is not None:
            queue.append((row[name], 0))
    seen = set()
    for ref, depth in queue:
        path = ref if isinstance(ref, Path) else path_of(ref)
        if path in seen or path is None or not path.is_relative_to(root):
            continue
        seen.add(path)
        if not path.is_file():
            problems.append(f"Missing {path}")
            continue
        if not isinstance(ref, Path):
            try:
                check(ref)
            except (FileNotFoundError, ValueError) as error:
                problems.append(str(error))
                continue
        # Runtime reports are sometimes multi-megabyte trace documents. Their
        # sibling training metrics hold the actual executor and binding.
        if path.name == "native_program_metrics.json":
            peer = path.parent.parent / "training_metrics.json"
            if peer.is_file():
                queue.append((peer, depth))
            continue
        if path.stat().st_size > 16 * 1024 * 1024:
            problems.append(f"Large artifact requires targeted inspection: {path}")
            continue
        try:
            value = load(path)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            problems.append(f"Unreadable {path}: {error}")
            continue
        if not isinstance(value, dict):
            continue
        execution = value.get("execution")
        execution = execution if isinstance(execution, dict) else {}
        mode = execution.get("actual_executor")
        updates = value.get("invocation_steps", value.get("steps"))
        if (execution.get("mode") == "original_layerwise" and value.get("global_steps") == 24
                and len(value.get("step_e2e_seconds", [])) == 24):
            mode = "original_layerwise"
            updates = 24
        if mode is not None:
            if isinstance(updates, list):
                updates = len(updates)
            if updates != 24:
                continue
            binding_ref = execution.get("binding")
            training = dict(metrics=identity(path), execution_mode=mode,
                            runtime=execution.get("runtime"), program=execution.get("program"),
                            step_timing_scope=value.get("step_timing_scope"))
            if binding_ref:
                try:
                    binding = check(binding_ref)
                    doc = load(binding)
                    source_files = doc.get("source_files", {})
                    if source_files:
                        encoded = json.dumps(dict(schema="PORTABLE_PACKAGE_SOURCE_SHA256_V1",
                                                  files=source_files),
                                             sort_keys=True, separators=(",", ":")).encode()
                        training["source_fingerprint"] = sha256(encoded).hexdigest()
                    training.update(binding=identity(binding), source_file_count=len(source_files))
                except (FileNotFoundError, ValueError) as error:
                    problems.append(str(error))
            report["historical_training"].append(training)
            continue
        if depth < 3 and len(queue) < 40:
            queue.extend((link, depth + 1) for link in current_artifacts(value))
    return report


def main():
    parser = ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("commit")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.workspace.resolve(strict=True)
    ledger = root / "universal-campaign-70-001"
    rbs08 = str(root / "run-records/RBS-08-FIT-116-24-UPDATE-QUALIFICATION-20261124-001/FULL_CASE_ACCEPTANCE.json")
    rows = []
    for filename, prefix, count in CASE_SOURCES:
        source = load(ledger / filename)["rows"]
        if [row["case"] for row in source] != [f"{prefix}{i:02d}" for i in range(1, count + 1)]:
            raise ValueError(f"Campaign roster/order differs: {filename}")
        rows.extend(inspect_case(row, root, args.commit, rbs08) for row in source)
    assert len(rows) == 75
    summary = dict(total=len(rows), linked_acceptance_receipts=sum(bool(row["historical_acceptance"]) for row in rows),
                   linked_24_update_metrics=sum(bool(row["historical_training"]) for row in rows),
                   canonical_training_completed=0,
                   historical_modes=Counter(run["execution_mode"] for row in rows for run in row["historical_training"]))
    with args.output.open("x") as stream:
        json.dump(dict(summary=summary, rows=rows), stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
