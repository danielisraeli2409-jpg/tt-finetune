"""Bounded dataset validation and human-readable token supervision previews."""

from __future__ import annotations

from collections import Counter
import itertools
import math
from time import perf_counter

from .core import DataError, identity
from .schema import normalize_record
from .tokenization import tokenize_record, preview_tokens


def inspect_dataset(
    plan,
    *,
    max_records=1000,
    preview=2,
    preview_tokens_limit=64,
    step_latency_seconds=None,
    count_records=False,
):
    """Inspect a bounded sample; counts are never presented as whole-dataset counts."""
    if max_records < 1 or preview < 0:
        raise DataError("Invalid inspection bounds")
    started = perf_counter()
    source_count = plan.dataset.count
    if count_records and source_count is None:
        if not plan.dataset.replayable or not plan.dataset.finite:
            raise DataError(
                "Full record count needs a finite, repeatable source or a finite take() view"
            )
        source_count = plan.dataset.count_records()
    lengths, errors, examples = [], [], []
    formats, columns, roles = Counter(), set(), Counter()
    seen, duplicates, empty, malformed = set(), 0, 0, 0
    empty_records = fully_masked = 0
    ignored = supervised = total = truncated = 0
    inspected = 0
    for index, row in enumerate(itertools.islice(plan.dataset, max_records)):
        inspected += 1
        columns.update(row)
        try:
            record = normalize_record(row, plan.config)
            formats[record.format] += 1
            roles.update(m.role for m in record.messages)
            # Exclude provenance when counting identical content.
            key = identity(
                {
                    "messages": [m.to_dict() for m in record.messages],
                    "text": record.text,
                    "tokens": record.tokens,
                }
            )
            if key in seen:
                duplicates += 1
            seen.add(key)
            sample = tokenize_record(record, plan.tokenizer, plan.config)
            if sample is None:
                empty += 1
                fully_masked += 1
                continue
            n = len(sample.input_ids)
            lengths.append(n)
            total += n
            supervised += sum(x != -100 for x in sample.labels[1:])
            ignored += sum(x == -100 for x in sample.labels[1:])
            truncated += (
                n > plan.max_seq_length and plan.config.long_documents == "truncate"
            )
            if len(examples) < preview:
                examples.append(
                    {
                        "source": record.provenance,
                        "format": record.format,
                        "rendered": sample.metadata.get("rendered_text"),
                        "processing": {
                            k: v
                            for k, v in sample.metadata.items()
                            if k != "rendered_text"
                        },
                        "tokens": preview_tokens(sample, plan.tokenizer)[
                            :preview_tokens_limit
                        ],
                    }
                )
        except (ValueError, KeyError, TypeError) as error:
            malformed += 1
            if "masked" in str(error).lower():
                empty += 1
                fully_masked += 1
            if "empty" in str(error).lower():
                empty_records += 1
            if len(errors) < 20:
                errors.append(
                    {
                        "row": index,
                        "source": row.get("_provenance"),
                        "error": str(error),
                    }
                )
    if lengths:
        ordered = sorted(lengths)
        quantile = lambda p: ordered[round((len(ordered) - 1) * p)]
        stats = {
            "min": ordered[0],
            "median": quantile(0.5),
            "p95": quantile(0.95),
            "max": ordered[-1],
        }
    else:
        stats = {key: None for key in ("min", "median", "p95", "max")}
    histogram = Counter(2 ** math.ceil(math.log2(max(1, x))) for x in lengths)
    capacity = sum(
        math.ceil(min(n, plan.max_seq_length) / plan.config.pad_to_multiple_of)
        * plan.config.pad_to_multiple_of
        if plan.config.padding == "dynamic"
        else math.ceil(plan.max_seq_length / plan.config.pad_to_multiple_of)
        * plan.config.pad_to_multiple_of
        for n in lengths
    )
    useful = sum(min(n, plan.max_seq_length) for n in lengths)
    seconds = perf_counter() - started
    return {
        "scope": "bounded inspection sample",
        "records_inspected": inspected,
        "known_source_records": source_count,
        "record_limit": max_records,
        "source_fingerprint": plan.dataset.fingerprint,
        "plan_fingerprint": plan.fingerprint,
        "formats": dict(formats),
        "columns": sorted(columns),
        "roles": dict(roles),
        "malformed_records": malformed,
        "fully_masked_or_empty": empty,
        "empty_records": empty_records,
        "fully_masked_records": fully_masked,
        "errors": errors,
        "duplicate_records_in_sample": duplicates,
        "length_tokens": stats,
        "length_distribution_power_of_two": {
            str(k): v for k, v in sorted(histogram.items())
        },
        "truncated_records": truncated,
        "truncation_fraction": truncated / max(1, len(lengths)),
        "supervised_tokens": supervised,
        "ignored_tokens": ignored,
        "tokens": total,
        "padding_efficiency_estimate": useful / max(1, capacity),
        "packing": {
            "strategy": plan.config.packing_strategy,
            "boundary": plan.config.packing_boundary,
            "efficiency": None,
            "note": "Use measure_batches() for actual packed batch efficiency",
        },
        "composition": plan.dataset.composition,
        "tokenizer_identity": plan.contract["tokenizer"],
        "chat_template": plan.config.chat_template or "tokenizer",
        "replayable": plan.dataset.replayable,
        "cpu_processing_seconds": seconds,
        "cpu_tokens_per_second": total / max(seconds, 1e-9),
        "estimated_buffer_payload_bytes": (
            plan.config.packing_buffer_size
            + plan.batch_size * plan.config.prefetch_batches
        )
        * plan.max_seq_length
        * 5
        * 8,
        "memory_estimate_note": "Integer payload estimate only; Python objects, tokenizer and source-reader memory add overhead",
        "estimated_useful_training_tokens_per_second": useful
        / max(1, len(lengths))
        * plan.batch_size
        / step_latency_seconds
        if step_latency_seconds and lengths
        else None,
        "training_throughput_note": "Unavailable without a measured matching engine step latency; CPU preprocessing speed is separate",
        "examples": examples,
        "engine_qualification": "CPU_ONLY; not hardware execution evidence",
    }


def measure_batches(plan, *, max_batches=100):
    batches = useful = physical = supervised = 0
    with plan.batches() as source:
        for batch in itertools.islice(source, max_batches):
            batches += 1
            useful += sum(sum(row) for row in batch.attention_mask)
            physical += sum(len(row) for row in batch.input_ids)
            supervised += sum(sum(x != -100 for x in row[1:]) for row in batch.labels)
    return {
        "scope": "bounded actual CPU batches",
        "batches": batches,
        "useful_tokens": useful,
        "physical_tokens": physical,
        "supervised_tokens": supervised,
        "packing_padding_efficiency": useful / max(1, physical),
    }


def split_leakage(datasets, *, group_by=None, max_records=10000):
    from .sources import load_dataset, field_value

    seen, overlaps = {}, []
    for name, dataset in datasets.items():
        for index, row in enumerate(
            itertools.islice(load_dataset(dataset), max_records)
        ):
            key = identity(
                field_value(row, group_by)
                if group_by
                else {k: v for k, v in row.items() if not k.startswith("_")}
            )
            previous = seen.get(key)
            if previous is not None and previous != name and len(overlaps) < 100:
                overlaps.append(
                    {
                        "first_split": previous,
                        "second_split": name,
                        "record": index,
                        "identity": key,
                    }
                )
            seen[key] = name
    return {
        "scope": f"at most {max_records} rows per split",
        "overlap_examples": overlaps,
        "leakage_detected": bool(overlaps),
    }
