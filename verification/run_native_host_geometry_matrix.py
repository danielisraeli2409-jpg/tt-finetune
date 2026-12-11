"""Exercise the real Source-free request preparation and route selectors on HOST."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

from native_engine.direct_fit import direct_request
from native_engine.layerwise import prepare_original_layerwise
from native_engine.request import RequestContext, TrainingRequest, _select_prepared_route, prepare_context_data


# Accepted local checkpoints with distinct topology and position limits.
# This is coverage input. The production selectors never consult this list.
CHECKPOINTS = {
    "BASE-01": 16384, "BASE-02": 4096, "BASE-03": 2048, "BASE-04": 1024,
    "BASE-05": 4096, "BASE-06": 2048, "BASE-07": 2048, "BASE-08": 16384,
    "BASE-10": 2048, "BASE-11": 2048, "BASE-20": 4096, "BASE-32": 2048,
    "BASE-33": 2048, "BASE-36": 4096, "BASE-37": 8192, "BASE-48": 2048,
}
RANKS = (8, 17, 31, 64, 127, 197, 256, 512)
BATCHES = (1, 2, 3, 4, 5, 8, 16, 32)
PADDING = (32, 1, 64, 96)
HORIZONS = (5, 2, 24, 1, 3, 5, 25, 5)


def verified_request(row):
    authority = row["original_request"]
    path = Path(authority["path"])
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != authority["sha256"]:
            raise ValueError(f"Original request changed for {row['case']}")
    return json.loads(path.read_bytes())


def tokenizer_setup(directory):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    vocabulary = {"[UNK]": 0, "[PAD]": 1, "token": 2, "other": 3}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                            pad_token="[PAD]").save_pretrained(directory)


def geometry_cases(ceiling, ordinal):
    # Multiple boundary values per checkpoint with a deterministic rotation
    # through B, R, collation multiples and remaining horizon.
    lengths = (128, 129, 257, 513, min(1057, ceiling - 1),
               ceiling // 2 + 1, ceiling - 1, ceiling)
    for rank_index, rank in enumerate(RANKS):
        for layout in range(4):
            batch = BATCHES[(rank_index + layout + ordinal) % len(BATCHES)]
            sequence = lengths[(rank_index + 2 * layout + ordinal) % len(lengths)]
            if sequence > 4096:
                batch = 1 + (batch - 1) % 4
            multiple = PADDING[(layout + rank_index) % len(PADDING)]
            if ((sequence + multiple - 1) // multiple * multiple + 31) // 32 * 32 > ceiling:
                multiple = 32
            yield dict(R=rank, B=batch, S=sequence, layout=layout, multiple=multiple,
                       updates=HORIZONS[(rank_index + layout) % len(HORIZONS)])


def probes_for(row, model, tokenizer, geometry, workspace):
    sequence, batch, layout = (geometry[key] for key in ("S", "B", "layout"))
    data = dict(format="pretokenized", packing=False, append_eos_token=False,
                tokenization_workers=0, dataloader_workers=0, drop_last=layout != 3,
                padding="fixed" if layout < 2 else "dynamic", pad_to_multiple_of=geometry["multiple"])
    lengths = [sequence] * batch
    if layout == 1:
        lengths = [sequence - 13] * batch
    elif layout >= 2:
        second_batch = batch if layout == 2 else max(1, batch - 1)
        lengths += [max(128, sequence - 47)] * second_batch
    rows = [{"input_ids": [2 + index % 2] * length} for index, length in enumerate(lengths)]
    return RequestContext(TrainingRequest(model=model, revision=row["revision"],
        tokenizer=str(tokenizer), train_dataset=rows, data_config=data,
        args=dict(output_dir=str(workspace/"output"), compile_cache_dir=str(workspace/"cache"),
                  max_steps=geometry["updates"], max_seq_length=sequence,
                  per_device_train_batch_size=batch, auto_smoke=False),
        adapter_config={"r": geometry["R"], "lora_alpha": geometry["R"],
                        "target_modules": ["all-linear"]}))


def observe_routes(context, plan):
    events = []
    tracked = {prepare_original_layerwise.__code__, direct_request.__code__}

    def trace(frame, event, value):
        if event == "return" and frame.f_code in tracked:
            events.append(dict(function=frame.f_code.co_name, line=frame.f_lineno,
                               returned_candidate=value is not None))

    sys.setprofile(trace)
    try:
        layerwise, direct = _select_prepared_route(
            context, plan, resume=False, allow_terminal_evaluation=True)
        if layerwise is not None:
            return dict(status="LAYERWISE_CANDIDATE", physical_sequences=layerwise._layerwise_physical_sequences,
                        loss=layerwise._layerwise_loss, selection_events=events)
        if direct is None:
            return dict(status="UNREPRESENTED_AT_EARLY_SELECTION", selection_events=events)
        _, _, geometry, revision, descriptor, loss, logits, _ = direct
        return dict(status="DIRECT_CANDIDATE", compiled_geometry=geometry, revision=revision,
                    architecture=descriptor.semantic_fingerprint, bounded_loss=loss,
                    plain_batched_logits=logits, selection_events=events)
    finally:
        sys.setprofile(None)


def run(ledger, weights, output):
    if Path("/dev/tenstorrent").exists():
        raise RuntimeError("Hide accelerator endpoints for the HOST geometry matrix")
    output.mkdir()
    tokenizer = output/"fixture-tokenizer"
    tokenizer_setup(tokenizer)
    rows = {row["case"]: row for row in ledger["rows"]}
    snapshots = {row["case"]: row for row in weights["rows"]}
    results = Counter()
    with (output/"ROUTES.jsonl").open("x", buffering=1) as log:
        for index, (case, ceiling) in enumerate(CHECKPOINTS.items()):
            row, snapshot = rows[case], snapshots[case]
            if (snapshot["checkpoint"], snapshot["revision"]) != (row["checkpoint"], row["revision"]):
                raise ValueError(f"Wrong local checkpoint for {case}")
            original = verified_request(row)["model"]
            model = dict(original) if isinstance(original, dict) else {}
            model["name_or_path"] = snapshot["snapshot"]
            for geometry in geometry_cases(ceiling, index):
                now = monotonic()
                stage = "request"
                try:
                    context = probes_for(row, model, tokenizer, geometry, output)
                    stage = "prepared_input"
                    plan = prepare_context_data(context)
                    stage = "route"
                    facts = dict(input_requirements=context.data_config._native_input_requirements,
                                 physical_geometries=context.data_config._native_physical_geometries)
                    facts.update(observe_routes(context, plan))
                except Exception as error:
                    facts = dict(status=f"ERROR_{stage.upper()}",
                                 error_type=type(error).__name__, error=str(error))
                results[facts["status"]] += 1
                print(json.dumps(dict(checkpoint=row["checkpoint"], case=case, geometry=geometry,
                                      seconds=monotonic()-now, **facts), default=str), file=log)
            print(case, dict(results), flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    summary = dict(commit=commit, scope="production prepared input and first route selection only",
                   requested=sum(results.values()), outcomes=results, compiler_invocations=0,
                   device_updates=0, independent_numerical_acceptance=0)
    if summary["requested"] != 512:
        raise RuntimeError("Incomplete HOST geometry matrix")
    with (output/"SUMMARY.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    run(json.loads(options.ledger.read_bytes()), json.loads(options.weights.read_bytes()), options.output)
