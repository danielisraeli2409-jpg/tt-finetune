"""Prepare synthetic chat geometry fixtures; never training-quality evidence.

Use the real dataset tokenizer and collator, without truncation or packing.
This prepares inputs only: it does not execute or qualify a native kernel.
"""
import argparse
import hashlib
import json
from pathlib import Path


def fit_chat(tokenize, sequence, *, ignored_index=-100):
    if isinstance(sequence, bool) or sequence < 32 or sequence % 32:
        raise ValueError("sequence must be a positive tiled length")
    def row(count):
        return {"messages": [
            {"role": "user", "content": "Repeat the calibration record."},
            {"role": "assistant", "content": "Calibration record:" + " stable" * count + "."},
        ]}
    # Bounded search over ordinary words, not manually manufactured token IDs.
    # A final explicit geometry check rejects tokenizers with unsuitable jumps.
    lower, upper, best = 0, sequence * 4, None
    while lower <= upper:
        count = (lower + upper) // 2
        value = row(count)
        encoded = tokenize(value)
        length = len(encoded["input_ids"])
        if length <= sequence:
            best = value, encoded
            lower = count + 1
        else:
            upper = count - 1
    if best is None or not sequence - 32 < len(best[1]["input_ids"]) <= sequence:
        raise ValueError("tokenizer cannot produce the requested final-tile geometry")
    if not any(label != ignored_index for label in best[1]["labels"][1:]):
        raise ValueError("fixture has no supervised next-token targets")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sequences", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from blacksmith.experiments.torch.qwen.configs import TrainingConfig
    from blacksmith.datasets.torch.jsonl_causal.jsonl_causal_dataset import JSONLCausalDataset
    sequences = sorted(set(args.sequences))
    ceiling = max(4096, max(sequences))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = TrainingConfig(model_name=args.model, max_length=ceiling, batch_size=1,
        dataset_format="chat", assistant_only_loss=True, dataset_truncation=False,
        dataset_packing=False, dataset_sequence_bucketing=True,
        dataset_sequence_buckets=sorted(set([*sequences, ceiling])),
        dataset_tokenization_workers=1, dataset_dataloader_workers=0, seed=3407)
    encoder = object.__new__(JSONLCausalDataset)
    encoder.config, encoder.tokenizer = config, tokenizer
    prepared = [(s, *fit_chat(encoder._tokenize_row, s, ignored_index=config.ignored_index))
                for s in sequences]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(scope="synthetic_input_geometry_only", silicon_qualified=False,
                  model=args.model, context_ceiling=ceiling, fixtures=[])
    for sequence, row, encoded in prepared:
        path = args.output / f"chat_s{sequence}.jsonl"
        path.write_text(json.dumps(row) + "\n")
        config.train_file = str(path)
        dataset = JSONLCausalDataset(config)
        batch = next(iter(dataset.get_dataloader_for_epoch(0)))
        physical_shape = list(batch["input_ids"].shape)
        if physical_shape != [1, sequence]:
            raise AssertionError(f"public collator selected {physical_shape}, expected [1, {sequence}]")
        report["fixtures"].append(dict(path=str(path.resolve()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            useful_tokens=len(encoded["input_ids"]), physical_tokens=sequence,
            supervised_tokens=sum(v != config.ignored_index for v in encoded["labels"][1:]),
            worker_input_shape=physical_shape))
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
