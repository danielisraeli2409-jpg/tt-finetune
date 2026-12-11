"""Seeded diverse synthetic chat for numerical longevity, NOT model quality.

Uses the actual public tokenizer/collator. No manually assigned token IDs,
truncation, packing, downloads, model copies, or silicon execution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random


WORDS = ("amber birch cedar delta ember field glass harbor iris jade kite lemon maple north "
         "olive pearl quartz river stone thyme umber valley willow xenia yellow zinc "
         "anchor bridge circle dawn echo forest garden hill island jewel key lake meadow "
         "night ocean pine quiet rain silver trail unit violet wave yard zebra").split()


def fit_record(tokenize, sequence, *, seed, index, answer_words=128, ignored_index=-100):
    if isinstance(sequence,bool) or sequence < 32 or sequence % 32:
        raise ValueError("sequence must be a positive tiled length")
    if answer_words < 1 or index < 0:
        raise ValueError("positive answer size and nonnegative index required")
    rng = random.Random(f"streamed-diverse-v1:{seed}:{index}")
    answer = "Record " + str(index) + ": " + " ".join(rng.choice(WORDS) for _ in range(answer_words)) + "."
    def row(count):
        return {"messages":[
            {"role":"user","content":f"Synthetic calibration record {index}. Context:" + " stable"*count +
             "\nProvide the calibration response."},
            {"role":"assistant","content":answer}]}
    lower, upper, best = 0, sequence*4, None
    while lower <= upper:
        count = (lower+upper)//2
        value = row(count)
        encoded = tokenize(value)
        if len(encoded["input_ids"]) <= sequence:
            best = value, encoded
            lower = count+1
        else:
            upper = count-1
    if best is None or not sequence-32 < len(best[1]["input_ids"]) <= sequence:
        raise ValueError("tokenizer cannot fit requested final-tile geometry")
    if not any(label != ignored_index for label in best[1]["labels"][1:]):
        raise ValueError("fixture has no supervised next-token targets")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--sequence",type=int,required=True)
    parser.add_argument("--records",type=int,default=64)
    parser.add_argument("--seed",type=int,default=3407)
    parser.add_argument("--answer-words",type=int,default=128)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.records < 2:
        parser.error("diversity fixture requires at least two records")
    from transformers import AutoTokenizer
    from blacksmith.experiments.torch.qwen.configs import TrainingConfig
    from blacksmith.datasets.torch.jsonl_causal.jsonl_causal_dataset import JSONLCausalDataset
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    ceiling = max(4096,args.sequence)
    config = TrainingConfig(model_name=args.model,max_length=ceiling,batch_size=1,
        dataset_format="chat",assistant_only_loss=True,dataset_truncation=False,
        dataset_packing=False,dataset_sequence_bucketing=True,
        dataset_sequence_buckets=sorted(set([args.sequence,ceiling])),
        dataset_tokenization_workers=1,dataset_dataloader_workers=0,seed=3407)
    encoder = object.__new__(JSONLCausalDataset)
    encoder.config,encoder.tokenizer = config,tokenizer
    prepared = [fit_record(encoder._tokenize_row,args.sequence,seed=args.seed,index=index,
                          answer_words=args.answer_words,ignored_index=config.ignored_index)
                for index in range(args.records)]
    args.output.mkdir(parents=True,exist_ok=False)
    path = args.output / f"chat_s{args.sequence}.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row,encoded in prepared))
    config.train_file = str(path)
    dataset = JSONLCausalDataset(config)
    batches = []
    for batch in dataset.get_dataloader_for_epoch(0):
        if list(batch["input_ids"].shape) != [1,args.sequence]:
            raise ValueError("actual collator geometry differs")
        batches.append(dict(shape=list(batch["input_ids"].shape),
            useful_tokens=int(batch["attention_mask"].sum()),
            supervised_tokens=int((batch["labels"][:,1:]!=-100).sum())))
    encoded_hashes = [hashlib.sha256(json.dumps(encoded,sort_keys=True).encode()).hexdigest()
                      for row,encoded in prepared]
    if len(set(encoded_hashes)) != args.records or len(batches) != args.records:
        raise ValueError("record diversity or epoch count differs")
    manifest = dict(scope="synthetic_numerical_geometry_inputs_not_model_quality",silicon_qualified=False,
        model=args.model,tokenizer_commit=tokenizer.init_kwargs.get("_commit_hash"),
        tokenizer_backend_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        generator_version="streamed-diverse-v1",seed=args.seed,data_plan_seed=3407,
        records=args.records,answer_words=args.answer_words,physical_sequence=args.sequence,
        path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        encoded_record_sha256=encoded_hashes,batches=batches,data_pipeline=dataset.pipeline_report())
    (args.output / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({key:manifest[key] for key in ("scope","records","physical_sequence","sha256")},indent=2))


if __name__ == "__main__":
    main()
