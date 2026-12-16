"""Re-evaluate the public data cursor outside training for a relocated raw dataset."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_resident import read, roster_case, sha, verified

def checked_records(dataset, recorded_digest):
    with dataset.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != recorded_digest:
            raise ValueError(f"Dataset bytes changed: {dataset}")
    with dataset.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verified_provenance(provenance, source, original_rows):
    from tt_finetune.text_data.core import identity
    row_number = provenance["record"]
    injected = {"source": str(source), "record": row_number}
    original = dict(original_rows[row_number])
    original.setdefault("_provenance", injected)
    if provenance["source"] != str(source) or provenance["source_record_sha256"] != identity(original):
        raise ValueError(f"Could not verify raw-row provenance: {source}, record {row_number}")
    return {key: value for key, value in provenance.items()
            if key not in ("source", "source_record_sha256")}


CURSOR_FIELDS=("version","epoch","batch_cursor","sample_order_prefix","prefix_sha256","optimizer_step","accumulation_index")


def replay(name, metrics_path, inventory, directory):
    return replay_row(roster_case(name, inventory), metrics_path, directory)


def replay_row(row, metrics_path, directory):
    name = row["case"]
    plan=read(directory/"RUN_PROTOCOL.json")
    stage_pin=verified(plan["input_pins"])
    stage=read(stage_pin)
    public = read(verified(dict(path=str(stage_pin.parent/"REQUEST.json"),sha256=stage["request_sha256"])))
    actual = stage_pin.parent/public["dataset"]
    if public["case"]!=name or public["revision"]!=row["revision"] or public["checkpoint"]!=row["checkpoint"]:
        raise ValueError("Public identity differs from cohort")
    original=verified(row["dataset"])
    if not (sha(actual)==stage["dataset_sha256"]==row["dataset"]["sha256"]):
        raise ValueError("Raw input files differ")
    config=verified(dict(path=str(stage_pin.parent/stage["snapshot"]/"config.json"),**stage["model_files"]["config.json"]))
    cache=next(p for p in config.parents if p.name=="hub")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HOME=str(cache.parent),
                      HF_HUB_CACHE=str(cache),TORCH_DEVICE_BACKEND_AUTOLOAD="0",TOKENIZERS_PARALLELISM="false")
    from tt_finetune import DataConfig, FastTTModel, LoRAConfig, SFTTrainer, TokenizerHandle, TrainingArguments
    from tt_finetune.text_data.core import identity
    name_or_path=public.get("checkpoint",public.get("model"))
    kwargs=public.get("model_options",dict(dtype="bfloat16",max_seq_length=public["args"]["max_seq_length"]))
    data={}
    with TemporaryDirectory(prefix="collated-input-proof-") as tmp:
        for key,path in (("original",original),("staged",actual)):
            model=FastTTModel.from_pretrained(name_or_path,revision=public["revision"],**kwargs)
            tokenizer=public.get("tokenizer")
            if tokenizer:
                fields=dict(tokenizer)
                if fields.pop("staged_local_path",False):
                    fields["name_or_path"]=str(actual.parent/fields["name_or_path"])
                tokenizer=TokenizerHandle(**fields)
            trainer=SFTTrainer(model=model,tokenizer=tokenizer,train_dataset=str(path),
                adapter_config=LoRAConfig(**public["adapter_config"]),data_config=DataConfig(**public["data_config"]),
                args=TrainingArguments(output_dir=str(Path(tmp)/key),**public["args"]))
            prepared=trainer.prepare_data()
            rows=checked_records(path,row["dataset"]["sha256"])
            digests=[]
            states=[]
            with prepared.batches(epoch=0) as cursor:
                for _ in range(public["args"]["max_steps"]):
                    batch=next(cursor).to_dict()
                    batch["provenance"]=[verified_provenance(item,path,rows) for item in batch["provenance"]]
                    digests.append(identity(batch))
                    states.append(cursor.state_dict())
            data[key]=dict(contract=prepared.contract,normalized_hashes=digests,states=states)
    left,right=data["original"],data["staged"]
    differences={k for k in left["contract"].keys()|right["contract"].keys() if left["contract"].get(k)!=right["contract"].get(k)}
    def recorded_cursor(metrics):
        met = read(metrics)
        if met.get("execution", {}).get("mode") == "original_layerwise":
            from compare_reference import inside, load
            checkpoint = inside(Path(metrics).parent, met["checkpoint"])
            return load(checkpoint)["metrics"]["trainer_state"]["prepared_data"]["cursor"]
        return met["prepared_data_state"]["cursor"]
    actual_cursor = recorded_cursor(metrics_path)
    ref_cursor = recorded_cursor(verified(row["original_metrics"]))
    same=left["normalized_hashes"]==right["normalized_hashes"] and differences<={"source"}
    return dict(case=name,metrics_sha256=sha(metrics_path),same_dataset=row["dataset"]["sha256"],
        all_normalized_batches_equal=same,
        exact_runtime_terminal_cursor=all(actual_cursor.get(k)==right["states"][-1].get(k) for k in CURSOR_FIELDS),
        exact_reference_terminal_cursor=all(ref_cursor.get(k)==left["states"][-1].get(k) for k in CURSOR_FIELDS),
        contract_differences=sorted(differences),normalized_batch_hashes=left["normalized_hashes"],
        original_data=str(original),staged_data=str(actual),runtime_cursor=actual_cursor,
        staged_replayed_cursor=right["states"][-1],original_replayed_cursor=left["states"][-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory",type=Path)
    parser.add_argument("trial",type=Path)
    args = parser.parse_args()
    trial = args.trial.resolve(strict=True)
    plan = read(trial/"RUN_PROTOCOL.json")
    metrics = Path(plan["run_directory"])/"training/training_metrics.json"
    result = replay(plan["case"],metrics,args.inventory,trial)
    with (trial/"RELOCATED_CURSOR_COMPARISON.json").open("x") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
    print(result["case"], result["contract_differences"])
    if not all(result[key] is True for key in ("all_normalized_batches_equal",
               "exact_runtime_terminal_cursor","exact_reference_terminal_cursor")):
        raise SystemExit("Relocated cursor differs")
