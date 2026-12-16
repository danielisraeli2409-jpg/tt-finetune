# TT-Finetune on Blackhole

Use the acceptance record in the release bundle for the installed version's
verified models, configurations and execution strategies.

The recommended API is **FastTTModel + SFTTrainer + TrainingArguments +
DataConfig + LoRAConfig/AdapterConfig**. `TTTrainer` remains an identity alias.
`FastLanguageModel` retains its tuple-returning compatibility contract. Use
`tt_finetune.data` for all standalone text-data tools.

- [Every public option and function](docs/PUBLIC_API_REFERENCE.md)
- [Installation and runtime requirements](docs/INSTALL.md)
- [Audit and compatibility matrix](docs/PUBLIC_API_AUDIT.md)

`tt-finetune` provides a Hugging Face/PEFT-style API for parameter-efficient
BF16 training on one Tenstorrent Blackhole P150a per run. Ordinary trainer
requests use the Source-free Native engine to prepare and select Full Resident,
Bounded Resident or Layerwise execution. [Project documentation](https://tt-finetune.is-a.dev/)

## Quick start

```python
from tt_finetune import FastTTModel, LoRAConfig, SFTTrainer, TrainingArguments

model = FastTTModel.from_pretrained(
    "Qwen/Qwen2.5-0.5B",
    revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
    max_seq_length=128,
)
trainer = SFTTrainer(
    model=model,
    train_dataset=[
        {"prompt": "Name a primary color.", "response": "Blue."},
        {"prompt": "What is 2 + 2?", "response": "4"},
    ],
    adapter_config=LoRAConfig(r=8, lora_alpha=16),
    args=TrainingArguments(
        output_dir="./qwen-lora-run",
        max_steps=5,
        per_device_train_batch_size=1,
        learning_rate=2e-4,
    ),
)
trainer.train()
trainer.save_pretrained("./qwen-adapter")
```

`FastLanguageModel` provides the tuple-returning compatibility interface.
The trainer accepts the documented adapter configurations. Execution depends
on the model and the selected strategy's numerical contract.

Before compiling a new geometry, query the public static planner:

```python
support = SFTTrainer.supports(
    model="Qwen/Qwen2.5-0.5B",
    rank=16,
    batch_size=1,
    sequence_length=2048,
)
print(support.to_dict())
```

The result includes canonical semantics, selected targets and execution path,
memory admission, estimated bytes, and an actionable rejection reason. Its
`evidence` field distinguishes a static prediction from silicon qualification.

Continue training a standard PEFT adapter directly:

```python
model = FastTTModel.from_pretrained(
    "Qwen/Qwen2.5-0.5B",
    adapter_path="./qwen-adapter",
    max_seq_length=128,
)
trainer = SFTTrainer(model=model, dataset=dataset, max_steps=500)
trainer.train()
```

## Unified data and lifecycle settings

```python
from tt_finetune import DataConfig, TrainingArguments

trainer = SFTTrainer(
    model=model,
    train_dataset="train.jsonl",
    eval_dataset="validation.jsonl",
    adapter_config=LoRAConfig(r=32, lora_alpha=32, use_rslora=True),
    data_config=DataConfig(loss="assistant", assistant_turns="all",
                           max_seq_length=128, drop_last=False),
    args=TrainingArguments(output_dir="./run", num_train_epochs=3,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        eval_strategy="steps", eval_steps=100, logging_steps=10,
        save_strategy="steps", save_steps=100, save_optimizer_state=True),
)
print(trainer.data_plan(max_records=100))  # CPU only
print(trainer.preview(max_samples=1))
trainer.train()
print(trainer.execution_report())         # actual worker evidence
```

Normal training automatically uses the same preparation owner as
`trainer.prepare_data()` and `DataConfig.prepare(...)`. `max_steps` overrides
epochs. `eval_strategy="epoch"` evaluates after each dataset pass; `none` (or
legacy `no`) disables all evaluation. Unknown settings and explicit conflicts
raise. Data/config/tokenizer identities and existing checkpoint guards remain
active. A new prepared contract must not be silently used to resume a
historical raw-worker contract.

```python
from tt_finetune import data

source = data.load_dataset("train.jsonl").shuffle(seed=3407, buffer_size=256)
plan = DataConfig(loss="assistant", max_seq_length=128).prepare(
    source, model.get_tokenizer())
print(plan.inspect(max_records=100))
trainer.save_config("training.yaml")
restored = SFTTrainer.from_yaml("training.yaml")
```

`tt-finetune train training.yaml --dry-run --limit 100` uses the same public
parser and CPU pipeline. Actual `train`, `compile`, `preflight` and `doctor
--smoke` require the appropriate qualified runtime. CPU packing/positions,
short-batch handling and indefinite streaming must not be mistaken for new
hardware support; unsupported engine consumption raises explicitly.

## Install

Install from the complete coordinated wheelhouse in a clean CPython 3.12
environment. The [installation guide](docs/INSTALL.md) has the exact command
and host requirements. The ordinary training path uses packaged resources and
can be run outside a development checkout.

## Datasets

For held-out loss during training and full dataset passes, see
[Evaluation and epochs](docs/EVALUATION_AND_EPOCHS.md). The public controls are
`eval_dataset`, `num_train_epochs`, `eval_strategy` and `eval_steps`.

Pass an in-memory sequence or Hugging Face `Dataset`, a Hub dataset ID, or a
local `.json`, `.jsonl`, `.ndjson`, or text file. The common schemas are
inferred:

- `{"messages": [...]}`
- `{"prompt": "...", "response": "..."}`
- `{"text": "..."}`

Use `DataConfig` for custom field names, deterministic truncation, EOS handling,
sequence packing, length buckets, CPU tokenization workers, and bounded
prefetch. The default `"auto"` policy packs plain causal text only when EOS
separators make that semantic safe; it does not concatenate independent chat
or completion records. The worker creates token IDs, attention masks, minimal
tile-aligned padding, and model-specific positional behavior; users do not
create TT tensors.

`trainer.data_plan()` inspects the source distribution, deterministic epoch
order, packing/padding efficiency, worker pipeline, projected memory, and a
bounded B/S/gradient-accumulation candidate portfolio without initializing the
device. Analytical candidates are clearly marked unmeasured until the
full-step profiler qualifies them.

## Checkpoint and resume

```python
from tt_finetune import TrainingArguments

args = TrainingArguments(
    output_dir="./run",
    max_steps=100,
    save_strategy="steps",
    save_steps=10,
    save_optimizer_state=True,
)
trainer = SFTTrainer(model=model, dataset=dataset, args=args)
trainer.train(resume_from_checkpoint=True)
# Or pass the path to the selected trusted Native .pth checkpoint.
```

Checkpoints contain adapter weights, AdamW state, global/micro step, epoch, the
deterministic batch offset, and the exact tokenization/packing/bucketing
contract. Prefetched batches are pure transformations and are reconstructed
from the same epoch plan on resume. A mismatched dataset contract fails with an
actionable error instead of silently continuing on different examples.
`save_pretrained` produces a normal PEFT adapter directory for standard reload.

## Compilation

The first static geometry compiles before steady-state training. User metrics
separate compile estimate from step time and record a stable cache identity.
Lower-level build artifacts can be reused, but PJRT executable deserialization
is not implemented, so a fresh process may still compile. The trainer never
reuses model/optimizer state across isolated processes merely to avoid compile.

For repeated notebook jobs, set `runtime_mode="persistent"` in
`TrainingArguments`. A long-lived local worker may retain compatible compiled
executables, but each job receives fresh model, optimizer, RNG, dropout, and
dataset state. A full service restart still cannot deserialize a complete PJRT
executable; that limitation is reported explicitly rather than hidden.

## Memory modes

`memory_mode="auto"` is the normal default and preserves BF16 base weights.
The planner selects compatible memory and execution policies without changing
the requested precision. Full-model FP32 and BFP4/BFP8 weight modes are excluded
from this version. Internal FP32 adapters, gradients, reductions and optimizer
arithmetic retain their qualified precision.

Use `SFTTrainer.supports(...)` before compilation to inspect compatibility and
estimated memory. An estimate is diagnostic; actual device allocations determine
whether a production training configuration fits.

## Adapter methods

The shared public adapter contract supports:

- LoRA and rsLoRA scaling;
- LoRA+ A/B learning-rate groups;
- DoRA magnitude/direction training;
- IA3 K/V and feed-forward scaling;
- canonical attention, MLP, Q/V, arbitrary-role, and layer targeting;
- independent named adapter load, selection, training, save, inspection, and
  inference merge where standard PEFT supports it.

Prefix/prompt tuning and data-dependent simultaneous adapter routing fail
closed because they change the resident attention or graph-state ABI. They are
not approximated by checkpoint-specific wrappers.

See the [installation guide](docs/INSTALL.md), [supported
configurations](docs/SUPPORTED.md), [known limitations](docs/LIMITATIONS.md),
[historical benchmarks](docs/BENCHMARKS.md), and [public API reference](docs/PUBLIC_API_REFERENCE.md).
The release bundle includes a runnable training, YAML, resume and export
example.

## CPU text preparation

`DataConfig`, `load_dataset`, and `prepare_data` provide lazy text/conversation
loading, tokenizer-first templates, precise loss masks, bounded packing, dataset
recipes, document extraction and deterministic CPU batch resume. No Blackhole or
model weights are needed. See [Text data](docs/TEXT_DATA.md) for Python/CLI examples,
optional dependencies, compatibility and explicit engine-integration boundaries.

### Training progress and troubleshooting

Ordinary training starts without discarded smoke updates. To request a separate
diagnostic, call `trainer.smoke(steps=2)` or set `auto_smoke=True` in
`TrainingArguments`. The independent `tt-finetune doctor --smoke` check and
the required device and memory checks remain available.

The header shows the requested training configuration. When the binding or
worker reports resolved adapter modules, their names replace selectors such
as `all-linear`. The dataset line shows the source count when known, including
plain local JSONL files up to 32 MiB. Larger files show their filename.
The display never reads ahead on a stream. A source example, a packed sequence
and an optimizer update can each represent different amounts of data.
`max_steps` overrides the epoch count.

The live table shows up to five recent reported updates. `logging_steps`
controls the reporting interval. Device execution can publish several completed
updates together. An enabled evaluation schedule adds an **Eval loss** column.
Held-out losses appear only at the corresponding optimizer steps. A dash
means the measurement was unavailable for that update. Narrow terminals
collapse columns and keep a compact progress summary.
Step time follows the selected executor's timing scope. ETA uses recent reported
step times and excludes future evaluation, checkpoint and export overhead.
When present, peak DRAM is the measured recording allocator peak across banks
relative to its allocatable capacity. Setup uses the first device publication
boundary. Total time includes preparation and export.

Progress goes to stderr. Redirect it to keep all reported updates without
cursor controls. A late evaluation appears on its own line in redirected
logs. Use `NO_COLOR=1` to disable color or `verbose=True` for detailed logs.
The CLI keeps the result on stdout. Run `tt-finetune --debug train training.yaml`
to see the full traceback. Python callers retain the original exception and can
inspect `trainer.execution_report()` after an error.
