# Evaluation during training and dataset epochs

Pass separate training and validation datasets to the existing public trainer:

```python
from tt_finetune import FastTTModel, SFTTrainer, TrainingArguments

model = FastTTModel.from_pretrained("Qwen/Qwen2.5-0.5B", max_seq_length=128)
trainer = SFTTrainer(
    model=model,
    train_dataset=train_data,
    eval_dataset=held_out_data,
    args=TrainingArguments(
        output_dir="./training-output",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        eval_strategy="steps",
        eval_steps=100,
        logging_steps=10,
    ),
)
trainer.train()
```

`train_data` and `held_out_data` use the same supported public dataset formats.
They must be supplied by the user; the trainer does not evaluate on the training
data automatically. Use a held-out split, with source/document-aware splitting
when needed to prevent leakage.

At evaluation boundaries, plain progress includes both losses:

```text
tt-finetune step 100/750 | epoch 0.40/3 | train_loss 1.2345 | eval_loss 1.3456 | 0.250s | 512.0 tokens/s
```

This is an illustration of formatting, not a measured training result.
Training loss describes the current optimizer window. Evaluation loss is the
mean over supervised next-token targets in the held-out batches, weighted by
their actual target counts. Padding and ignored labels (`-100`) are excluded.
The first label has no causal prediction and is excluded from the count.
Unscheduled lines show `eval_loss --`, rather than presenting an old value as a
fresh measurement. Evaluation time is recorded separately from training-step
time; these progress timings are not clean performance benchmarks.

## Evaluation settings

| Argument | Behavior |
|---|---|
| `eval_strategy="auto"` | Default: periodic steps if an eval dataset is supplied; otherwise disabled |
| `eval_strategy="steps"`, `eval_steps=100` | Evaluate after every 100 completed optimizer updates |
| `eval_strategy="epoch"` | Evaluate at every completed dataset pass |
| `eval_strategy="none"` | Disable all evaluation; legacy `no` aliases it; unused eval data is not loaded |
| `eval_on_start=True` | Evaluate the initial or resumed weights before further updates |
| `eval_on_end=True` | Evaluate the terminal weights; reuse same-step evaluation if already available |
| `max_eval_batches=None` | Evaluate the entire held-out loader; set a positive integer for a bounded subset |

Step intervals count optimizer updates, not gradient-accumulation microbatches.
Explicit `steps` or `epoch` evaluation requires an `eval_dataset`. Initial/final
evaluation is optional and independent of the periodic interval. An empty or
fully masked validation dataset fails clearly. Empty-target batches are counted
and skipped; non-finite evaluation loss fails. Partial evaluation reports its
batch and target count and must not be represented as full validation.

Both existing worker paths use one scheduling policy. Evaluation uses their
existing inference/forward operation, at an optimizer boundary, with gradients
disabled. It does not call backward, clipping, AdamW or the LR scheduler. Module
modes and Python/NumPy/Torch CPU RNG are restored even on error. Training batch
identity and profiler warmup counters are preserved. Native source RNG remains
the responsibility of the existing inference owner; no hardware RNG contract
is newly qualified by these CPU tests.

## Epochs and steps

With `max_steps=None` (default), `num_train_epochs=3` means three complete passes
over the accepted prepared training data. Positive whole epoch counts are
supported; whole-valued Transformers floats such as `3.0` are accepted.
Malformed, overlength or unsupervised records rejected by data preparation are
reported separately, rather than counted as successfully trained examples.

For unbucketed, unpacked data:

```text
microbatches per epoch = ceil(number of records / physical batch size)
optimizer updates per epoch = ceil(microbatches / gradient accumulation)
```

The actual worker loader is authoritative after packing and bucketing. Seeded
packing can produce different batch counts per epoch; the LR/step plan counts
each epoch's real geometry without storing future tokenized copies. The last
short accumulation window uses the existing normalization by its actual number
of microbatches. This change does not alter optimizer or reduction mathematics.

`DataConfig(drop_last=False)` is the canonical public tail policy (False is the effective default). The historical `dataloader_drop_last` training flag remains a validated compatibility alias.
Explicit `True` retains the old training behavior and reports discarded rows.
Validation always keeps its final partial batch. A fixed-physical-B Native
owner that cannot consume a short batch rejects the geometry explicitly. No
dummy examples, duplicated data, hidden fallback or silent dropping are added.
Use B1, compatible bucket/sample counts, or a qualified variable-batch owner to
consume the full data. Arbitrary short-batch Native support is not implied.

An explicit positive `max_steps` takes precedence over the epoch count and may
repeat the dataset. Fractional epoch progress is shown. A partial-epoch stop
preserves the actual epoch and next-batch offset for exact continuation.

The existing checkpoint format and data-plan hash version are unchanged.
Historical internal configs default to `dataloader_drop_last=True`, preserving
their source contract. Public configs explicitly write the new policy. Changing
it changes the data-contract hash and old checkpoints must not be silently
resumed under a different policy. To continue an old run, set the original
policy explicitly. Evaluation events, target counts, timing and paired train
loss are stored in `training_metrics.json`, alongside legacy validation fields.

## CPU inspection

```python
from tt_finetune import EpochSchedule
plan = EpochSchedule.build(
    1000, batch_size=2, gradient_accumulation_steps=4, num_train_epochs=3
)
print(plan.total_optimizer_steps)  # 375
```

This lightweight helper estimates unbucketed/unpacked arithmetic without
importing Torch or opening a device. Packing/bucketing plans and actual worker
batch counts take precedence.

## Qualification scope

Implemented in the isolated next-version fork, with CPU tests for scheduling,
loss aggregation, mode/RNG preservation, public manifest-to-worker settings,
real tokenizer/loader tails, packing counts, output and exact batch-position
resume. No Blackhole training or new numerical/physical acceptance was performed
here. Existing qualified inference capabilities are still required. Hardware
integration of periodic evaluation and newly kept short batches remains pending
in the engine qualification conversation.
