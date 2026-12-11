# Unified data pipeline

SFTTrainer, DataConfig.prepare, trainer.prepare_data and
`tt_finetune.data.prepare_data` reuse one CPU preparation owner. Normal training
prepares inputs automatically and translates supported IDs/labels to the
existing worker. The full public DataConfig remains available.

DataConfig owns schema, templates, tokenization, masks, sequence length,
padding/packing/bucketing, workers/prefetch and tails. TrainingArguments owns
physical batch, accumulation, epochs, optimizer and training lifecycle. Explicit
conflicts raise rather than silently change the request.

CPU packing is conservative by default. packing=True resolves to the existing
bounded best-fit owner. Isolated example boundaries require qualified
block-causal masks/positions; they are never silently flattened. Actual worker
physical geometry and numerical acceptance remain independent evidence.

CPU cursor state records source/tokenizer/template/config/code identities,
epoch, consumer batch position and prefix hash. Exact replay verifies the next
batch. Worker optimizer/checkpoint resume is distinct and rejects a changed data
contract, including historical raw-worker versus newly prepared inputs.

trainer.data_plan() and trainer.preview() need no Blackhole. Diagnostic CPU
throughput is not accelerator training speed. See [all options and functions](PUBLIC_API_REFERENCE.md),
[the text guide](TEXT_DATA.md), [epochs/evaluation](EVALUATION_AND_EPOCHS.md) and
[the compatibility audit](PUBLIC_API_AUDIT.md).
