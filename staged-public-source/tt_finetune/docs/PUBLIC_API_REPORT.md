# tt-finetune — detailed public API implementation report

Workspace: `/home/danielisraeli/model_zoo/tt-finetune-next`. This is an isolated
CPU-tested local development build. No official release or new hardware
acceptance is asserted.

## Main interface

| Component | Responsibility |
|---|---|
| `FastTTModel` | Lazy exact checkpoint identity, saved tokenizer binding, immutable model/adapter plans |
| `SFTTrainer` | Single SFT coordinator, automatic adapters, shared preparation, execution delegation, epochs/eval/checkpoints/progress, save/resume/export |
| `TrainingArguments` | Lifecycle, physical batch/accumulation, AdamW/scheduler/clipping, eval/checkpoints/logging and execution preferences |
| `DataConfig` | Schemas, templates, tokenization, masks, context, packing/bucketing/padding, workers/prefetch, tails and deterministic preparation |
| `LoRAConfig` / `AdapterConfig` / `IA3Config` | Existing adapter topology, scaling, targeting, layer selection and supported variants |
| `tt_finetune.data` | Complete standalone CPU text toolkit, using the existing implementations |

`TTTrainer is SFTTrainer`. The old model tuple loader is a thin adapter.
Historical text helper names remain aliases. Explicit legacy shorthand is
validated and warns where applicable.

## Every public option and operation

The complete reference is
[`tt_finetune/docs/PUBLIC_API_REFERENCE.md`](PUBLIC_API_REFERENCE.md).
It catalogs **153 configuration fields, 145 public functions/methods and all
59 template names/aliases**, plus older foundation/stage/result schemas.
It gives signatures, real defaults, valid values, purpose, interactions and
CPU/device boundaries. The generator rejects missing field descriptions.

Regenerate with `tools/build_public_api_reference.py`. The machine-readable
inventory is `.baseline/PUBLIC_API_REFERENCE_INDEX.json`.

## What the library can do

1. **Models and adapters.** Bind exact model/tokenizer identities without full
   weight loading or device access. Add, name, select, inspect, load and save
   LoRA, rsLoRA, DoRA and IA3 configurations. Preserve standard PEFT export and
   optional HOST inference merge.
2. **Automatic SFT preparation.** Supply data and call `train()`. The same
   preparation owner is available through `prepare_data`, `data_plan` and
   `preview`; users do not build device tensors.
3. **Real ingestion.** Hub/Datasets, JSON/JSONL/NDJSON, CSV/TSV,
   Parquet/Arrow, text/Markdown, compressed/sharded/directories, Python sources,
   optional pandas/Polars and custom readers. CPU streaming stays bounded.
4. **Rich text schemas.** Raw text, Alpaca, ShareGPT, messages, multi-turn chat,
   prompt/completion, structured outputs, tools, reasoning/final channels and
   explicit IDs/labels preserve provenance and original data.
5. **Templates and masks.** Model-native, named and custom Jinja templates;
   system/tool/channel rendering; EOS/EOT handling; causal/completion/assistant/
   final-assistant loss; role/thinking/custom-token exclusions. Explicit labels
   are authoritative; -100 ignores targets and causal shifting occurs once.
6. **Sequence planning.** Bounded best-fit/split/wrapped packing, explicit
   boundaries, truncation/sliding windows, dynamic/fixed/tile padding, positions,
   accumulation-aware microbatches, tokenizer workers and bounded prefetch.
7. **Dataset operations.** Concatenate/interleave/weight, map/filter/select/
   rename, seeded shuffle/sampling, reservoir subsets, deduplication,
   document-aware splits and leakage checks.
8. **Epochs and updates.** Packing-aware optimizer-step totals, deterministic
   epochs and exact partial-epoch offsets. max_steps overrides epochs. Tails
   remain unless explicitly dropped; incompatible fixed-B owners reject them.
9. **Evaluation during training.** Held-out data, steps/epoch boundaries,
   optional initial/final evaluation, target-weighted loss, paired progress,
   separate eval duration and deduplicated same-state final evaluation.
10. **Save and resume.** Worker optimizer/checkpoint state remains separate
    from PEFT export. Canonical YAML preserves data/config/tokenizer/adapter
    identities. CPU cursors exactly replay the next batch with prefix checking;
    changed contracts fail safely.
11. **Inspection.** Schema/role errors, rendered/token/mask previews, lengths,
    truncation, supervision counts, padding/packing efficiency, composition,
    duplicates/leakage bounds and CPU estimates. No training speed is invented
    from preprocessing throughput.
12. **Documents and synthetic text.** Optional CPU extraction/cleaning/chunks
    from text, HTML, PDF, DOCX and tables; recipes and exports. Optional callback/
    HTTPS text generation has schema validation, bounds, retries/rate limits,
    deduplication and attribution. Normal preparation is offline; no external
    generation provider was invoked in acceptance.

## Runnable examples

- `examples/quickstart.py`: primary SFT workflow.
- `examples/unified_api.py`: advanced configuration, formats/templates/masks,
  previews, mixing, streaming, packing, CPU resume, adapters and documents.
- `examples/text_data/cookbook.py`: Alpaca, ShareGPT, Hub, prompt/completion,
  all/last assistant, named/custom templates, tools/thinking, mixtures and
  recipes.
- `examples/text_data/evaluation_epochs.py`: full dataset passes and held-out loss.
- `examples/resume_training.py`: optimizer/data-position checkpoint continuation.
- `examples/adapter_export.py`: standard PEFT save/inspect/load.
- `examples/compile_and_train.py`: explicit expert compile/profile API.

Training examples use `main()` guards; importing them starts no job. CPU
examples use real frozen tokenizer assets in tests. Training examples still
require engine qualification on the intended runtime and hardware.

## Audit and preserved work

[`PUBLIC_API_AUDIT.md`](PUBLIC_API_AUDIT.md) records each confirmed duplication,
conflict, precedence decision, deprecation and hardware dependency. Unknown
configuration values and duplicate YAML keys now fail instead of disappearing.

Pre-change source and wheel are in `.baseline/public-api-before/`. Numerical
kernels, runtime binaries, canonical source, active jobs and historical evidence
were preserved. Prepared processing identities intentionally change with code.
Historical raw-worker defaults/checkpoints must retain their original contract;
they cannot silently become a new prepared run.

## Acceptance and wheel

**340 CPU tests passed**: 80 public-API checks plus the existing 260 selected
CPU/compatibility checks. The unchanged numerical/runtime implementation was
verified against 1,018 protected packaged files from the pre-API wheel.

Real Router data was checked read-only through SFTTrainer: all 2,000 training
and 280 held-out records, 58,765/8,272 supervised targets, unchanged source
hashes and exact next-ten-batch CPU replay. No backend was initialized.

Final evidence: `.baseline/PUBLIC_API_ACCEPTANCE.json`,
`.baseline/PUBLIC_API_TESTS.log`, `.baseline/PUBLIC_API_WHEEL.json` and
`.baseline/PUBLIC_API_INSTALLED.json`. These bind test counts, source identities,
wheel hashes and outside-checkout installation checks.

Local wheel:
`/home/danielisraeli/model_zoo/tt-finetune-next/dist/tt_finetune-0.2.1-cp312-cp312-linux_x86_64.whl`.
Version 0.2.1 is retained; this is a local next-version test artifact. Its current
SHA-256, not merely the filename, identifies the build.

Pending engine dependencies are explicit: current-engine prepared-input
qualification, periodic inference/continuation, fixed-B tails, isolated packing/
positions, indefinite worker streaming and live CPU-cursor/checkpoint
integration. CPU tests do not establish silicon, strict numerical, physical
memory or full training-lifecycle acceptance.
