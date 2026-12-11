# Text data preparation

The text API runs on the CPU. Importing it does not import torch, PJRT, JAX or a device runtime. Preparation is separate from hardware training qualification. No model weights are needed for inspection or tokenization.

```python
from transformers import AutoTokenizer
from tt_finetune import DataConfig
from tt_finetune.data import load_dataset, prepare_data

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
data = load_dataset("examples.jsonl")
plan = prepare_data(data, tokenizer, DataConfig(loss="assistant"),
                    max_seq_length=512, batch_size=2)
print(plan.inspect(max_records=1000))
with plan.batches() as batches:
    batch = next(batches)  # Python lists: IDs, labels, masks, positions, segments
```

`DataConfig(...).prepare(data, tokenizer, ...)` is equivalent. `trainer.prepare_data()` and the default `trainer.data_plan()` use the same CPU implementation. Static execution planning remains available through `trainer.plan()`; the old `data_plan(cpu=False)` is an explicit deprecated engine-specific inspection.

## Sources and optional dependencies

`load_dataset` accepts a local path, directory of sorted recognized shards, a list of file paths, records, a column dictionary, a Hugging Face Dataset/DatasetDict/IterableDataset, pandas/Polars data, or a repeatable reader factory. A string row becomes `{"text": row}`. A path-like object that does not exist raises FileNotFoundError; it is not interpreted as a Hub ID.

```python
from tt_finetune import DatasetSource
hub = load_dataset(DatasetSource("org/dataset", name="config", split="train",
                                 revision="PINNED_COMMIT", streaming=True))
shards = load_dataset(["part-00.jsonl", "part-01.jsonl"])
stream = load_dataset(lambda: my_reader(), source_id="my-reader/data-revision-v1")
```

Hub revisions resolve to dataset commit SHAs. Local fingerprints hash contents, not just modification times or filenames. HF objects retain their supplied fingerprint; custom factories require a caller-maintained data/version identity. A one-shot generator is usable once, but cannot resume. Export it to a bounded artifact or use a repeatable factory before training/resume.

JSONL/NDJSON, CSV/TSV, TXT/Markdown and gzip/bzip2/xz compression use bounded readers. JSON arrays and common `data`/`rows`/split containers use incremental `ijson` (`[data]`). Parquet and Arrow IPC use record batches (`[columnar]`). Text files produce one nonempty line per row; paragraph/document extraction is a separate explicit operation. JSONL has an 8 MiB record limit; DataConfig has a configurable 2M-character record limit. Large documents should be chunked. CSV has Python's field-size safety limit; use a registered reader for unusual dialects/very large fields. Source order is deterministic. Readers never sort or discard records by content.

`register_reader("custom", reader)` adds a reader that yields mappings. Supply `source_id` with its version when loading it. The callback may implement uncommon compression, nested JSON layouts or custom schemas. pandas is already part of the historical distribution; Polars uses `[polars]` and is optional. Existing full-package dependency pins and Python 3.12 support are retained. Data modules themselves can be tested without Tenstorrent libraries.

## Schemas and lossless conversion

`normalize_record` detects raw text, Alpaca, prompt/response or prompt/completion, role/content messages, ShareGPT from/value, system/user/assistant columns and pretokenized rows. Ambiguous schemas require an explicit `DataConfig(format=...)`. Roles, tool-call IDs/arguments, channels, reasoning_content, custom message fields and original sample fields survive in the canonical record. `_provenance` describes the source, and `_original` retains the original row.

```python
from tt_finetune import normalize_record, convert_record
record = normalize_record({"instruction": "Write SQL", "input": "table users",
                           "output": "SELECT * FROM users;"})
messages, report = convert_record(record, "messages")
original, _ = convert_record(record, "original")
```

Alpaca roundtrips preserve its original instruction/input boundary. A general multi-turn/tool conversation cannot be represented losslessly by a single Alpaca pair. Such conversion raises unless `allow_lossy=True`; the returned report names the loss. Original rows remain attached. Structured JSON/XML/SQL/code outputs are text, and are preserved verbatim. Serialize Python output objects explicitly with JSON rather than implicitly coercing them.

`column_mapping` maps canonical names to source columns. `role_aliases` and `channel_aliases` extend standard human/gpt/function and thinking/reasoning/answer aliases. `normalize_record(..., schema=callback)` handles arbitrary nested layouts. Dataset `.map(callback, fingerprint="transform-v1")` and recipe merge/Jinja operations cover custom formatting. Include transform configuration/dependency versions in the fingerprint. System insertion refuses to overwrite a different existing system prompt.

Conversation extension is disabled by default. `dataset.extend_conversations(group_size=2, seed=...)` explicitly combines groups, preserves ordering and source records, and rejects conflicting system prompts. It never invents a relation between conversations.

## Chat templates

The tokenizer's exact `chat_template` is the default, including its `tool_use`/`default` dictionary selection. A missing template raises; choose an explicit template rather than silently formatting an instruction model as another family.

```python
config = DataConfig(chat_template="qwen3", template_override=True,
                    loss="assistant", reasoning_loss=False)
```

An existing tokenizer template is replaced only with `template_override=True`. `list_chat_templates()` lists frozen named variants/aliases for Unsloth, Alpaca, ChatML, Zephyr, Mistral, Llama2, Vicuna, Llama3/3.1/3.2/3.3, Qwen2.5/Coder, Qwen3/Instruct/Thinking, Gemma/2/3/4 text rendering, Phi3/3.5/4, GPT-OSS, LFM2/2.5, Starling and Yi. These are explicit variants, not a promise that every checkpoint in a named family uses identical bytes. The tokenizer's own version wins unless explicitly replaced.

Frozen strings come from upstream Apache-2.0 Unsloth definitions, with source hashes and license/notice in the package. The historical default-system strings are escaped during substitution. No upstream Python is executed. Gemma4 paths expose only text rendering; multimodal sample content is rejected. Some templates reject system roles or do not support tools: errors/omitted-field diagnostics must not be interpreted as support.

HF's immutable Jinja sandbox and generation extension render the templates. Custom Jinja rejects imports/includes, private attributes, unbounded range/multiplication, and recursive macros. Input/message/output limits bound common expansion. This is not a general-purpose sandbox for executing untrusted programs. Complex provider templates should be reviewed like configuration. `template_kwargs` are included in the data identity. A deterministic `date_string="01 Jan 2025"` default is supplied; override it explicitly when a model needs another date. Templates that directly call a clock rather than use date_string need an explicit deterministic custom version for exact resume.

`render_record(..., inference=True)` appends the template's generation prompt. `continue_final_message=True` uses the tokenizer's continuation semantics and is mutually exclusive with generation prompts. All text is tokenized with `add_special_tokens=False`, avoiding another BOS/EOS insertion. The existing EOT/EOS ending is retained.

## Labels and supervision

Labels are **unshifted**. The model performs exactly one causal shift: token position i predicts label i+1. Do not shift prepared labels again. Ignored labels use -100; padding is always ignored.

| Configuration | Targets |
|---|---|
| `loss="causal"` | Full text/conversation |
| `loss="assistant"` | All assistant turns |
| `loss="assistant", assistant_turns="last"` | Final assistant turn |
| `loss="completion"` | Final completion |
| `reasoning_loss=False` | Exclude analysis/reasoning fields and configured `<think>…</think>` blocks |
| `exclude_roles=("tool",)` | Exclude selected role content |
| `exclude_token_sequences=((id1, id2),)` | Exclude exact token sequences |

Verified per-field annotations pass through the actual template. Removing them must reproduce the original rendered bytes; fast-tokenizer offsets then locate supervision. Tokens crossing a supervision boundary are ignored instead of approximating with prompt-token lengths. Embedded Qwen thinking can become structured reasoning only when rendering proves identical bytes. Tool-call JSON arguments and protocol blocks retain numeric values and punctuation. Templates with unstable/ambiguous boundaries raise and require generation-aware formatting or explicit labels. This is stricter than guessing an answer delimiter.

Assistant EOT is supervised when recognized and enabled by `supervise_end_of_message`. A template that intentionally omits historical reasoning reports omitted fields; the canonical source is still preserved. `fully_masked="error"` is the default; `"drop"` is explicit. Invalid lengths, masks and pretokenized IDs/labels are rejected. Explicit labels are honored apart from padding and requested exclusion rules. `preview_tokens` shows token text, IDs, labels, attention and target participation.

## Packing, padding and planning

Fixed/dynamic padding, configurable tile alignment, explicit buckets, bounded length sorting, no-split best-fit, BFD split and explicit wrapped packing share the existing planning owner. `packing_strategy` is opt-in and independent of the historical `packing="auto"` worker setting. In the CPU planner an unset strategy does not silently pack.

```python
config = DataConfig(loss="causal", padding="dynamic", pad_to_multiple_of=32,
                    packing_strategy="bfd", packing_boundary="isolated",
                    packing_buffer_size=256, sequence_bucketing=True)
plan = prepare_data(data, tokenizer, config, max_seq_length=512,
                    batch_size=4, gradient_accumulation_steps=8, shuffle=True)
```

Isolated packing produces compact segment IDs, reset positions and a block-causal predicate; it does not allocate an S×S mask. Labels at example boundaries are ignored. Continuous packing is explicit and allows cross-example context. It is a different training contract. Best-fit is computed in bounded windows, not by sorting a whole corpus. Long-document split/sliding windows retain one context token and mask already supervised overlap. Truncation records the discarded length; left/right/error policies are explicit. Wrapped packing deliberately fills blocks and can cut sequence boundaries; use it only when its stated semantics are intended.

Batches report useful lengths, physical padded shapes, provenance, optimizer-step and accumulation index. Padding positions have mask 0 and labels -100. `attention_allowed` expresses CPU causal/block semantics without inventing a device implementation. Worker/prefetch queues are bounded; tokenizer workers are capped at eight. Default CPU automatic workers = two. The plan does not infer performance from a model's name.

## Mixing and deterministic transforms

`concatenate`, weighted seeded `interleave`, buffered `.shuffle`, probability `.sample`, reservoir `.sample_n`, `.filter`, `.map`, `.select_columns`, `.rename_columns`, `.take`, `.split` and disk-backed `.deduplicate` preserve explicit identities. Interleave is without replacement; weights control draw order, and stopping can be first or all sources exhausted. It does not guarantee fixed final proportions when every source is exhausted. Use first-exhausted or a deliberately sampled source when proportions matter.

Splits hash document/source groups: `dataset.split((.8,.1,.1), group_by="document_id", seed=3407)`. Grouping is required to prevent related chunks leaking across splits. The no-group default groups identical records only. `split_leakage` checks a bounded sample; its report states its scope. Exact deduplication uses a temporary SQLite index, with a disk quota, instead of an unbounded Python set. It never deduplicates by provenance alone unless explicitly selected.

## Exact CPU resume and cache

```python
with plan.batches(epoch=0) as batches:
    first = next(batches)
    batches.save("data-cursor.json")

import json
state = json.load(open("data-cursor.json"))
with plan.batches(epoch=0, state=state) as batches:
    exact_next_batch = next(batches)
```

The contract hashes data contents/revision, tokenizer backend and added tokens, template, processing implementation/dependency versions, padding/packing, geometry, seed and ordering. The consumer cursor includes batch/optimizer/accumulation offsets and a chained hash of consumed token IDs, labels, masks, positions and provenance. Prefetched work does not advance the cursor. A fresh process deterministically replays to it and validates the prefix. Replay is O(cursor) CPU work with bounded dataset memory; random-access seeking is not promised. Use immutable revisions for custom factories; their identity cannot detect unseen external data changes the caller does not version. Local content changes, tokenizer mutations and incompatible processing contracts are rejected.

`plan.cache(directory, max_bytes=...)` writes bounded JSONL and a content-verified manifest under a process lock. Publication is atomic and interrupted/failed writes do not replace a valid target. No implicit unbounded global cache or model-weight duplication is created. Explicit `dataset.export`/`plan.export` support JSONL/JSON/CSV/TSV/Parquet/Arrow; Parquet uses bounded batches and rejects incompatible evolving schemas. `to_huggingface(streaming=True)` creates a lazy HF iterable; nonstreaming conversion uses HF's disk-backed generator writer.

CPU cursor artifacts are new and separate from engine checkpoints. The historical worker data-plan version and checkpoint keys are unchanged. Normal canonical SFT training uses the prepared bridge and records its fingerprint in the existing worker contract. Historical raw-worker contracts remain distinct and cannot be silently resumed as newly prepared runs.

## Documents, recipes and synthetic text

`documents_dataset(paths, chunking={...}, cleaning={...})` supports TXT/Markdown, HTML, PDF, DOCX, CSV/TSV and XLSX/XLSM. PDF/DOCX/Excel use `[documents]`. HTML extracts source text without JavaScript or CSS rendering. PDF extracts accessible text with imperfect layout order; encrypted/image-only pages raise, with no OCR. DOCX preserves main-body paragraph/table order; drawings, comments and tracked-change reconstruction are not extracted. Excel reads cached values, without evaluating formulas. Character chunks preserve headings, ranges and source hashes. A configurable file-size guard bounds extraction.

`DataRecipe.from_file("recipe.yaml")` uses safe YAML/JSON, versioned operations, preview, CPU prepare and atomic exports. Recipes cannot import or execute Python. A named map/filter callback must be explicitly supplied by the application. See `examples/text_data/cookbook.py` and recipes.

`generate_synthetic(source, callback, SyntheticConfig(...))` is optional batch orchestration for QA, instruction, reformat and schema-constrained JSON. It supports reproducible request seeds, retries/backoff, rate limiting, bounded work, validation, content deduplication, failure records and source hashes. The callback owns the LLM; an optional generic HTTPS JSON adapter is provided. No service is invoked by ordinary preparation. Provider determinism is not assumed: export generated results before resumable training. Secrets are not included in fingerprints or output manifests.

## CLI

```bash
tt-finetune data templates
tt-finetune data inspect data.jsonl --tokenizer /saved/tokenizer --sequence-length 512 --local-files-only --dry-run
tt-finetune data preview data.jsonl --tokenizer /saved/tokenizer --config data-config.json --limit 20
tt-finetune data prepare data.jsonl --tokenizer /saved/tokenizer --config data-config.json --output prepared.jsonl
tt-finetune data convert alpaca.jsonl --format alpaca --target messages --output messages.jsonl
tt-finetune data recipe recipe.yaml --dry-run
```

Inspection reports formats, columns, errors, lengths, duplicates in the inspected scope, supervision, truncation, estimated padding, CPU resource/throughput observations and representative rendered/token examples. `measure_batches(plan)` reports actual bounded CPU packing/padding efficiency. Training tokens/sec is not guessed without a matching measured engine latency. All these commands remain CPU-only.

## Execution integration and migration

Historical DataConfig defaults retain the legacy worker's exact data-plan contract, including its final-response masking behavior. New explicit `loss="assistant"` opts into all-assistant token masking. Existing imports, trainer methods and checkpoint files remain valid.

Normal SFTTrainer training automatically connects the shared DataConfig preparation as lazy pretokenized rows with the selected saved tokenizer. The existing worker consumes those IDs/labels without re-rendering, adding tokens or shifting labels. This bridge is CPU-tested, **not newly hardware-qualified**. Finite sources or explicit sample limits are required because the historical training loader still materializes its dataset. An infinite CPU generator is not claimed to be an indefinitely streaming training loop.

Packed block-causal attention, nonstandard position IDs, genuinely streaming engine consumption and the new CPU cursor's integration into live engine checkpoints still require independent engine work/qualification. `validate_engine` and the training bridge reject missing capabilities; they do not fall back to another attention contract. No kernels, numerical training algorithms, TT-Metal/TT-XLA or active runtime files are changed by this development fork.

### Validation and migration details

The public version number and training dependency pins are unchanged in this development fork. Positive integer geometry/buffer controls are validated early; fractional or boolean sizes are rejected. Explicit DatasetSource split/encoding/reader options now pass through unchanged. New rich message metadata is never silently discarded by the legacy loader: use the explicit CPU loss/template contract.

For multi-turn conversational prompt/completion data, `loss="completion"` covers the declared completion portion; `exclude_roles` can exclude tool/user turns within it. Use `assistant_turns="last"` for last-response chat supervision. Completion-only chat with no declared prompt boundary is rejected. Inline reasoning blocks support nesting and quoted user/tool syntax is excluded from reasoning interpretation.

Templates use a frozen default clock as well as a default date_string. Set `template_kwargs={"reference_datetime": "2026-11-09T00:00:00Z", "date_string": "09 Nov 2026"}` to change those explicit inputs. The clock is included through the processing contract; no wall-clock timestamp silently changes a resumable plan. The 59 named-template golden fixtures use an unmodified HF renderer with this same explicit clock; four checkpoint-native tokenizer fixtures independently check their own templates and IDs.

Weighted sampling with source repetition is available as `interleave(sources, weights=[.8,.2], repeat=True, max_records=10000, seed=3407)`. The finite limit is mandatory. Document chunks expose `document_id`; split by that field (or `_provenance.document_sha256`) to keep all chunks from one document together. `source_record_sha256` and original sample IDs accompany tokenized provenance.

`on_error="record"` retains malformed JSONL records as diagnostic rows; `"skip"` is explicit. Normalization errors default to failure. `invalid_records="drop"` records dropped counts/errors in `plan.last_preparation_report`; it is never enabled implicitly. Inspection can also count an entire finite source with `count_records=True` / CLI `--count-records`, while token-length/duplicate statistics retain their stated bounded sample scope. Auxiliary date metadata is serialized to ISO text in JSON artifacts.

HF materialization (`to_huggingface(streaming=False, cache_dir=..., max_bytes=...)`) is explicit and has an input-byte quota. HF owns its Arrow/cache overhead; use a dedicated cache directory and the lazy default for large data. Native plan caches enforce a total directory quota under one writer lock. Their own interrupted partial outputs are recoverable; unrelated files are retained and count against the quota.

CPU checks:

```bash
PJRT_DEVICE=CPU TORCH_DEVICE_BACKEND_AUTOLOAD=0 USE_TORCH=0 USE_TF=0 OMP_NUM_THREADS=2 \
  .host-env/bin/python -m pytest tests/text_data -q
```

The development `.host-env` uses read-only access to existing pinned host packages plus isolated optional format packages. It does not install into the engine environment. Tokenizer fixtures carry their upstream notices and are excluded from the library wheel. `tools/check_router_text_data.py` reads the personal-assistant demo data/tokenizer in place and writes only its requested validation report.

Runtime initialization is lazy for data-only imports and commands. Direct trainer and worker entry points still initialize their bundled runtime before engine imports, preserving the previous execution bootstrap. This changes import placement, not kernel mathematics or runtime binaries; its CPU import/packaging controls are tested separately from hardware qualification.
