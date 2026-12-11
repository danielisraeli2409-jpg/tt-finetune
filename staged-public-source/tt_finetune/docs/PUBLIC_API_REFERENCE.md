# Complete public API reference

Generated from the implemented public source by `tools/build_public_api_reference.py`. All defaults and signatures come from the current code. This is the CPU-tested next-version API; hardware/numerical acceptance remains separate.

## Recommended structure

`FastTTModel` → `SFTTrainer` with `TrainingArguments`, `DataConfig` and `LoRAConfig`/`AdapterConfig`. Use `tt_finetune.data` for standalone CPU data operations. `TTTrainer` is the same class, and `FastLanguageModel` is a tuple-returning compatibility adapter.

Backend selection is automatic through the existing planner. An optional expert override is a preference, never proof of Resident execution, numerical acceptance or performance. See `execution_report()` for actual worker evidence.

## Configuration ownership

DataConfig owns source schema, templates, tokenization, loss masks, sequence length, padding/packing/bucketing and loader policy. TrainingArguments owns optimizer steps/epochs, physical batch, accumulation, optimizer, scheduler, eval/checkpoints/logs and execution preferences. Adapter configs own trainable topology. Explicit contradictions raise. The same parser is used by Python/YAML/CLI.

An explicit max_steps overrides epochs. Canonical eval_strategy=none disables every evaluation boundary; no is its alias. Explicit True initial/final flags with none are errors. Default auto resolves to steps only when held-out data is supplied. Explicit source revisions, tokenizer identities and processing versions are preserved.

## TrainingArguments: every option

| Option | Type | Default | Purpose, valid values and interactions |
|---|---|---|---|
| `output_dir` | `str` | `required` | Run output/checkpoint/metrics directory. Required on TrainingArguments; the trainer shorthand defaults to ./tt-output. Existing completed artifacts are never silently overwritten. |
| `run_name` | `str \| None` | `None` | Optional readable run name; None lets the worker derive it. Does not select kernels or model semantics. |
| `num_train_epochs` | `int` | `1` | Positive whole dataset passes; default 1. Whole-valued floats such as 3.0 normalize to int. An explicit max_steps takes precedence. |
| `max_steps` | `int \| None` | `None` | Positive total optimizer-update limit or None. Overrides epoch-derived stopping and can repeat a finite dataset; not a microbatch count. |
| `per_device_train_batch_size` | `int` | `1` | Positive integer physical batch size on one device. Independent of gradient accumulation; a fixed-B owner may reject a short tail. |
| `gradient_accumulation_steps` | `int` | `1` | Positive integer microbatches per optimizer update. A final short accumulation window uses its actual count; no fake examples. |
| `gradient_checkpointing` | `bool` | `False` | Request the existing qualified rematerialization policy. This is a planner preference, not permission to alter arithmetic or claim a different execution owner. |
| `learning_rate` | `float` | `0.0002` | Finite positive optimizer learning rate. Shared with the existing AdamW implementation and optional LoRA+ parameter groups. |
| `weight_decay` | `float` | `0.0` | Finite nonnegative AdamW decoupled weight decay; not folded into gradient loss. |
| `adam_beta1` | `float` | `0.9` | AdamW first-moment coefficient in (0,1). Preserve it and its state on exact resume. |
| `adam_beta2` | `float` | `0.999` | AdamW second-moment coefficient in (0,1). Preserve it and its state on exact resume. |
| `adam_epsilon` | `float` | `1e-08` | Finite positive AdamW denominator epsilon. Precision/order remain engine-owned. |
| `max_grad_norm` | `float \| None` | `None` | Positive clipping threshold or None to disable clipping explicitly. No silent clipping changes or replaced numerical owners. |
| `max_seq_length` | `int \| None` | `None` | Positive effective logical sequence length (>=2) or None to inherit. Canonical data setting is DataConfig; an explicitly different model/training/data value raises. Saved canonical YAML stores it once in data. |
| `dtype` | `str` | `'bfloat16'` | BF16 base models only: bfloat16, bf16 or torch.bfloat16. Internal FP32 adapter, optimizer, gradient and promoted operations retain their original contracts. |
| `optim` | `str` | `'adamw_torch'` | adamw_torch or adamw only. Other optimizer algorithms are rejected rather than substituted. |
| `backend` | `str` | `'auto'` | Advanced expert override. TrainingArguments: auto, blackhole_direct, blackhole_xla. Adapter config: auto/generic/native_experimental selects existing primitive qualification policies; IA3 accepts auto/generic. Ordinary users keep auto. No name implies Resident execution or a speed guarantee. |
| `optimizer_layout` | `str` | `'auto'` | auto, tile_packed or per_parameter. Delegates to qualified optimizer state layouts; checkpoint physical-state acceptance is separate. |
| `optimizer_pack_bytes` | `int` | `1048576` | Positive integer packed optimizer arena target in bytes, used by the direct backend's existing optimizer owner; not a memory budget. |
| `optimizer_packing_strategy` | `str` | `'contiguous'` | contiguous or shape_grouped, passed to the existing packed-state planner. |
| `execution_graph_layout` | `str` | `'auto'` | auto, phase_split or monolithic. Advanced existing graph-boundary preference, with no new numerical implementation. |
| `lr_scheduler_type` | `str` | `'constant'` | constant, constant_with_warmup, linear, cosine, cosine_with_restarts or polynomial. Uses actual planned optimizer updates. |
| `warmup_steps` | `int` | `0` | Nonnegative warmup updates. A positive value takes precedence over warmup_ratio under the existing scheduler contract. |
| `warmup_ratio` | `float` | `0.0` | Fraction in [0,1] of planned optimizer updates, used when warmup_steps is zero. |
| `logging_steps` | `int` | `10` | Positive integer optimizer-step logging interval. Evaluation boundaries also emit paired losses; training loss is the current optimizer window, not a fabricated epoch average. |
| `eval_steps` | `int` | `250` | Positive optimizer-update interval when eval_strategy=steps. Gradient-accumulation microbatches do not advance it. |
| `eval_strategy` | `str` | `'auto'` | auto, none, steps or epoch; historical no aliases none. auto selects steps only with a separate eval dataset. none disables all evaluation. Explicit steps/epoch require held-out data. |
| `eval_on_start` | `bool` | `True` | Boolean initial/resumed-state held-out evaluation, when evaluation is enabled. Explicit True with strategy none is rejected. |
| `eval_on_end` | `bool` | `True` | Boolean terminal evaluation. Reuse a same-step periodic result rather than evaluate identical weights twice. Explicit True with strategy none is rejected. |
| `max_eval_batches` | `int \| None` | `None` | Positive bound on held-out batches or None for all batches. Reports actual target/batch counts; a bounded subset is not full validation. |
| `dataloader_drop_last` | `bool` | `False` | Deprecated training alias for DataConfig.drop_last. An explicit contradiction raises; canonical YAML omits this alias. |
| `save_strategy` | `str` | `'none'` | none, steps or epoch; no aliases none. Determines checkpoint cadence, not adapter numerical acceptance. |
| `save_steps` | `int` | `250` | Positive optimizer-update checkpoint interval for steps strategy. |
| `save_optimizer_state` | `bool` | `True` | Boolean checkpoint inclusion of optimizer moments/state. Required for genuine optimizer-state resume; adapter-only export is not exact training resume. |
| `keep_last_checkpoints` | `int` | `3` | Positive checkpoint retention count. Does not authorize deletion of unrelated outputs or historical qualification evidence. |
| `compile_cache_dir` | `str \| None` | `None` | Optional compiled/profile cache directory for the existing backend; None uses its workspace default. Cache compatibility is source/runtime/geometry bound. |
| `runtime_mode` | `str` | `'isolated'` | isolated or persistent existing worker mode. This is HOST/runtime transport, not an assertion of autonomous device execution. |
| `audit_training_state` | `bool` | `False` | Boolean expensive diagnostic state auditing; never a substitute for independent numerical qualification. Preserve external mandatory gates. |
| `profile_product_boundaries` | `bool` | `False` | Boolean diagnostic HOST/product-boundary profiling. These measurements are not clean acceptance benchmarks. |
| `profile_device_memory` | `bool` | `False` | Boolean existing allocator-report capture; requires isolated runtime to avoid mixing jobs' physical state. No new memory qualification is claimed by CPU tests. |
| `memory_mode` | `str` | `'auto'` | auto or bf16. Both preserve BF16 frozen weights; planning never silently lowers precision to fit. |
| `experimental_fx_fusion` | `bool` | `False` | Opt-in existing FX experiment; false by default. Not promoted by this API work. |
| `verbose` | `bool` | `False` | Boolean detailed runtime console output. Normal progress is compact; saved worker logs remain available. |
| `seed` | `int` | `3407` | Integer reproducibility seed. TrainingArguments owns training seed. DataConfig uses 3407 standalone and inherits trainer seed unless explicitly set; contradictory explicit seeds raise. |
| `auto_smoke` | `bool` | `True` | Boolean existing short pre-training smoke control. Does not bypass mandatory device safety or establish full numerical acceptance. |
| `smoke_steps` | `int` | `2` | Positive number of updates for the existing smoke method; default 2. |
| `auto_tune` | `bool` | `False` | Measure a disposable prefix of the selected Full Resident plan on fresh isolated Native requests without scheduled evaluation. The ordinary Source-free path measures its current baseline and reports `BASELINE_ONLY_MEASURED_NOT_COMPARATIVE_TUNING`. |
| `auto_tune_warmup_steps` | `int` | `4` | Nonnegative warmup count for existing tuner candidates; independent from LR warmup. |
| `auto_tune_measurement_steps` | `int` | `20` | Positive candidate measurement count for existing tuner. Diagnostic results remain distinct from final qualification. |
| `auto_tune_max_candidates` | `int` | `4` | Positive cap on qualified candidates. This does not request new execution plans when only the current baseline is eligible. |
| `auto_tune_qualification_oracle` | `bool` | `False` | Expert qualification-only broader search budget, false by default. Does not turn an experimental candidate into accepted production execution. |

## DataConfig: every option

| Option | Type | Default | Purpose, valid values and interactions |
|---|---|---|---|
| `format` | `str` | `'auto'` | auto, chat/messages, sharegpt, alpaca, prompt_response/prompt_completion, structured, text/raw or pretokenized. Explicit schema errors are not silently flattened. |
| `messages_field` | `str` | `'messages'` | Conversation-list column name. Message order, roles, channels and tool metadata are preserved. |
| `prompt_field` | `str` | `'prompt'` | Prompt/instruction-side field for prompt-response schemas. |
| `response_field` | `str` | `'response'` | Response/completion-side field for prompt-response schemas. |
| `text_field` | `str` | `'text'` | Raw text column name, including output of custom formatting. Does not imply assistant-only boundaries. |
| `system_prompt` | `str \| None` | `None` | Optional system-message insertion. Contradictory existing system content is handled explicitly by schema validation rather than discarded. |
| `assistant_only_loss` | `bool` | `True` | Historical boolean spelling. Prefer loss=assistant or causal and assistant_turns. Explicit contradictions with loss raise; canonical YAML avoids the duplicate. |
| `chat_template_enable_thinking` | `bool` | `False` | Historical thinking keyword spelling; canonical template_kwargs.enable_thinking. Contradictory explicit values raise. |
| `text_transform` | `str` | `'none'` | none or router_moa_tokens. Reuses the source-compatible Router transform; token initialization is separately owned by the model/tokenizer. |
| `truncation` | `bool` | `True` | Boolean legacy truncation permission. Long-document policy and truncation_side determine CPU split/truncate behavior; no implicit geometry reduction to obtain a hardware pass. |
| `packing` | `bool \| str` | `'auto'` | False disables packing; True resolves to existing best-fit packing; auto retains conservative un-packed CPU planning unless a strategy is selected. An explicit strategy plus False is a conflict. |
| `append_eos_token` | `bool` | `True` | Boolean append-if-needed. Respects tokenizer/template EOT and existing special-token termination; no duplicate BOS/EOS insertion. |
| `sequence_bucketing` | `bool \| str` | `'auto'` | True, False or auto. CPU True sorts bounded windows; auto keeps conservative CPU order, while the existing worker can select physical buckets. Actual device bucket evidence remains separate. |
| `sequence_buckets` | `Sequence[int] \| None` | `None` | Optional positive 32-aligned physical sequence boundaries. Used by compatible worker planners; not a claim that every declared bucket was tested. |
| `tokenization_workers` | `int \| str` | `'auto'` | auto or nonnegative worker count. CPU tokenization is bounded to eight threads; larger requests fail explicitly. Ordered results preserve deterministic processing. |
| `dataloader_workers` | `int \| str` | `'auto'` | auto or nonnegative existing loader worker count. Spawned HOST workers/prefetch remain bounded; no device ownership is transferred to them. |
| `prefetch_batches` | `int` | `2` | Positive bounded producer/loader queue depth. Cursor state belongs to the consumer, never to unread prefetched batches. |
| `chat_template` | `str \| None` | `None` | None selects the actual tokenizer template; a registry name or custom Jinja string selects explicitly. Existing templates require template_override=True before replacement. |
| `template_override` | `bool` | `False` | Boolean explicit permission to replace an existing tokenizer template. False rejects accidental replacement. |
| `template_kwargs` | `Mapping[str, Any]` | `{}` | Dictionary of rendering options, including enable_thinking, tools-related options and deterministic template parameters. Contradictory legacy thinking settings raise. |
| `column_mapping` | `Mapping[str, str]` | `{}` | Explicit source-field mapping used by canonical normalization. Unsupported fields are retained in original/provenance rather than silently removed. |
| `role_aliases` | `Mapping[str, str]` | `{}` | Custom role aliases, e.g. human->user and gpt->assistant. Unknown/ambiguous roles fail schema validation. |
| `channel_aliases` | `Mapping[str, str]` | `{}` | Custom reasoning/final channel aliases without changing message ordering or content. |
| `loss` | `str \| None` | `None` | None infers causal loss for raw text and assistant supervision for conversations; causal, completion or assistant selects explicitly. Pretokenized labels stay authoritative. Legacy raw-worker final-response defaults are a separate historical data contract. |
| `assistant_turns` | `str` | `'all'` | all or last. Selects assistant-only supervision turns; completion loss uses its explicit prompt/completion boundary instead. |
| `reasoning_loss` | `bool` | `True` | Boolean supervision of analysis/thinking content. False excludes represented channels/delimited thinking without deleting source text. |
| `reasoning_delimiters` | `Sequence[str]` | `('<think>', '</think>')` | Distinct nonempty start/end strings (default <think>, </think>) for explicit reasoning masking. Ambiguous/unbalanced boundaries fail. |
| `supervise_end_of_message` | `bool` | `True` | Boolean inclusion of assistant EOT/EOS markers in applicable supervision spans. |
| `exclude_roles` | `Sequence[str]` | `()` | Roles whose text must not contribute to loss, while retaining text for context. |
| `exclude_token_sequences` | `Sequence[Sequence[int]]` | `()` | Nonempty sequences of nonnegative token IDs to mask wherever matched; ignored labels use -100. |
| `fully_masked` | `str` | `'error'` | error or drop for samples with no supervised next-token targets. Invalid samples are never reported as trained examples. |
| `padding` | `str` | `'fixed'` | fixed or dynamic CPU padding. Actual physical worker geometry and qualification are reported independently. |
| `pad_to_multiple_of` | `int` | `32` | Positive CPU padding alignment, normally 32 for Blackhole tiles. Padding labels are -100. |
| `packing_strategy` | `str \| None` | `None` | None, best_fit/bfd, bfd_split or wrapped. Reuses bounded packing owners; wrapped/split policies have explicit document-boundary semantics. |
| `packing_boundary` | `str` | `'isolated'` | isolated preserves example boundaries; continuous explicitly allows causal stream concatenation. Isolated device execution requires qualified block-causal masks/positions. |
| `packing_buffer_size` | `int` | `256` | Positive bounded sample window for best-fit packing and CPU bucketing. Not a full-dataset materialization request. |
| `truncation_side` | `str` | `'right'` | left or right for permitted truncation; masks and positions remain aligned. |
| `long_documents` | `str` | `'truncate'` | truncate, split, sliding or error. Splitting/windowing uses actual labels and masks; overlapping targets are masked to avoid accidental duplicate supervision. |
| `window_stride` | `int \| None` | `None` | Positive sliding-window stride or None to use the planner default. Invalid geometry fails rather than silently dropping content. |
| `shuffle_buffer_size` | `int` | `1024` | Positive bounded streaming shuffle buffer size. Seed/epoch control deterministic order. |
| `seed` | `int` | `3407` | Integer reproducibility seed. TrainingArguments owns training seed. DataConfig uses 3407 standalone and inherits trainer seed unless explicitly set; contradictory explicit seeds raise. |
| `max_record_chars` | `int` | `2000000` | Positive per-record text bound to prevent unbounded individual records. |
| `max_messages` | `int` | `1024` | Positive conversation message-count limit; oversized/invalid records follow invalid_records policy. |
| `sample_limit` | `int \| None` | `None` | Positive training/source subset bound or None. Explicitly limits preparation; not an invisible reduction of the requested training dataset. |
| `eval_sample_limit` | `int \| None` | `None` | Positive held-out source subset bound or None for all eval records. SFTTrainer.prepare_data(split='eval') uses this independently of the training sample limit. |
| `invalid_records` | `str` | `'error'` | error or drop; drop collects bounded diagnostics. Malformed inputs are never silently called valid. |
| `position_policy` | `str` | `'reset'` | reset or document. Nonstandard positions require qualified engine consumption; CPU planning alone is not a device capability pass. |
| `max_seq_length` | `int \| None` | `None` | Positive effective logical sequence length (>=2) or None to inherit. Canonical data setting is DataConfig; an explicitly different model/training/data value raises. Saved canonical YAML stores it once in data. |
| `drop_last` | `bool \| None` | `None` | Boolean or None to inherit False. Canonical training tail policy. Evaluation retains tails. Fixed-B owners reject incompatible short batches explicitly. |
| `formatting_func` | `Any` | `None` | Optional Python row->nonempty-text callable, with formatting_id required. Normalizes through the same CPU pipeline. Text formatting conflicts with noncausal loss objectives. |
| `formatting_id` | `str \| None` | `None` | Stable user-owned transform version including relevant external settings/dependencies. Change it when behavior changes; Python callbacks cannot be silently serialized as YAML functions. |

## LoRAConfig: every option

| Option | Type | Default | Purpose, valid values and interactions |
|---|---|---|---|
| `r` | `int` | `8` | Positive integer LoRA rank. No checkpoint-name dispatch or artificial API rank cap; actual owner/capacity support remains planner-qualified. |
| `lora_alpha` | `int` | `16` | Positive integer LoRA scaling numerator supported by the existing engine. Standard scaling alpha/r; rsLoRA requests its existing qualified scaling contract. |
| `target_modules` | `str \| Sequence[str]` | `'auto'` | auto, all-linear, supported canonical roles, or explicit module selectors. Topology conflicts and unsupported targets fail explicitly. |
| `lora_dropout` | `float` | `0.0` | Probability in [0,1). Existing source RNG/qualified dropout owner remains authoritative. |
| `bias` | `str` | `'none'` | none, all or lora_only. Controls trainable bias topology, not a loss-mask behavior. |
| `modules_to_save` | `Sequence[str] \| None` | `None` | Optional additional trainable/exported modules. Capacity and full-module support remain engine-qualified. |
| `use_rslora` | `bool` | `False` | Boolean rank-stabilized LoRA scaling; reused implementation, not a newly qualified numerical path. |
| `use_dora` | `bool` | `False` | Boolean DoRA magnitude/direction parameterization using existing supported contracts. |
| `lora_plus_lr_ratio` | `float \| None` | `None` | Positive LR multiplier distinct from 1 for LoRA B/magnitude groups; None means ordinary LoRA. Base learning rate remains in TrainingArguments. |
| `layers_to_transform` | `Sequence[int] \| None` | `None` | Unique nonnegative decoder layer indices. Normalized to an immutable tuple; source layer geometry owns applicability. |
| `layers_pattern` | `str \| None` | `None` | Optional nonempty PEFT layer-container pattern. Discovered from actual architecture, never checkpoint-name dispatch. |
| `init_lora_weights` | `bool \| str` | `True` | Existing PEFT initializer flag/name. Imported adapter tensors bypass reinitialization; unsupported initializers are rejected by the existing loader. |
| `backend` | `str` | `'auto'` | Advanced expert override. TrainingArguments: auto, blackhole_direct, blackhole_xla. Adapter config: auto/generic/native_experimental selects existing primitive qualification policies; IA3 accepts auto/generic. Ordinary users keep auto. No name implies Resident execution or a speed guarantee. |
| `resident_full_mlp_backward` | `bool` | `False` | Expert historical native qualification switch, false by default; requires native_experimental adapter backend. Not a public Resident acceptance claim. |
| `resident_output_attention_backward` | `bool` | `False` | Expert historical attention-backward owner switch; same opt-in qualification restriction. |
| `scalable_full_projection` | `bool` | `False` | Expert opt-in geometry-parametric projection owner; existing qualification/admission requirements stay intact. |
| `scalable_projection_strict` | `bool` | `False` | Requires scalable_full_projection and native_experimental. Preserves existing strict gate; API work does not promote the candidate. |
| `adapter_type` | `str` | `'lora'` | Read-only lora/ia3 discriminator on concrete configs. AdapterConfig factory accepts these two types only. |

## IA3Config: every option

| Option | Type | Default | Purpose, valid values and interactions |
|---|---|---|---|
| `target_modules` | `str \| Sequence[str]` | `'ia3'` | auto, all-linear, supported canonical roles, or explicit module selectors. Topology conflicts and unsupported targets fail explicitly. |
| `feedforward_modules` | `str \| Sequence[str]` | `'ia3_feedforward'` | IA3 feed-forward subset selector. Fused-QKV unsupported semantics fail explicitly instead of scaling unrelated projections. |
| `modules_to_save` | `Sequence[str] \| None` | `None` | Optional additional trainable/exported modules. Capacity and full-module support remain engine-qualified. |
| `init_ia3_weights` | `bool` | `True` | Existing IA3 identity initialization control; imported tensors retain saved values. |
| `layers_to_transform` | `Sequence[int] \| None` | `None` | Unique nonnegative decoder layer indices. Normalized to an immutable tuple; source layer geometry owns applicability. |
| `layers_pattern` | `str \| None` | `None` | Optional nonempty PEFT layer-container pattern. Discovered from actual architecture, never checkpoint-name dispatch. |
| `backend` | `str` | `'auto'` | Automatic Native selection for eligible IA3 contracts. Explicit `generic` retains the legacy backend request and does not select the normal Source-free IA3 path. |
| `adapter_type` | `str` | `'ia3'` | Read-only discriminator on each concrete adapter config. The factory also accepts the advanced `token_rows` contract. |

## CompileBucket: every option

| Option | Type | Default | Purpose, valid values and interactions |
|---|---|---|---|
| `rank` | `int \| None` | `required` | Positive LoRA rank or explicit `None` for a rankless adapter. |
| `batch_size` | `int` | `required` | Positive physical batch/microbatch size for the enclosing CPU/bucket configuration. SyntheticConfig uses it as provider request batch size. |
| `sequence_length` | `int` | `required` | Positive logical sequence geometry in a CompileBucket; no training state is reused from compile/profile candidates. |
| `gradient_accumulation_steps` | `int` | `1` | Positive integer microbatches per optimizer update. A final short accumulation window uses its actual count; no fake examples. |

## DatasetSource: every option

| Option | Type | Default | Purpose, valid values and interactions |
|---|---|---|---|
| `source` | `Any` | `required` | Local path, Hub ID or supported in-memory/iterable source. A repeatable identity is required for exact resume. |
| `split` | `str` | `'train'` | Hub/DatasetDict split selection; defaults to train. Evaluation uses a separate explicitly supplied source. |
| `name` | `str \| None` | `None` | Optional Hub dataset configuration name; on AdapterStage this is a unique output/stage identity. |
| `data_files` | `Any` | `None` | Optional Hub/local shard file selection without duplicating underlying data unnecessarily. |
| `revision` | `str \| None` | `None` | Pinned Hub revision or None. Record the resolved source revision for reproducibility. |
| `streaming` | `bool` | `False` | Boolean HF source streaming request. Bounded CPU streaming is implemented; indefinite engine-side streaming remains pending. |
| `format` | `str \| None` | `None` | Local file decoder override. Use `jsonl`, `ndjson`, `json`, `csv`, `tsv`, `txt`, `text`, `md`, `markdown`, `parquet`, `arrow` or `feather`. `None` infers the decoder from the filename. Set the row schema, such as `chat` or `sharegpt`, in `DataConfig.format`. |
| `encoding` | `str` | `'utf-8'` | Text decoding encoding; default utf-8. Malformed records follow explicit source on_error policy. |
| `reader` | `str \| None` | `None` | Registered custom reader name. Requires stable source_id/version for deterministic processing. |
| `source_id` | `Any` | `None` | Explicit source/reader implementation and data version identity. Arbitrary iterables need a stable identity rather than repr(address). |
| `on_error` | `str` | `'raise'` | raise, skip or record for source decoding/reading errors. Distinct from token/schema invalid_records policy. |

## SyntheticConfig: every option

| Option | Type | Default | Purpose, valid values and interactions |
|---|---|---|---|
| `task` | `str` | `'qa'` | qa, instruction, reformat or schema for optional text-only synthetic generation; no RL, reward or preference objective. |
| `seed` | `int` | `3407` | Integer reproducibility seed. TrainingArguments owns training seed. DataConfig uses 3407 standalone and inherits trainer seed unless explicitly set; contradictory explicit seeds raise. |
| `retries` | `int` | `2` | Nonnegative retry count for optional generator failures; no external generation occurs unless invoked explicitly. |
| `retry_backoff` | `float` | `1.0` | Nonnegative provider retry backoff in seconds. |
| `requests_per_minute` | `float` | `60` | Positive optional provider request rate limit; provider determinism is only claimed where actually supported. |
| `batch_size` | `int` | `1` | Positive physical batch/microbatch size for the enclosing CPU/bucket configuration. SyntheticConfig uses it as provider request batch size. |
| `max_records` | `int` | `1000` | Positive synthetic output/request bound. Keeps offline orchestration and external work bounded. |
| `provider_identity` | `str` | `'custom-callback-v1'` | User-owned provider/model/version identity for generated-source provenance; not a secret or API key. |
| `failure_policy` | `str` | `'error'` | error or record for failed synthetic records. Rejected outputs remain explicit. |
| `schema` | `dict \| None` | `None` | Optional JSON Schema for output validation; required for task=schema. JSON object/array/scalar outputs are supported where the schema allows them. |

## Config construction and mutation

All primary configs are frozen. `from_dict`/`from_object` validate unknown options; `to_dict` exposes settings; `replace(**changes)` creates a validated copy with canonical alias resolution. AdapterConfig is a factory: `AdapterConfig('lora', r=8)` returns LoRAConfig, and `AdapterConfig('ia3')` returns IA3Config. Both satisfy `isinstance(config, AdapterConfig)`.

Historical mapping aliases: batch_size→per_device_train_batch_size, num_epochs→num_train_epochs, max_length→max_seq_length, evaluation_strategy→eval_strategy, steps_freq→logging_steps, val_steps_freq→eval_steps, save_optim→save_optimizer_state, keep_last_n→keep_last_checkpoints. Conflicting spellings raise. A foreign Transformers TrainingArguments object warns about unconsumed fields; a native mapping never drops unknown keys.

## Model loading and tokenizer binding

FastTTModel.from_pretrained accepts model_name, optional max_seq_length, dtype, tokenizer, revision, trust_remote_code, attn_implementation, use_fast_tokenizer, adapter/adapter_path and load_in_4bit. An unknown argument raises. CUDA-style load_in_4bit=True remains unsupported. The tokenizer can be a saved path or fresh TokenizerHandle; a different explicit trainer tokenizer conflicts with a model association.

TokenizerHandle options are name_or_path (required), revision=None, trust_remote_code=False and use_fast=True. Model and tokenizer revisions are independent. Save edited tokenizers with save_pretrained and provide a fresh handle. Never serialize a live mutated Python tokenizer as if the worker saw those edits.

SFTTrainer automatically uses LoRAConfig() if the model has no adapter. An explicit matching existing config is allowed; a different config or contradictory legacy shorthand raises. Omitted sequence length inherits the bound model default (256); one explicit effective value is allowed, different explicit model/data/training values are rejected.

## FastTTModel

Single-object model loader for the concise public trainer API.

`FastLanguageModel` keeps the exact Unsloth tuple contract.  This loader
returns only the lazy model plan; `TTTrainer` creates the matching lazy
tokenizer automatically.

```python
FastTTModel()
```

### `FastTTModel.for_inference(model: 'BlackholeModel') -> 'BlackholeModel'`

Return a plan marked for inference. This metadata helper is not a new public device generation implementation; standard PEFT inference remains separate.

### `FastTTModel.for_training(model: 'BlackholeModel') -> 'BlackholeModel'`

Return a model plan marked for training; immutable plan transformation, not a device operation.

### `FastTTModel.from_pretrained(model_name: 'str', *, max_seq_length=None, dtype=None, tokenizer=None, **kwargs: 'Any') -> 'BlackholeModel'`

Construct a lazy model plan from an exact Hub/local checkpoint identity. It does not download full model weights or open a card. Optional saved tokenizer association stays distinct from model revision.

### `FastTTModel.get_ia3_model(model: 'BlackholeModel', *, target_modules: 'str | list[str]' = 'ia3', feedforward_modules: 'str | list[str]' = 'ia3_feedforward', modules_to_save: 'list[str] | None' = None, layers_to_transform: 'list[int] | None' = None, layers_pattern: 'str | None' = None, init_ia3_weights: 'bool' = True, backend: 'str' = 'auto') -> 'BlackholeModel'`

Historical IA3 helper backed by the same IA3Config/adapter registry.

### `FastTTModel.get_peft_model(model: 'BlackholeModel', *, r: 'int' = 8, lora_alpha: 'int' = 16, target_modules: 'str | list[str]' = 'auto', lora_dropout: 'float' = 0.0, bias: 'str' = 'none', modules_to_save: 'list[str] | None' = None, use_rslora: 'bool' = False, use_dora: 'bool' = False, lora_plus_lr_ratio: 'float | None' = None, layers_to_transform: 'list[int] | None' = None, layers_pattern: 'str | None' = None, init_lora_weights: 'bool | str' = True, **kwargs: 'Any') -> 'BlackholeModel'`

Historical PEFT-style LoRA helper, backed by the shared adapter implementation. Unknown kwargs fail rather than disappear.

### `FastTTModel.with_ia3(model: 'BlackholeModel', **kwargs: 'Any') -> 'BlackholeModel'`

Compatibility convenience delegating to the same IA3 adapter constructor; no separate training implementation.

### `FastTTModel.with_lora(model: 'BlackholeModel', **kwargs: 'Any') -> 'BlackholeModel'`

Compatibility convenience delegating to the same LoRA adapter constructor; canonical trainer adapter_config is usually simpler.

## BlackholeModel

A lazy, serializable model plan rather than a host-resident weight copy.

```python
BlackholeModel(name_or_path: 'str', max_seq_length: 'int' = 256, dtype: 'str' = 'bfloat16', revision: 'str | None' = None, trust_remote_code: 'bool' = False, attn_implementation: 'str | None' = None, use_fast_tokenizer: 'bool' = True, lora: 'PEFTAdapterConfig | None' = None, adapter_path: 'str | None' = None, adapter_name: 'str' = 'default', adapters: 'tuple[AdapterPlan, ...]' = (), training: 'bool' = True, tokenizer: 'TokenizerHandle | None' = None) -> None
```

### `BlackholeModel.adapter_config`

Read-only currently selected LoRAConfig/IA3Config. It owns adapter topology, not a materialized device tensor arena.

### `BlackholeModel.adapter_names`

Read-only tuple of registered adapter names; use set_adapter to select one without losing the others.

### `BlackholeModel.add_adapter(self, name: 'str', lora_config: 'LoRAConfig | None' = None, *, adapter_config: 'PEFTAdapterConfig | None' = None, activate: 'bool' = False, **lora_kwargs: 'Any') -> 'BlackholeModel'`

Return a new model plan with a uniquely named LoRA/IA3 adapter; optional activation. Does not allocate model or optimizer arenas.

### `BlackholeModel.get_tokenizer(self)`

Return a fresh lazy saved-tokenizer handle associated with the model; tokenizer loading happens only when used.

### `BlackholeModel.inspect_adapter(self, path_or_id: 'str | Path | None' = None)`

Read standard PEFT config/tensor metadata, hashes and supported features without claiming training correctness.

### `BlackholeModel.inspect_adapters(self) -> 'dict[str, dict[str, Any]]'`

List names, active state, paths and adapter types without loading model weights.

### `BlackholeModel.is_peft_model`

True when a supported adapter is attached to the lazy model plan; this is not evidence that a training step ran.

### `BlackholeModel.load_adapter(self, path_or_id: 'str | Path', *, adapter_name: 'str' = 'default') -> 'BlackholeModel'`

Load standard PEFT metadata and bind saved tensors for later training; no reinitialization. Model/adapter compatibility remains validated by the existing loader.

### `BlackholeModel.merge_adapter(self, output_dir: 'str | Path', *, path_or_id: 'str | Path | None' = None) -> 'Path'`

Explicit HOST inference merge/export through standard Transformers/PEFT. It may require full base weights/RAM; it is not a Blackhole training or exact-resume operation.

### `BlackholeModel.set_adapter(self, name: 'str') -> 'BlackholeModel'`

Select a previously registered adapter; inactive states are not materialized in the training graph.

## TokenizerHandle

Lazy tokenizer that only loads Transformers when notebook code needs it.

```python
TokenizerHandle(name_or_path: 'str', revision: 'str | None' = None, trust_remote_code: 'bool' = False, use_fast: 'bool' = True) -> None
```

### `TokenizerHandle.load(self) -> 'Any'`

TokenizerHandle lazy Transformers tokenizer load. Edits must be saved and bound through a fresh handle before isolated training.

### `TokenizerHandle.worker_loading_settings(self) -> 'dict[str, Any]'`

Serialize the pinned saved tokenizer identity for the existing worker; reject unsaved loaded/mutated handles rather than silently discard edits.

## SFTTrainer

Single recommended SFT coordinator. Automatically attaches an adapter if absent; prepares all normal data, delegates to the unchanged engine planner and preserves worker safety gates.

```python
SFTTrainer(*, model: 'BlackholeModel', dataset: 'Any' = None, train_dataset: 'Any' = None, eval_dataset: 'Any' = None, args: 'TrainingArguments | Mapping[str, Any] | Any | None' = None, tokenizer: 'TokenizerHandle | Any | None' = None, adapter_config: 'PEFTAdapterConfig | None' = None, rank: 'int | None' = None, alpha: 'int | None' = None, dropout: 'float | None' = None, target_modules: 'str | Sequence[str] | None' = None, bias: 'str | None' = None, use_rslora: 'bool | None' = None, use_dora: 'bool | None' = None, lora_plus_lr_ratio: 'float | None' = None, layers_to_transform: 'Sequence[int] | None' = None, layers_pattern: 'str | None' = None, output_dir: 'str | None' = None, backend: 'str | None' = None, data_config: 'DataConfig | None' = None, workspace: 'str | Path | None' = None, dataset_text_field: 'str | None' = None, formatting_func: 'Callable | None' = None, **training_kwargs: 'Any')
```

### `SFTTrainer.backend`

Advanced compatibility access; ordinary inspection never needs it.

### `SFTTrainer.compile(self, *, buckets: 'Sequence[CompileBucket | Mapping[str, Any] | Any] | None' = None) -> 'dict[str, Any]'`

Advanced existing source-bound compile/profile path, with isolated candidate training state and optional R/B/S/G buckets. This performs hardware work; CPU tests do not exercise it.

### `SFTTrainer.compile_cache(self) -> 'dict[str, Any]'`

List the ordinary Native engine's prepared request bindings, cached numerical graphs and optimized logical programs, local runtime builds, and available measured profiles. Listing is read-only and does not verify artifact compatibility or prove a future cache hit. An explicitly selected compatibility backend retains its existing profile inventory.

### `SFTTrainer.data_plan(self, *, cpu: 'bool' = True, max_records: 'int' = 1000)`

Default hardware-free inspection of the same preparation owner as train. Includes rendered examples, token/mask statistics and effective context. cpu=False is a deprecated engine-specific inspection.

### `SFTTrainer.execution_report(self)`

Return actual worker evidence separately from predictions: selected executor, plan, fallback and metrics path. Missing evidence stays not_reported; backend spelling never implies Resident or speed.

### `SFTTrainer.from_yaml(path, **overrides)`

Strict public YAML/JSON loading, also used by CLI. Reject unknown/duplicate keys and conflicting sources; resolve relative paths from the config directory.

### `SFTTrainer.plan(self) -> 'dict[str, Any]'`

Inspect existing static execution/memory selection. Analytical prediction is distinct from actual worker execution_report and measured performance.

### `SFTTrainer.preflight(self) -> 'dict[str, Any]'`

Prepare the canonical data bridge then run existing backend preflight. Engine/runtime requirements apply; no device execution is claimed by CPU tests.

### `SFTTrainer.prepare_data(self, *, tokenizer=None, dataset=None, split='train', **kwargs)`

Return the reusable PreparedData CPU plan. Trainer geometry/accumulation cannot be contradicted by per-call kwargs. Optional dataset/tokenizer override is explicit; no model weights/device are loaded.

### `SFTTrainer.preview(self, *, max_samples=1, max_tokens=64)`

Show bounded rendered examples with exact IDs, labels, padding and supervised-token flags. No hardware required.

### `SFTTrainer.save_adapter(self, path: 'str | Path', *, name: 'str | None' = None) -> 'Path'`

Save active trained adapter or copy a named inactive loaded adapter. Adapter-only save differs from optimizer/data-cursor checkpoint resume.

### `SFTTrainer.save_config(self, path: 'str | Path') -> 'Path'`

Atomically serialize the complete canonical YAML, selected tokenizer, adapter registry and data sources. Reject live callbacks/nonserializable iterators instead of silently losing behavior.

### `SFTTrainer.save_pretrained(self, path: 'str | Path') -> 'Path'`

Copy the completed run's standard PEFT adapter/tokenizer artifacts to a non-conflicting destination. Requires a completed result; this is not the full optimizer checkpoint.

### `SFTTrainer.smoke(self, steps: 'int | None' = None) -> 'Any'`

Use the same prepared training data with the existing short worker smoke. This can open hardware and is not a CPU preview or full qualification.

### `SFTTrainer.supports(*, model: 'Any', rank: 'int' = 8, batch_size: 'int' = 1, sequence_length: 'int' = 128, target_modules: 'str | Sequence[str]' = 'auto', adapter_type: 'str' = 'lora', feedforward_modules: 'str | Sequence[str]' = 'ia3_feedforward', use_rslora: 'bool' = False, use_dora: 'bool' = False, lora_dropout: 'float' = 0.0, lora_bias: 'str' = 'none', lora_plus_lr_ratio: 'float | None' = None, layers_to_transform: 'Sequence[int] | None' = None, precision: 'str' = 'bfloat16', revision: 'str | None' = None, trust_remote_code: 'bool' = False, memory_mode: 'str' = 'auto')`

Static architecture/geometry/target/memory prediction, not silicon or numerical acceptance. May need model metadata and runtime planner dependencies; never compiles a training job by itself.

### `SFTTrainer.train(self, *, resume_from_checkpoint: 'bool | str' = False, stop_after: 'int | None' = None) -> 'Any'`

Prepare data automatically and execute genuine updates. max_steps overrides epochs; optional stop_after and resume_from_checkpoint use existing checkpoint/optimizer/data-position guards. Reports actual worker path/fallback when available.

## AdapterConfig

Factory/type for the existing immutable LoRA and IA3 configurations.

```python
AdapterConfig(adapter_type='lora', **options)
```

### `AdapterConfig.from_dict(value)`

Alias of strict from_object for JSON/YAML mappings; no second parser.

### `AdapterConfig.from_object(value)`

Strict mapping/object construction with canonical alias normalization. Unknown mappings raise. Foreign Transformers TrainingArguments emit explicit unconsumed-option warnings.

## CompileBucket

One semantic R/B/S geometry to pre-profile on the attached P150a.

```python
CompileBucket(rank: 'int | None', batch_size: 'int', sequence_length: 'int', gradient_accumulation_steps: 'int' = 1) -> None
```

### `CompileBucket.from_object(value: 'CompileBucket | Mapping[str, Any] | Any') -> 'CompileBucket'`

Strict mapping/object construction with canonical alias normalization. Unknown mappings raise. Foreign Transformers TrainingArguments emit explicit unconsumed-option warnings.

### `CompileBucket.to_dict(self) -> 'dict[str, int | None]'`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## EpochSchedule

EpochSchedule(records: 'int', batch_size: 'int', gradient_accumulation_steps: 'int', num_train_epochs: 'int', microbatches_per_epoch: 'int', optimizer_steps_per_epoch: 'int', total_optimizer_steps: 'int', tail_batch_size: 'int', dropped_records_per_epoch: 'int', max_steps: 'int | None')

```python
EpochSchedule(records: 'int', batch_size: 'int', gradient_accumulation_steps: 'int', num_train_epochs: 'int', microbatches_per_epoch: 'int', optimizer_steps_per_epoch: 'int', total_optimizer_steps: 'int', tail_batch_size: 'int', dropped_records_per_epoch: 'int', max_steps: 'int | None') -> None
```

### `EpochSchedule.build(records, *, batch_size=1, gradient_accumulation_steps=1, num_train_epochs=1, max_steps=None, drop_last=False)`

EpochSchedule positive-integer arithmetic for unpacked/unbucketed records. Actual packed worker epoch counts take precedence.

### `EpochSchedule.to_dict(self)`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## resolve_dataset

Resolve local/Hugging Face sources while preserving in-memory datasets.

```python
resolve_dataset(source: 'Any', *, default_split: 'str' = 'train') -> 'Any'
```

## ChatTemplate

ChatTemplate(source: 'str', name: 'str', eos: 'str | None' = None, max_output_chars: 'int' = 2000000)

```python
ChatTemplate(source: 'str', name: 'str', eos: 'str | None' = None, max_output_chars: 'int' = 2000000) -> None
```

### `ChatTemplate.fingerprint`

Stable content/processing identity of the enclosing source, template, recipe or prepared plan. Changed identities invalidate incompatible caches/cursors.

### `ChatTemplate.render(self, messages, tokenizer, *, tools=None, add_generation_prompt=False, continue_final_message=False, **kwargs)`

ChatTemplate rendering with explicit generation prompt/continuation/tool/template arguments. BOS/EOT/EOS semantics belong to the actual template.

## DataRecipe

DataRecipe(definition: 'dict', base_dir: 'Path' = PosixPath('.'))

```python
DataRecipe(definition: 'dict', base_dir: 'Path' = PosixPath('.')) -> None
```

### `DataRecipe.dataset(self, *, callbacks=None)`

Execute recipe source/document/mixing/transformation operations lazily. Named callbacks must be supplied explicitly.

### `DataRecipe.export(self, path, **kwargs)`

Atomic bounded output to a supported text/columnar/Hub format. Existing outputs require explicit overwrite permission; interruption leaves prior published output valid.

### `DataRecipe.fingerprint`

Stable content/processing identity of the enclosing source, template, recipe or prepared plan. Changed identities invalidate incompatible caches/cursors.

### `DataRecipe.from_file(path)`

Load a versioned JSON/YAML data recipe with relative-source resolution and safe validation.

### `DataRecipe.prepare(self, tokenizer=None, **kwargs)`

Apply the same shared preparation owner to a recipe/dataset using its explicit config and tokenizer.

### `DataRecipe.preview(self, count=3)`

Show bounded rendered examples with exact IDs, labels, padding and supervised-token flags. No hardware required.

## Document

Document(text: 'str', source: 'str', metadata: 'dict' = <factory>)

```python
Document(text: 'str', source: 'str', metadata: 'dict' = <factory>) -> None
```

## HTTPTextProvider

Optional generic HTTPS text-provider adapter. The caller supplies endpoint/auth/model contract; no paid provider was invoked in tests.

```python
HTTPTextProvider(endpoint, *, request_builder, response_parser, headers=None, timeout=60)
```

## Message

Message(role: 'str', content: 'str', channel: 'str | None' = None, metadata: 'dict' = <factory>)

```python
Message(role: 'str', content: 'str', channel: 'str | None' = None, metadata: 'dict' = <factory>) -> None
```

### `Message.to_dict(self)`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## PreparedData

One public CPU preparation plan, usable independently or via TTTrainer.

Resume replays deterministic bounded transforms to the saved consumer cursor
and verifies the entire consumed prefix. This is O(cursor) CPU work, O(1)
dataset memory; it never persists live generator/thread state.

```python
PreparedData(dataset, tokenizer, config=None, *, max_seq_length=None, batch_size=1, gradient_accumulation_steps=1, shuffle=False, drop_last=None, sample_limit=None, token_limit=None)
```

### `PreparedData.as_training_dataset(self, *, max_samples=None)`

Bridge supported prepared samples to the existing worker input. Reject isolated packing/unsupported streams; preserve a preparation fingerprint in every row.

### `PreparedData.batches(self, *, epoch=None, state=None)`

Return a closeable consumer cursor over CPU batches. Supports exact saved-state replay with full consumed-prefix verification.

### `PreparedData.cache(self, directory, *, max_bytes=1073741824)`

Bounded process-locked content-checked JSONL cache; atomic publication and quota validation. No unbounded auto eviction or deletion of unrelated artifacts.

### `PreparedData.contract`

Complete CPU preparation identity: source, tokenizer/template/config/code/dependencies, geometry, ordering and limits. It is not a numerical device qualification manifest.

### `PreparedData.export(self, path, *, max_bytes=1073741824, overwrite=False)`

Atomic bounded output to a supported text/columnar/Hub format. Existing outputs require explicit overwrite permission; interruption leaves prior published output valid.

### `PreparedData.fingerprint`

Stable content/processing identity of the enclosing source, template, recipe or prepared plan. Changed identities invalidate incompatible caches/cursors.

### `PreparedData.inspect(self, **kwargs)`

Bounded schema/render/token/mask/length/composition/resource inspection of a PreparedData plan. Diagnostic CPU throughput is distinct from model training speed.

### `PreparedData.samples(self, *, epoch=0)`

Lazily normalize/tokenize/split source rows with bounded ordered workers and explicit sample/token limits; epoch controls seeded order.

### `PreparedData.validate_engine(self, capabilities=())`

Check explicit capability names (pretokenized labels, isolated block-causal segments, dynamic sequence geometry and physical batches). Raise EngineIntegrationError for any missing capability; never silently change masks/positions.

## SyntheticConfig

SyntheticConfig(task: 'str' = 'qa', seed: 'int' = 3407, retries: 'int' = 2, retry_backoff: 'float' = 1.0, requests_per_minute: 'float' = 60, batch_size: 'int' = 1, max_records: 'int' = 1000, provider_identity: 'str' = 'custom-callback-v1', failure_policy: 'str' = 'error', schema: 'dict | None' = None)

```python
SyntheticConfig(task: 'str' = 'qa', seed: 'int' = 3407, retries: 'int' = 2, retry_backoff: 'float' = 1.0, requests_per_minute: 'float' = 60, batch_size: 'int' = 1, max_records: 'int' = 1000, provider_identity: 'str' = 'custom-callback-v1', failure_policy: 'str' = 'error', schema: 'dict | None' = None) -> None
```

## TextBatch

TextBatch(input_ids: 'list[list[int]]', labels: 'list[list[int]]', attention_mask: 'list[list[int]]', position_ids: 'list[list[int]]', segment_ids: 'list[list[int]]', provenance: 'list', lengths: 'list[int]', optimizer_step: 'int', accumulation_index: 'int', boundary: 'str')

```python
TextBatch(input_ids: 'list[list[int]]', labels: 'list[list[int]]', attention_mask: 'list[list[int]]', position_ids: 'list[list[int]]', segment_ids: 'list[list[int]]', provenance: 'list', lengths: 'list[int]', optimizer_step: 'int', accumulation_index: 'int', boundary: 'str') -> None
```

### `TextBatch.attention_allowed(self, batch, query, key)`

Compact causal/block-causal mask predicate; never allocates S×S.

### `TextBatch.to_dict(self)`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## TextDataset

Lazy repeatable rows with composable processing identities.

Iterators are accepted, but explicitly non-replayable. Use a factory with
source_id/version for exact resume, or write a bounded on-disk JSONL cache.

```python
TextDataset(factory: 'Callable[[], Iterable]', fingerprint: 'Any', *, replayable=True, count=None, composition=None, finite=None)
```

### `TextDataset.count_records(self, limit=None)`

Count records with bounded RAM, optionally capped. It can still traverse the source; it is not free metadata for unknown streams.

### `TextDataset.deduplicate(self, *, columns=None, normalize=None, fingerprint=None, directory=None, max_index_bytes=1073741824)`

Explicit exact/configurable deduplication with bounded disk-backed keys and stable normalization identity.

### `TextDataset.export(self, path, *, format=None, max_bytes=1073741824, overwrite=False)`

Atomic bounded output to a supported text/columnar/Hub format. Existing outputs require explicit overwrite permission; interruption leaves prior published output valid.

### `TextDataset.extend_conversations(self, group_size=2, *, seed=None, config=None)`

Optional deterministic grouping/extension of conversations. Disabled unless called; content/order semantics are validated.

### `TextDataset.filter(self, predicate, *, fingerprint=None)`

Lazy deterministic filtering with an explicit predicate fingerprint; dropped rows are excluded rather than called trained examples.

### `TextDataset.fingerprint`

Stable content/processing identity of the enclosing source, template, recipe or prepared plan. Changed identities invalidate incompatible caches/cursors.

### `TextDataset.map(self, function, *, fingerprint=None)`

Lazy row transformation. A stable fingerprint version is mandatory for custom Python callables.

### `TextDataset.rename_columns(self, mapping)`

Explicit column renaming with preserved source/processing identity.

### `TextDataset.sample(self, probability, *, seed=3407)`

Seeded probability sampling without silently changing the original source object.

### `TextDataset.sample_n(self, count, *, seed=3407)`

Seeded bounded reservoir sample of a requested size; useful for representative subsets.

### `TextDataset.select_columns(self, columns)`

Select named columns explicitly while retaining provenance; this is an intentional transformation, not silent schema loss.

### `TextDataset.shuffle(self, seed=3407, buffer_size=1024)`

Deterministic bounded-buffer shuffle controlled by seed and buffer size. Streaming and full-materialization random permutations are distinct contracts.

### `TextDataset.split(self, fractions=(0.8, 0.1, 0.1), *, seed=3407, group_by=None)`

Seeded train/validation/test views; group_by enables source/document-aware leakage prevention.

### `TextDataset.take(self, n)`

Bound a source to its first n records, retaining source identity and lazy behavior.

### `TextDataset.to_huggingface(self, *, streaming=True, cache_dir=None, max_bytes=1073741824)`

Convert to HF IterableDataset or bounded materialized Dataset; materialization requires explicit cache/disk limits where needed.

## TextRecord

TextRecord(messages: 'tuple[Message, ...]' = (), text: 'str | None' = None, tokens: 'dict | None' = None, provenance: 'dict' = <factory>, original: 'dict' = <factory>, format: 'str' = 'text', completion_start: 'int | None' = None)

```python
TextRecord(messages: 'tuple[Message, ...]' = (), text: 'str | None' = None, tokens: 'dict | None' = None, provenance: 'dict' = <factory>, original: 'dict' = <factory>, format: 'str' = 'text', completion_start: 'int | None' = None) -> None
```

### `TextRecord.to_dict(self)`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## TokenizedSample

TokenizedSample(input_ids: 'list[int]', labels: 'list[int]', attention_mask: 'list[int]', position_ids: 'list[int] | None' = None, segment_ids: 'list[int] | None' = None, provenance: 'Any' = <factory>, metadata: 'dict' = <factory>)

```python
TokenizedSample(input_ids: 'list[int]', labels: 'list[int]', attention_mask: 'list[int]', position_ids: 'list[int] | None' = None, segment_ids: 'list[int] | None' = None, provenance: 'Any' = <factory>, metadata: 'dict' = <factory>) -> None
```

### `TokenizedSample.to_dict(self)`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

### `TokenizedSample.validate(self)`

Validate token-array lengths, integer values, attention/positions and label padding. Invalid explicit labels are rejected.

## chunk_document

Paragraph/heading-aware bounded character chunks with exact source spans and optional overlap.

```python
chunk_document(document, *, max_chars=4000, overlap_chars=0)
```

## clean_text

Explicit Unicode/control/whitespace normalization; defaults preserve meaningful text structure.

```python
clean_text(text, *, unicode_form='NFC', strip_controls=True, collapse_spaces=False)
```

## combine_conversations

Join compatible canonical conversations without silently flattening tool/channel metadata.

```python
combine_conversations(records, *, max_turns=None)
```

## concatenate

Sequentially concatenate supported sources with composition/provenance identities; does not copy model weights or eagerly materialize all rows.

```python
concatenate(*datasets)
```

## convert_record

Convert schemas; reject potentially lossy conversion unless explicitly allowed. Returns converted data with conversion diagnostics.

```python
convert_record(record, target='messages', *, allow_lossy=False)
```

## detect_format

Detect a supported row schema or raise on ambiguous input; explicit DataConfig.format can override intentionally.

```python
detect_format(row, *, messages_field='messages', text_field='text', prompt_field='prompt', response_field='response')
```

## documents_dataset

Lazy cleaning/chunking of document paths into attributed text rows; configure chunking/cleaning dictionaries explicitly.

```python
documents_dataset(paths, *, chunking=None, cleaning=None, max_file_bytes=67108864)
```

## extract_documents

Optional CPU extraction for TXT/Markdown/HTML/PDF/DOCX/CSV/Excel. No OCR or invented inaccessible content; file size limits and dependency errors are explicit.

```python
extract_documents(path, *, max_file_bytes=67108864, cleaning=None)
```

## generate_synthetic

Optional bounded text-only QA/instruction/reformat/schema generation through a caller-supplied generator, with retry/rate/schema/dedup/provenance handling. Never invoked by ordinary data preparation.

```python
generate_synthetic(dataset, generator: 'Callable', config=None, *, validator=None)
```

## get_chat_template

Prefer the tokenizer's actual native template. Named/custom replacement requires explicit override; unknown names and unsafe/ambiguous templates fail.

```python
get_chat_template(tokenizer, name=None, *, override=False, tools=None)
```

## inspect_dataset

Inspect a PreparedData plan without device access; reports sample scope and malformed/fully-masked records honestly.

```python
inspect_dataset(plan, *, max_records=1000, preview=2, preview_tokens_limit=64, step_latency_seconds=None, count_records=False)
```

## interleave

Seeded weighted mixing with explicit exhaustion/repeat bounds. Repetition requires replayable sources and max_records; weights are validated.

```python
interleave(datasets, *, weights=None, seed=3407, stopping='all_exhausted', repeat=False, max_records=None)
```

## list_chat_templates

Return the frozen registry's 59 actual names/aliases. Aliases are not separate model-family numerical qualifications.

```python
list_chat_templates()
```

## load_dataset

Lazy source ingestion for Hub/Datasets, lists, dictionaries, iterables, sharded/directories, compressed text and optional formats. Use DatasetSource for pinned config/revision/split. One-shot iterators cannot provide exact multi-epoch replay without persistence.

```python
load_dataset(source, *, split='train', revision=None, name=None, data_files=None, streaming=True, format=None, encoding='utf-8', reader=None, source_id=None, on_error='raise')
```

## measure_batches

Measure actual CPU packing/padding/batch token counts for a bounded number of batches. Does not benchmark accelerator training.

```python
measure_batches(plan, *, max_batches=100)
```

## normalize_record

Losslessly normalize raw/instruction/chat/tool/reasoning/pretokenized schemas to TextRecord with ordered Message values and original provenance.

```python
normalize_record(row, config=None, *, provenance=None, schema=None)
```

## prepare_data

Return the reusable PreparedData CPU plan. Trainer geometry/accumulation cannot be contradicted by per-call kwargs. Optional dataset/tokenizer override is explicit; no model weights/device are loaded.

```python
prepare_data(dataset, tokenizer, config=None, **kwargs)
```

## preview_tokens

List per-token index, ID, string, label, attention and supervision flag. The unpredicted first label is not counted as supervised.

```python
preview_tokens(sample, tokenizer)
```

## register_reader

Register a user source reader; names cannot be overwritten unless explicitly requested. Stable source_id is required for deterministic preparation.

```python
register_reader(name: 'str', reader: 'Callable', *, replace=False)
```

## render_record

Render canonical conversation text with training/inference generation-prefix options, tools, roles and channels. No device/tokenizer mutation is implied.

```python
render_record(record, tokenizer, config, *, inference=False, continue_final_message=False)
```

## split_leakage

Compare train/validation normalized sample identities within explicit bounds. Unknown/uninspected tails are not claimed leakage-free.

```python
split_leakage(datasets, *, group_by=None, max_records=10000)
```

## tokenize_record

Generate unshifted IDs/labels/masks with precise token boundaries. Preserve explicit labels; -100 masks ignored targets. The model performs causal shifting exactly once.

```python
tokenize_record(row, tokenizer, config)
```

## tokenizer_identity

Hash tokenizer vocabulary/backend, special tokens, template, added tokens and relevant settings; catches materially different tokenization contracts.

```python
tokenizer_identity(tokenizer)
```

## TrainingArguments

Transformers-like SFT arguments with Blackhole-specific safety controls.

```python
TrainingArguments(output_dir: 'str', run_name: 'str | None' = None, num_train_epochs: 'int' = 1, max_steps: 'int | None' = None, per_device_train_batch_size: 'int' = 1, gradient_accumulation_steps: 'int' = 1, gradient_checkpointing: 'bool' = False, learning_rate: 'float' = 0.0002, weight_decay: 'float' = 0.0, adam_beta1: 'float' = 0.9, adam_beta2: 'float' = 0.999, adam_epsilon: 'float' = 1e-08, max_grad_norm: 'float | None' = None, max_seq_length: 'int | None' = None, dtype: 'str' = 'bfloat16', optim: 'str' = 'adamw_torch', backend: 'str' = 'auto', optimizer_layout: 'str' = 'auto', optimizer_pack_bytes: 'int' = 1048576, optimizer_packing_strategy: 'str' = 'contiguous', execution_graph_layout: 'str' = 'auto', lr_scheduler_type: 'str' = 'constant', warmup_steps: 'int' = 0, warmup_ratio: 'float' = 0.0, logging_steps: 'int' = 10, eval_steps: 'int' = 250, eval_strategy: 'str' = 'auto', eval_on_start: 'bool' = True, eval_on_end: 'bool' = True, max_eval_batches: 'int | None' = None, dataloader_drop_last: 'bool' = False, save_strategy: 'str' = 'none', save_steps: 'int' = 250, save_optimizer_state: 'bool' = True, keep_last_checkpoints: 'int' = 3, compile_cache_dir: 'str | None' = None, runtime_mode: 'str' = 'isolated', audit_training_state: 'bool' = False, profile_product_boundaries: 'bool' = False, profile_device_memory: 'bool' = False, memory_mode: 'str' = 'auto', experimental_fx_fusion: 'bool' = False, verbose: 'bool' = False, seed: 'int' = 3407, auto_smoke: 'bool' = True, smoke_steps: 'int' = 2, auto_tune: 'bool' = False, auto_tune_warmup_steps: 'int' = 4, auto_tune_measurement_steps: 'int' = 20, auto_tune_max_candidates: 'int' = 4, auto_tune_qualification_oracle: 'bool' = False) -> None
```

### `TrainingArguments.from_dict(value)`

Alias of strict from_object for JSON/YAML mappings; no second parser.

### `TrainingArguments.from_object(value: 'TrainingArguments | Mapping[str, Any] | Any') -> 'TrainingArguments'`

Strict mapping/object construction with canonical alias normalization. Unknown mappings raise. Foreign Transformers TrainingArguments emit explicit unconsumed-option warnings.

### `TrainingArguments.replace(self, **updates)`

Return a validated configuration copy, preserving explicit-option intent and normalized aliases. Prefer this helper to hand-editing frozen configs.

### `TrainingArguments.to_dict(self) -> 'dict[str, Any]'`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## DataConfig

Dataset schema and completion-loss behavior.

```python
DataConfig(format: 'str' = 'auto', messages_field: 'str' = 'messages', prompt_field: 'str' = 'prompt', response_field: 'str' = 'response', text_field: 'str' = 'text', system_prompt: 'str | None' = None, assistant_only_loss: 'bool' = True, chat_template_enable_thinking: 'bool' = False, text_transform: 'str' = 'none', truncation: 'bool' = True, packing: 'bool | str' = 'auto', append_eos_token: 'bool' = True, sequence_bucketing: 'bool | str' = 'auto', sequence_buckets: 'Sequence[int] | None' = None, tokenization_workers: 'int | str' = 'auto', dataloader_workers: 'int | str' = 'auto', prefetch_batches: 'int' = 2, chat_template: 'str | None' = None, template_override: 'bool' = False, template_kwargs: 'Mapping[str, Any]' = <factory>, column_mapping: 'Mapping[str, str]' = <factory>, role_aliases: 'Mapping[str, str]' = <factory>, channel_aliases: 'Mapping[str, str]' = <factory>, loss: 'str | None' = None, assistant_turns: 'str' = 'all', reasoning_loss: 'bool' = True, reasoning_delimiters: 'Sequence[str]' = ('<think>', '</think>'), supervise_end_of_message: 'bool' = True, exclude_roles: 'Sequence[str]' = (), exclude_token_sequences: 'Sequence[Sequence[int]]' = (), fully_masked: 'str' = 'error', padding: 'str' = 'fixed', pad_to_multiple_of: 'int' = 32, packing_strategy: 'str | None' = None, packing_boundary: 'str' = 'isolated', packing_buffer_size: 'int' = 256, truncation_side: 'str' = 'right', long_documents: 'str' = 'truncate', window_stride: 'int | None' = None, shuffle_buffer_size: 'int' = 1024, seed: 'int' = 3407, max_record_chars: 'int' = 2000000, max_messages: 'int' = 1024, sample_limit: 'int | None' = None, eval_sample_limit: 'int | None' = None, invalid_records: 'str' = 'error', position_policy: 'str' = 'reset', max_seq_length: 'int | None' = None, drop_last: 'bool | None' = None, formatting_func: 'Any' = None, formatting_id: 'str | None' = None) -> None
```

### `DataConfig.from_dict(value)`

Alias of strict from_object for JSON/YAML mappings; no second parser.

### `DataConfig.from_object(value)`

Strict mapping/object construction with canonical alias normalization. Unknown mappings raise. Foreign Transformers TrainingArguments emit explicit unconsumed-option warnings.

### `DataConfig.prepare(self, dataset, tokenizer, **kwargs)`

Apply the same shared preparation owner to a recipe/dataset using its explicit config and tokenizer.

### `DataConfig.replace(self, **updates)`

Return a validated configuration copy, preserving explicit-option intent and normalized aliases. Prefer this helper to hand-editing frozen configs.

### `DataConfig.requires_cpu_preparation`

Legacy defaults keep their exact historical worker contract.

### `DataConfig.to_dict(self)`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## LoRAConfig

Portable LoRA topology, independent of the execution backend.

```python
LoRAConfig(r: 'int' = 8, lora_alpha: 'int' = 16, target_modules: 'str | Sequence[str]' = 'auto', lora_dropout: 'float' = 0.0, bias: 'str' = 'none', modules_to_save: 'Sequence[str] | None' = None, use_rslora: 'bool' = False, use_dora: 'bool' = False, lora_plus_lr_ratio: 'float | None' = None, layers_to_transform: 'Sequence[int] | None' = None, layers_pattern: 'str | None' = None, init_lora_weights: 'bool | str' = True, backend: 'str' = 'auto', resident_full_mlp_backward: 'bool' = False, resident_output_attention_backward: 'bool' = False, scalable_full_projection: 'bool' = False, scalable_projection_strict: 'bool' = False) -> None
```

### `LoRAConfig.for_layer_range(start: 'int', stop: 'int', **kwargs: 'Any') -> 'LoRAConfig'`

Create a half-open [start,stop) layer selection using the same adapter config validation.

### `LoRAConfig.from_dict(value)`

Alias of strict from_object for JSON/YAML mappings; no second parser.

### `LoRAConfig.from_object(value)`

Strict mapping/object construction with canonical alias normalization. Unknown mappings raise. Foreign Transformers TrainingArguments emit explicit unconsumed-option warnings.

### `LoRAConfig.replace(self, **updates)`

Return a validated configuration copy, preserving explicit-option intent and normalized aliases. Prefer this helper to hand-editing frozen configs.

### `LoRAConfig.to_dict(self)`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## IA3Config

Portable (IA)³ topology using canonical projection roles.

The default ``ia3`` target policy resolves to separate K/V projections
plus the architecture's MLP down projection.  Fused-QKV architectures are
rejected because scaling the whole fused output would also alter Q and is
not equivalent to the published IA3 semantics.

```python
IA3Config(target_modules: 'str | Sequence[str]' = 'ia3', feedforward_modules: 'str | Sequence[str]' = 'ia3_feedforward', modules_to_save: 'Sequence[str] | None' = None, init_ia3_weights: 'bool' = True, layers_to_transform: 'Sequence[int] | None' = None, layers_pattern: 'str | None' = None, backend: 'str' = 'auto') -> None
```

### `IA3Config.for_layer_range(start: 'int', stop: 'int', **kwargs: 'Any') -> 'IA3Config'`

Create a half-open [start,stop) layer selection using the same adapter config validation.

### `IA3Config.from_dict(value)`

Alias of strict from_object for JSON/YAML mappings; no second parser.

### `IA3Config.from_object(value)`

Strict mapping/object construction with canonical alias normalization. Unknown mappings raise. Foreign Transformers TrainingArguments emit explicit unconsumed-option warnings.

### `IA3Config.replace(self, **updates)`

Return a validated configuration copy, preserving explicit-option intent and normalized aliases. Prefer this helper to hand-editing frozen configs.

### `IA3Config.to_dict(self)`

Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

## CPU batch cursor returned by PreparedData.batches

Use `with plan.batches() as cursor:`. `next(cursor)` returns TextBatch containing IDs, labels, attention, positions, segment IDs, lengths and provenance. `cursor.state_dict()` records epoch, batch cursor, processing fingerprint, accumulation index and consumed-prefix hash. `cursor.save(path)` publishes it atomically; `plan.batches(state=state)` verifies and replays to the exact next batch. `cursor.close()` retires bounded producers. One-shot sources require persistence for replay; no optimizer state is stored in this CPU cursor.

## Template registry: all implemented names and aliases

`alpaca`, `chatml`, `gemma`, `gemma-3`, `gemma-3n`, `gemma-4`, `gemma-4-thinking`, `gemma2`, `gemma3`, `gemma3n`, `gemma4`, `gemma4-thinking`, `gpt-oss`, `gptoss`, `lfm-2`, `lfm-2.5`, `lfm2`, `lfm2.5`, `llama`, `llama-2`, `llama-3`, `llama-3.1`, `llama-3.2`, `llama-3.3`, `llama-31`, `llama-32`, `llama-33`, `llama2`, `llama3`, `llama3.1`, `llama3.2`, `llama3.3`, `mistral`, `phi-3`, `phi-3.5`, `phi-35`, `phi-4`, `phi3`, `phi3.5`, `phi4`, `qwen-2.5`, `qwen-2.5-coder`, `qwen-25`, `qwen-25-coder`, `qwen-3`, `qwen2.5`, `qwen2.5-coder`, `qwen25`, `qwen25-coder`, `qwen3`, `qwen3-instruct`, `qwen3-thinking`, `starling`, `unsloth`, `vicuna`, `vicuna old`, `vicuna_old`, `yi-chat`, `zephyr`

The tokenizer's actual native template always has priority unless replacement is explicit. Family names do not imply identical special tokens, numerical paths or device support. These are text template implementations tested with frozen tokenizer/golden fixtures.

## Legacy and advanced public entries

| Name | Status / behavior |
|---|---|
| `APICompatibilityWarning` | Advanced/compatibility API; existing execution/qualification restrictions apply; `api_config.APICompatibilityWarning` |
| `AdapterConfig` | Recommended primary API; `config.AdapterConfig` |
| `CompileBucket` | Advanced/compatibility API; existing execution/qualification restrictions apply; `config.CompileBucket` |
| `DataConfig` | Recommended primary API; `config.DataConfig` |
| `IA3Config` | Recommended primary API; `config.IA3Config` |
| `LoRAConfig` | Recommended primary API; `config.LoRAConfig` |
| `PEFTAdapterConfig` | Advanced/compatibility API; existing execution/qualification restrictions apply; `config.PEFTAdapterConfig` |
| `SFTConfig` | Advanced/compatibility API; existing execution/qualification restrictions apply; `config.SFTConfig` |
| `TrainingArguments` | Recommended primary API; `config.TrainingArguments` |
| `EpochSchedule` | Advanced/compatibility API; existing execution/qualification restrictions apply; `training_control.EpochSchedule` |
| `SupportResult` | Advanced/compatibility API; existing execution/qualification restrictions apply; `capabilities.SupportResult` |
| `AdapterInfo` | Advanced/compatibility API; existing execution/qualification restrictions apply; `adapters.AdapterInfo` |
| `inspect_adapter` | Advanced/compatibility API; existing execution/qualification restrictions apply; `adapters.inspect_adapter` |
| `merge_adapter` | Advanced/compatibility API; existing execution/qualification restrictions apply; `adapters.merge_adapter` |
| `DatasetSource` | Advanced/compatibility API; existing execution/qualification restrictions apply; `data.DatasetSource` |
| `RuntimeEnvironment` | Advanced/compatibility API; existing execution/qualification restrictions apply; `environment.RuntimeEnvironment` |
| `AdapterPlan` | Advanced/compatibility API; existing execution/qualification restrictions apply; `model.AdapterPlan` |
| `BlackholeModel` | Advanced/compatibility API; existing execution/qualification restrictions apply; `model.BlackholeModel` |
| `FastLanguageModel` | Advanced/compatibility API; existing execution/qualification restrictions apply; `model.FastLanguageModel` |
| `FastTTModel` | Recommended primary API; `model.FastTTModel` |
| `TokenizerHandle` | Recommended primary API; `model.TokenizerHandle` |
| `TTCompileError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTCompileError` |
| `TTDependencyError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTDependencyError` |
| `TTDeviceError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTDeviceError` |
| `TTFinetuneError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTFinetuneError` |
| `TTInvalidLoRATargetError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTInvalidLoRATargetError` |
| `TTOutOfMemoryError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTOutOfMemoryError` |
| `TTRuntimeError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTRuntimeError` |
| `TTUnsupportedGeometryError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTUnsupportedGeometryError` |
| `TTUnsupportedModelError` | Advanced/compatibility API; existing execution/qualification restrictions apply; `errors.TTUnsupportedModelError` |
| `build_token_foundation` | Advanced/compatibility API; existing execution/qualification restrictions apply; `foundation.build_token_foundation` |
| `AdapterStage` | Advanced/compatibility API; existing execution/qualification restrictions apply; `multi_adapter.AdapterStage` |
| `MultiAdapterSFTTrainer` | Advanced/compatibility API; existing execution/qualification restrictions apply; `multi_adapter.MultiAdapterSFTTrainer` |
| `MultiAdapterTrainResult` | Advanced/compatibility API; existing execution/qualification restrictions apply; `multi_adapter.MultiAdapterTrainResult` |
| `TokenWarmupConfig` | Advanced/compatibility API; existing execution/qualification restrictions apply; `multi_adapter.TokenWarmupConfig` |
| `SFTTrainer` | Recommended primary API; `trainer.SFTTrainer` |
| `TTTrainer` | Advanced/compatibility API; existing execution/qualification restrictions apply; `trainer.TTTrainer` |
| `TextDataset` | Retained compatibility/data export; see canonical data namespace; `text_data.TextDataset` |
| `load_dataset` | Retained compatibility/data export; see canonical data namespace; `text_data.load_dataset` |
| `register_reader` | Retained compatibility/data export; see canonical data namespace; `text_data.register_reader` |
| `concatenate` | Retained compatibility/data export; see canonical data namespace; `text_data.concatenate` |
| `interleave` | Retained compatibility/data export; see canonical data namespace; `text_data.interleave` |
| `TextRecord` | Retained compatibility/data export; see canonical data namespace; `text_data.TextRecord` |
| `Message` | Retained compatibility/data export; see canonical data namespace; `text_data.Message` |
| `normalize_record` | Retained compatibility/data export; see canonical data namespace; `text_data.normalize_record` |
| `detect_format` | Retained compatibility/data export; see canonical data namespace; `text_data.detect_format` |
| `convert_record` | Retained compatibility/data export; see canonical data namespace; `text_data.convert_record` |
| `combine_conversations` | Retained compatibility/data export; see canonical data namespace; `text_data.combine_conversations` |
| `get_chat_template` | Retained compatibility/data export; see canonical data namespace; `text_data.get_chat_template` |
| `list_chat_templates` | Retained compatibility/data export; see canonical data namespace; `text_data.list_chat_templates` |
| `render_record` | Retained compatibility/data export; see canonical data namespace; `text_data.render_record` |
| `prepare_data` | Retained compatibility/data export; see canonical data namespace; `text_data.prepare_data` |
| `PreparedData` | Retained compatibility/data export; see canonical data namespace; `text_data.PreparedData` |
| `inspect_dataset` | Retained compatibility/data export; see canonical data namespace; `text_data.inspect_dataset` |
| `measure_batches` | Retained compatibility/data export; see canonical data namespace; `text_data.measure_batches` |
| `split_leakage` | Retained compatibility/data export; see canonical data namespace; `text_data.split_leakage` |
| `preview_tokens` | Retained compatibility/data export; see canonical data namespace; `text_data.preview_tokens` |
| `documents_dataset` | Retained compatibility/data export; see canonical data namespace; `text_data.documents_dataset` |
| `extract_documents` | Retained compatibility/data export; see canonical data namespace; `text_data.extract_documents` |
| `chunk_document` | Retained compatibility/data export; see canonical data namespace; `text_data.chunk_document` |
| `DataRecipe` | Retained compatibility/data export; see canonical data namespace; `text_data.DataRecipe` |
| `SyntheticConfig` | Retained compatibility/data export; see canonical data namespace; `text_data.SyntheticConfig` |
| `generate_synthetic` | Retained compatibility/data export; see canonical data namespace; `text_data.generate_synthetic` |

## Older foundation/stage APIs and result schemas

### `AdapterStage` (`multi_adapter.py`)

Existing advanced metadata/execution helper. Invoke explicitly; it is not part of ordinary CPU dataset preparation.

- `name: str` — `required/result field`. Optional Hub dataset configuration name; on AdapterStage this is a unique output/stage identity.
- `train_file: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `eval_file: str | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `max_seq_length: int` — `256`. Positive effective logical sequence length (>=2) or None to inherit. Canonical data setting is DataConfig; an explicitly different model/training/data value raises. Saved canonical YAML stores it once in data.
- `output_subdir: str | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `train_samples: int | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `eval_samples: int | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.

### `TokenWarmupConfig` (`multi_adapter.py`)

Existing advanced metadata/execution helper. Invoke explicitly; it is not part of ordinary CPU dataset preparation.

- `initialized_model: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `warmed_model: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `token_contract: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `output_dir: str` — `required/result field`. Run output/checkpoint/metrics directory. Required on TrainingArguments; the trainer shorthand defaults to ./tt-output. Existing completed artifacts are never silently overwritten.
- `learning_rate: float` — `5e-05`. Finite positive optimizer learning rate. Shared with the existing AdamW implementation and optional LoRA+ parameter groups.
- `batch_size: int` — `8`. Positive physical batch/microbatch size for the enclosing CPU/bucket configuration. SyntheticConfig uses it as provider request batch size.
- `max_seq_length: int` — `256`. Positive effective logical sequence length (>=2) or None to inherit. Canonical data setting is DataConfig; an explicitly different model/training/data value raises. Saved canonical YAML stores it once in data.
- `train_samples_per_stage: int | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `eval_samples_per_stage: int | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `max_steps: int | None` — `None`. Positive total optimizer-update limit or None. Overrides epoch-derived stopping and can repeat a finite dataset; not a microbatch count.
- `dtype: str` — `'torch.bfloat16'`. BF16 base models only: bfloat16, bf16 or torch.bfloat16. Internal FP32 adapter, optimizer, gradient and promoted operations retain their original contracts.
- `gradient_accumulation_steps: int` — `1`. Positive integer microbatches per optimizer update. A final short accumulation window uses its actual count; no fake examples.
- `gradient_checkpointing: bool` — `False`. Request the existing qualified rematerialization policy. This is a planner preference, not permission to alter arithmetic or claim a different execution owner.
- `num_train_epochs: int` — `1`. Positive whole dataset passes; default 1. Whole-valued floats such as 3.0 normalize to int. An explicit max_steps takes precedence.
- `weight_decay: float` — `0.0`. Finite nonnegative AdamW decoupled weight decay; not folded into gradient loss.
- `adam_beta1: float` — `0.9`. AdamW first-moment coefficient in (0,1). Preserve it and its state on exact resume.
- `adam_beta2: float` — `0.999`. AdamW second-moment coefficient in (0,1). Preserve it and its state on exact resume.
- `adam_epsilon: float` — `1e-08`. Finite positive AdamW denominator epsilon. Precision/order remain engine-owned.
- `max_grad_norm: float | None` — `None`. Positive clipping threshold or None to disable clipping explicitly. No silent clipping changes or replaced numerical owners.
- `lr_scheduler_type: str` — `'constant'`. constant, constant_with_warmup, linear, cosine, cosine_with_restarts or polynomial. Uses actual planned optimizer updates.
- `warmup_steps: int` — `0`. Nonnegative warmup updates. A positive value takes precedence over warmup_ratio under the existing scheduler contract.
- `warmup_ratio: float` — `0.0`. Fraction in [0,1] of planned optimizer updates, used when warmup_steps is zero.
- `run_final_validation: bool` — `True`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `token_row_mode: str` — `'joint'`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.

### `MultiAdapterTrainResult` (`multi_adapter.py`)

Existing advanced metadata/execution helper. Invoke explicitly; it is not part of ordinary CPU dataset preparation.

- `run_name: str` — `required/result field`. Optional readable run name; None lets the worker derive it. Does not select kernels or model semantics.
- `foundation_dir: Path` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `adapter_dirs: dict[str, Path]` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `manifest_path: Path` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `run_log: Path` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `artifacts: dict` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.

### `MultiAdapterSFTTrainer` (`multi_adapter.py`)

Retained legacy shared-foundation/stage coordinator. Not an alternative ordinary SFT implementation. Unsupported modern settings fail instead of being ignored.

- `MultiAdapterSFTTrainer.manifest`: Render the legacy coordinator's explicit foundation/stage plan; does not execute training.
- `MultiAdapterSFTTrainer.save_manifest`: Save the legacy coordinator manifest; runtime execution remains an explicit train/preflight operation.
- `MultiAdapterSFTTrainer.preflight`: Prepare the canonical data bridge then run existing backend preflight. Engine/runtime requirements apply; no device execution is claimed by CPU tests.
- `MultiAdapterSFTTrainer.train(resume=False)`: Run the token-row foundation warmup, then train each declared adapter with its own training state. `TrainingArguments.max_steps` overrides epochs for the adapter stages. `resume=True` validates stage completion receipts and checkpoint, optimizer and data-position identities.

### `build_token_foundation` (`foundation.py`)

Explicit HOST tokenizer/base-model token-row initialization helper. Can load full pretrained weights; requires sufficient RAM and separately qualified later training.

The advanced `token_row_training_model` helper binds a saved foundation to
its checked appended-token interval. Source-free Direct preparation evaluates
fresh joint BF16 rows with B1/G1, isolated runtime and disabled clipping,
evaluation and gradient checkpointing. The loaded compact-row roster and
compiled physical descriptor must also match. Use `SFTTrainer.preflight()`
for that assessment. `load_token_row_model` reloads exported row deltas for
HOST inference through the original base-plus-delta operators.

### `AdapterInfo` (`adapters.py`)

Existing advanced metadata/execution helper. Invoke explicitly; it is not part of ordinary CPU dataset preparation.

- `path: Path` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `peft_type: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `base_model_name_or_path: str | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `rank: int | None` — `required/result field`. Positive integer rank in an explicit compile bucket, distinct from LoRAConfig.r spelling at the adapter boundary.
- `alpha: int | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `target_modules: tuple[str, ...]` — `required/result field`. auto, all-linear, supported canonical roles, or explicit module selectors. Topology conflicts and unsupported targets fail explicitly.
- `use_rslora: bool` — `required/result field`. Boolean rank-stabilized LoRA scaling; reused implementation, not a newly qualified numerical path.
- `use_dora: bool` — `required/result field`. Boolean DoRA magnitude/direction parameterization using existing supported contracts.
- `lora_plus_lr_ratio: float | None` — `required/result field`. Positive LR multiplier distinct from 1 for LoRA B/magnitude groups; None means ordinary LoRA. Base learning rate remains in TrainingArguments.
- `layers_to_transform: tuple[int, ...] | None` — `required/result field`. Unique nonnegative decoder layer indices. Normalized to an immutable tuple; source layer geometry owns applicability.
- `layers_pattern: str | None` — `required/result field`. Optional nonempty PEFT layer-container pattern. Discovered from actual architecture, never checkpoint-name dispatch.
- `adapter_features: tuple[str, ...]` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `feedforward_modules: tuple[str, ...]` — `required/result field`. IA3 feed-forward subset selector. Fused-QKV unsupported semantics fail explicitly instead of scaling unrelated projections.
- `tensor_count: int` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `parameter_count: int` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `weights_sha256: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `tokenizer_metadata_present: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `sparse_moe_extension: dict[str, Any] | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `AdapterInfo.to_dict`: Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.

### `inspect_adapter` (`adapters.py`)

Read standard PEFT config/tensor metadata, hashes and supported features without claiming training correctness.

### `merge_adapter` (`adapters.py`)

Explicit HOST inference merge/export through standard Transformers/PEFT. It may require full base weights/RAM; it is not a Blackhole training or exact-resume operation.

### `SupportResult` (`capabilities.py`)

Existing advanced metadata/execution helper. Invoke explicitly; it is not part of ordinary CPU dataset preparation.

- `supported: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `model: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `architecture_recognized: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `canonical_semantics: dict[str, Any] | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `lora_targets: tuple[str, ...]` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `rank: int` — `required/result field`. Positive integer rank in an explicit compile bucket, distinct from LoRAConfig.r spelling at the adapter boundary.
- `batch_size: int` — `required/result field`. Positive physical batch/microbatch size for the enclosing CPU/bucket configuration. SyntheticConfig uses it as provider request batch size.
- `sequence_length: int` — `required/result field`. Positive logical sequence geometry in a CompileBucket; no training state is reused from compile/profile candidates.
- `precision: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `adapter_type: str` — `required/result field`. Read-only lora/ia3 discriminator on concrete configs. AdapterConfig factory accepts these two types only.
- `attention_strategy: str | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `execution_path: str | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `memory_admitted: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `estimated_device_bytes: int | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `estimated_device_gib: float | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `reason: str` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `suggested_geometry: dict[str, int] | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `evidence: str` — `'statically_predicted'`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `memory_mode_requested: str` — `'bf16'`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `memory_mode_selected: str` — `'bf16'`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `memory_breakdown: dict[str, Any] | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `use_rslora: bool` — `False`. Boolean rank-stabilized LoRA scaling; reused implementation, not a newly qualified numerical path.
- `use_dora: bool` — `False`. Boolean DoRA magnitude/direction parameterization using existing supported contracts.
- `lora_plus_lr_ratio: float | None` — `None`. Positive LR multiplier distinct from 1 for LoRA B/magnitude groups; None means ordinary LoRA. Base learning rate remains in TrainingArguments.
- `layers_to_transform: tuple[int, ...] | None` — `None`. Unique nonnegative decoder layer indices. Normalized to an immutable tuple; source layer geometry owns applicability.
- `ia3_feedforward_modules: tuple[str, ...] | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `compiled_plan: dict[str, Any] | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `automatic_plan: dict[str, Any] | None` — `None`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `SupportResult.to_dict`: Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.
- `SupportResult.silicon_qualified`: Existing explicit advanced operation; use the canonical SFTTrainer for ordinary SFT.

### `RuntimeEnvironment` (`environment.py`)

Existing advanced metadata/execution helper. Invoke explicitly; it is not part of ordinary CPU dataset preparation.

- `python_compatible: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `os_compatible: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `architecture_compatible: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `device_present: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `device_accessible: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `hugepages_present: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `bundled_runtime_present: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `native_libraries_load: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `ttnn_importable: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `pjrt_plugin_registered: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `compiler_available: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `runtime_python: str | None` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `runtime_mode: str | None` — `required/result field`. isolated or persistent existing worker mode. This is HOST/runtime transport, not an assertion of autonomous device execution.
- `runtime_versions: dict[str, str]` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `resource_paths: dict[str, str]` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `ready: bool` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `problems: tuple[str, ...]` — `required/result field`. Recorded metadata or explicit legacy-stage setting; it does not imply hardware acceptance.
- `RuntimeEnvironment.to_dict`: Return the object's documented serializable state; ignored labels/masks/provenance are preserved where applicable. It does not save files or perform training.
- `RuntimeEnvironment.discover`: Existing explicit advanced operation; use the canonical SFTTrainer for ordinary SFT.

### `run_device_smoke` (`environment.py`)

Compile and execute one tiny tensor expression on the TT device.

### `host_data_dependencies` (`environment.py`)

Existing advanced metadata/execution helper. Invoke explicitly; it is not part of ordinary CPU dataset preparation.

## CLI and YAML

`tt-finetune train CONFIG.yaml` constructs SFTTrainer.from_yaml. `--resume [CHECKPOINT]` delegates to exact worker checkpoint resume. `--dry-run --limit N` executes bounded CPU preparation/inspection without device initialization. Unknown/duplicate keys fail identically to Python.

Canonical YAML sections: model, optional tokenizer, adapter, data, training, train_dataset and optional eval_dataset. Source values can be paths, literal row lists or DatasetSource mappings. Dataset paths are relative to the YAML directory. Saved configs keep datasets external when necessary; generators/callbacks must be exported instead of silently stringified. Named adapter registries are preserved. Legacy lora/data.train_file/data.eval_file are explicit compatibility inputs.

CPU commands: `tt-finetune data inspect|preview|prepare|convert|recipe|templates`. Device/runtime commands: `doctor [--smoke]`, `supports`, `cache`, `adapter inspect|merge`. Explicit doctor --smoke/compile/train/merge can require devices, model weights or large resources; they were not executed in CPU acceptance.

## Execution and compatibility boundaries

See [PUBLIC_API_AUDIT.md](PUBLIC_API_AUDIT.md) for every confirmed conflict, deprecation, old checkpoint/data-plan boundary and remaining hardware dependency. CPU-prepared support is never labeled accelerator qualification. Original numerical kernels/runtime binaries and accepted evidence remain untouched. New processing code changes its identity; incompatible cursor/checkpoint contracts must reject, not silently continue. No RL, preference, reward or multimodal training methods are advertised by this API.
