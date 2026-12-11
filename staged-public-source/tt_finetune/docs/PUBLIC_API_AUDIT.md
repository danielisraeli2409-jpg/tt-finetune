# Public API unification audit

Scope: the isolated next-version worktree. No numerical kernels, device runtime
binaries, active hardware jobs, model weights or canonical production sources
were changed. This is a local CPU-tested development build, not a release or a
new hardware acceptance.

## Confirmed issues and implementation

| Previous issue | Resolution |
|---|---|
| `SFTTrainer` lacked the automatic adapter and concise constructor behavior in `TTTrainer` | One `SFTTrainer` implementation; `TTTrainer is SFTTrainer`. Internal `_TrainerCore` only supplies shared methods |
| CPU model/trainer imports activated runtime setup and imported both backends | Lazy backend factories activate the bundle immediately before engine imports; construction, preparation, previews and dry runs need no device runtime |
| `TrainingArguments.from_object` silently discarded unknown keys | One strict configuration parser, shared by Python and YAML. Foreign Transformers objects warn explicitly about unconsumed fields |
| Model and adapter loaders accepted ignored `**kwargs` | Unknown options raise; unsupported quantization still raises its specific error |
| Raw trainer and CLI/YAML followed different data orchestration | CLI training constructs `SFTTrainer.from_yaml`; normal training uses the same CPU preparation owner as `trainer.prepare_data` and `DataConfig.prepare` |
| Data configuration was replaced publicly with a reduced internal pretokenized config | Full public `DataConfig` is retained; a private translated worker config represents the prepared IDs/labels |
| Explicit canonical and historical masking settings could contradict | Explicit conflicting `loss`/`assistant_only_loss` values raise; compatible aliases normalize to one behavior |
| Thinking/template keyword precedence could silently override a setting | Conflicting explicit thinking values raise; canonical YAML uses `template_kwargs` |
| `packing=True` was not consumed by the standalone CPU planner | It resolves to existing best-fit packing; incompatible `packing=False` plus strategy is rejected. Isolated execution still requires qualified block-causal integration |
| R/B/S, tokenizer, seed or adapter values could be silently superseded | One effective sequence length and seed, conflict checks for explicit model/data/training/tokenizer/adapter values, inherited defaults stay convenient |
| Tail policy lived only in training arguments | `DataConfig.drop_last` is canonical; the historical training flag is translated with conflict checks |
| `no`/`none` evaluation spellings disagreed | Public canonical `none` disables initial, periodic and final evaluation; `no` aliases it. Explicit contradictory initial/final flags raise |
| Evaluation/epoch implementation could fork between trainers | The same existing shared controller and epoch loop are reused; no new scheduler |
| Saved public configs omitted advanced data settings | Canonical YAML retains every supported data/lifecycle option, pinned tokenizer identities, active/named adapter state and sources. Unknown/duplicate YAML keys raise |
| Formatter callbacks had no reliable serialized identity | Canonical callbacks require `formatting_id`; Python functions cannot silently become YAML strings or disappear. Export formatted data before YAML save |
| CLI cache `--workspace` was computed but not used | Default cache path now follows the same workspace-generated profile location as the backend; explicit `--path` takes precedence |
| Legacy foundation coordinator ignored newer data/lifecycle settings | Its supported evaluation/checkpoint/memory settings propagate; unsupported advanced configurations fail explicitly instead of being silently ignored |

## Compatibility and deprecation matrix

| Existing interface | Status / canonical replacement |
|---|---|
| `TTTrainer` | Identity alias for `SFTTrainer`; existing methods remain |
| `FastLanguageModel.from_pretrained` | Thin tuple-returning compatibility adapter; prefer `FastTTModel` and `model.get_tokenizer()` |
| `FastLanguageModel.get_peft_model/get_ia3_model` | Shared implementation retained; new code can use `adapter_config` |
| `SFTConfig` | Identity alias for `TrainingArguments` |
| Top-level text helpers / `tt_finetune.text_data` | Retained aliases to the same functions; recommend `tt_finetune.data` |
| `dataset=` | Accepted with a warning; use `train_dataset=`; supplying both raises |
| Trainer rank/alpha/target shorthand | Accepted with a warning; legacy `alpha=2*rank` behavior is preserved; recommend `LoRAConfig` |
| `evaluation_strategy`, `batch_size`, `num_epochs`, `max_length`, `steps_freq`, `val_steps_freq`, `save_optim`, `keep_last_n` in configuration mappings | Map to canonical names with warnings; conflicting values raise |
| `TrainingArguments.max_seq_length` | Supported legacy geometry input; canonical saved YAML puts sequence length in `DataConfig` |
| `TrainingArguments.dataloader_drop_last` | Supported with a migration warning; canonical `DataConfig.drop_last` |
| `assistant_only_loss` | Retained compatibility spelling; canonical `loss` and `assistant_turns`; canonical YAML avoids the duplicate |
| `chat_template_enable_thinking` | Retained compatibility spelling; canonical `template_kwargs.enable_thinking` |
| `dataset_text_field` / direct `formatting_func` | Legacy trainer adapters with warnings and conflicts checked; use `DataConfig` |
| Constructor `backend=` | Advanced compatibility override; canonical expert preference in `TrainingArguments.backend` |
| `MultiAdapterSFTTrainer` | Legacy shared-foundation/stage coordinator, genuinely distinct from ordinary SFT. Unsupported new features raise; not a second recommended trainer |
| Unknown keys previously discarded | Now rejected. Correct the spelling or use a supported setting; no silent dropping |

## Numerical, checkpoint and data-plan compatibility

Legacy `formatting_func` now also requires `DataConfig(formatting_id="...")`.
This fixes a real determinism risk: a constant historical formatter identity
could reuse cached output from a different function. Both spellings delegate to
the same versioned formatter. Callbacks cannot silently disappear during YAML
save; export formatted data first.

Historical public YAML limits `max_train_samples`/`max_eval_samples` normalize
to canonical DataConfig training/eval subset limits. Historical single-stage
defaults and the LoRA/IA3 discriminator are adapted explicitly with warnings;
inapplicable nondefault settings and unknown fields still raise. Nondefault
legacy fallback delimiters require an explicit template rather than inventing
an unqualified rendering contract.

No optimizer math, RNG algorithm, masking arithmetic, numerical kernel or
checkpoint field layout was rewritten. The historical numerical/physical
acceptance evidence remains authoritative for its exact source and geometry.

The canonical public training bridge automatically prepares inputs before
training. Explicit pretokenized labels remain authoritative. This makes the
CPU preparation contract visible and consistent, including all-assistant versus
last-assistant supervision. It can change a historical raw worker data-plan hash
or its default final-response-only supervision. Such a new processing contract
must **not** be treated as a continuation of the old one. Old wheel/source
artifacts are preserved; use their original contract for exact old-run resume,
or start a new explicitly prepared run. Compatibility checks still reject
changed datasets, tokenizer/template settings and processing identities.

The standalone CPU cursor format and worker checkpoint fields are unchanged.
Processing-code identities intentionally change with this implementation. Old
CPU cursors may reject the new implementation rather than silently consume a
different batch. New equivalent Python/YAML entry points produce identical
preparation identities and exact token/label batches, as tested.

## Hardware integration dependencies

- Independently qualify the automatic public pretokenized bridge on the main
  engine's current source/runtime and existing numerical authorities.
- Periodic inference and return to training require appropriate qualified
  inference owners and explicit boundaries in autonomous multistep schedules.
- Fixed-B owners cannot consume arbitrary short train/eval tails; no dummy
  samples, silent dropping or mathematical changes were added.
- Isolated packing, arbitrary position IDs and nonstandard attention masks
  require qualified engine consumption. The CPU representation is implemented;
  unsupported consumption raises an integration error.
- Infinite/one-shot device-loader streaming and wiring the standalone CPU cursor
  into live worker checkpoints remain engine work. Bounded CPU streams and
  exact CPU replay are available now.
- This fork does not import experimental runtime binaries from the hardware
  session or claim the newest external Resident/C++ artifacts are bundled.
  Automatic selection delegates to the unchanged engine planner and reports
  its actual worker evidence; no backend name implies speed or autonomy.

Final CPU/wheel acceptance, the complete option reference and function catalog
are linked from `PUBLIC_API_REPORT.md`.
