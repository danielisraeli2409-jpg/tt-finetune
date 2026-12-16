# TT-Finetune release changelog

## @DISTRIBUTION_VERSION@

- Show the latest five logged updates, resolved adapter targets and dataset
  information. Show held-out loss when evaluation is enabled. Preserve the
  full log when stderr is redirected.
- Make discarded pre-training smoke updates opt-in. Keep explicit smoke
  diagnostics and the required hardware checks. Report training failures
  with context and a suggested next step.
- Integrate deferred resource discovery and physical placement into the
  installed runtime. Add a separate runtime payload for the modified SDK.
- Generate rotary constants from the active training request and check their
  numerical contract during preparation.
- Carry forward the packed optimizer state reader, IA3 defaults and strict
  JSON CLI validation. Install SentencePiece and protobuf for tokenizers that
  require them.
- Separate private L1 allocation records from temporary DRAM metadata
  lifetimes. Confirm late asynchronous retirements before PJRT allocation reuse.
- Provide an offline source build and check the complete dependency input set.

See [acceptance](ACCEPTANCE.md) for the installed tests, timing comparisons
and numerical evidence associated with this version.

## 0.2.2b6

- Ship the runnable Python and YAML example with this release bundle.
- Document installation against this bundle's own wheelhouse, platform
  requirements and qualified API scope.
- Retain b5's runtime, planner, numerical implementations and SDK resources.
  See the [acceptance record](ACCEPTANCE.md) for inherited and newly verified
  standalone evidence.

## 0.2.2b5

- Correct dense Layerwise resource retirement at the last use of variable
  sequence widths. The installed StableLM Zephyr 3B R43/B1/S3072 control
  completed five updates. Losses, complete optimizer state and adapter
  tensors matched the verified development run.
- Correct public smoke routing on a verified pre-update Layerwise decline.
  The installed HOST fixture exercised this routing. Live reverse recovery
  remains outside the qualified scope.

## 0.2.2b4

- Verify installed Qwen2.5-Math-1.5B-Instruct R113/B3/S2017 and Qwen3-0.6B
  R129/B2/S7617 Layerwise controls against matching development runs.
- Fix CPU-side Hub adapter inspect and merge, path-like tokenizer inputs,
  and validation of explicitly empty dtype.

## 0.2.2b3

- Verify a two-update installed Full Resident control using joint TokenRows.
- Preserve scoped b2 default IA3 and b1 cold tuning and compile cache receipts,
  plus the prior installed compile, preflight and smoke evidence.

## 0.2.1 Blackhole beta

- Package the public Python and CLI API, data layer, Source-free Native engine,
  kernels and Tenstorrent user-space SDK in 12 coordinated wheels.
- Verify representative installed Full Resident, Bounded Resident, and
  Layerwise training, including exact optimizer-state comparisons and public
  checkpoint, resume, evaluation and PEFT export.
- Select `auto` by default for IA3 requests and preserve the explicit legacy
  `generic` adapter contract.
