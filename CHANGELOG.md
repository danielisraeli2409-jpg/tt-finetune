# TT-Finetune release changelog

## 0.3.1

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

## Earlier releases

See the [0.3 release notes](https://github.com/danielisraeli2409-jpg/tt-finetune/releases/tag/v0.3) and [release history](https://github.com/danielisraeli2409-jpg/tt-finetune/releases).
