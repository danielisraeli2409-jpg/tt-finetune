# TT-Finetune @DISTRIBUTION_VERSION@ limitations

This version targets BF16 parameter-efficient training on one Blackhole P150a
per invocation. The [acceptance record](ACCEPTANCE.md) lists verified
checkpoints, geometries, features and timings. Support depends on the loaded
model configuration and the actual adapter, data and optimizer schedules.

## Numerical and public API scope

- Attention scaling, masking, fused projections, windowing, positions,
  dropout and mixed input geometry can affect the available numerical
  contracts. An architecture name or an exposed API option alone gives
  insufficient evidence of support for every combination.
- Encoder-only, encoder-decoder, multimodal and Mamba/state-space models,
  prefix/prompt tuning, data-dependent simultaneous adapter routing, multi-chip
  training, full-parameter training, four-bit base training and GGUF export are
  outside this release.
- The standalone Source-free training qualification covers dense workloads.
  Sparse MoE's historical explicit legacy transport requires a HOST sleep
  inhibitor and card supervision, and remains unverified in the standalone
  setup.
- The ordinary Source-free tuner measures its qualified baseline.
  Comparative tuning requires additional qualified candidates. Positive
  on-device warmup was outside the recorded live tuner control.
- CPU data operations and static compatibility inspection have their own
  validation scope. Accelerator support for each combination depends on its
  selected numerical and execution strategy.
- PEFT exports contain the adapter. Exact resume requires the matching Native
  training checkpoint with optimizer state and data cursor, plus matching
  model, tokenizer, training horizon and data identity.

## Physical resources and timings

- Capacity depends on simultaneous allocations, command storage, contiguous
  space per DRAM bank and per-core resources. A recoverable pre-update decline
  can advance to another compatible strategy. Invalid input, unsafe device
  states and other runtime failures may terminate training. Live Layerwise to
  Resident recovery and post-update cross-strategy state transfer are outside
  the qualified scope.
- Cold preparation and first use of a sequence width can include model-specific
  compilation, physical planning and initialization. Compare steady-state
  timing on equivalent update, geometry and cache scopes. PJRT complete
  executables are not restored by a fresh process. A persistent same-process
  service can retain them.
- `trainer.execution_report()` records what actually ran. The static
  `supports` report cannot establish device qualification.
