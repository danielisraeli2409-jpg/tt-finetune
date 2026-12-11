# Known limitations

- The beta targets BF16 parameter-efficient training on one Blackhole P150a
  per invocation. Multi-device, distributed, full-parameter and four-bit
  training are outside the beta scope.
- PJRT complete-executable deserialization across fresh processes is not
  available. Lower-level compiler caches and measured plans are reusable, and
  a persistent same-process service can retain an executable safely.
- Historical reduced-weight and sparse-MoE runs use separate numerical
  contracts. Sparse MoE used the legacy TT-XLA worker with a host sleep
  inhibitor. The installed Source-free acceptance record covers dense
  workloads. Use the release bundle's acceptance record for exact coverage.
- Prefix/prompt tuning and data-dependent simultaneous adapter routing are not
  implemented because they alter attention state or graph ABI.
- Automatic LoRA targeting may select a projection subset that the selected
  Native numerical owner cannot represent. For intended all-linear LoRA,
  explicitly set `target_modules="all-linear"`; narrower target sets require
  compatible owners. Changing the target set changes the training topology and
  memory use and is not an equivalent fallback or resume configuration.
- Encoder-only, encoder-decoder, multimodal, and Mamba/state-space models are
  not supported.
- A compatible strategy needs simultaneous tensor and command allocations,
  sufficient per-bank contiguous DRAM and sufficient per-core resources. The
  engine evaluates only compatible alternatives when it receives a recoverable
  pre-update admission decline. Other runtime failures may be terminal. An
  exact post-update transfer between strategies is outside the verified scope.
- Compilation can be substantial for a new semantic geometry. It is excluded
  from steady-state performance claims and is reported separately.
- The default trainer evaluates compatible Native execution strategies. If no
  supported strategy can execute the request, it raises with candidate
  diagnostics when available. `execution_report()` gives the actual result and
  selected execution strategy on success.
- Static inspection predicts compatibility. CPU preparation of a format or
  training option does not establish that every accelerator strategy can
  consume that combination. See the release bundle's acceptance evidence for
  exact checkpoints, training geometry and measured execution.
- The ordinary Source-free tuner measures its qualified baseline. Comparative
  tuning depends on additional qualified candidates. The recorded live
  control measured two disposable updates with no warmup.
- PEFT adapter export contains the trained adapter. Exact resume requires a
  compatible Native training checkpoint, optimizer state and data cursor, with
  the same model, tokenizer, data ordering and training horizon.
