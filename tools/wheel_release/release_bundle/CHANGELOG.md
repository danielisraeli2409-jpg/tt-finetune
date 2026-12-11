# TT-Finetune release changelog

## 0.2.2b8

- Restore the existing packed-state reader optimization when validated
  optimizer snapshot storage resolves the reader's ownership conflict.
- Use the adapter's default target policy when the CLI omits `--targets`.
  Support reports serialize unavailable candidate scores as JSON `null`.

## 0.2.2b7

- Resolve automatic LoRA target policies against the loaded model before
  constructing its PEFT adapter. The smoke, training, and export paths use
  the resulting concrete target set. Existing explicit target semantics
  remain intact.
- Preserve the portable wheelhouse and offline build resources.

## 0.2.2b6 candidate

The candidate passed offline installation and workflow preparation. The
first literal training attempt stopped during smoke adapter export because
the exporter received the unresolved `auto` policy. This candidate was
never promoted.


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
