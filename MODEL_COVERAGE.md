# Model coverage & training benchmarks

[Back to TT-Finetune](README.md) · [Project website](https://tt-finetune.is-a.dev/)

## Coverage at a glance

| Development coverage | Result |
| --- | ---: |
| Baseline model checkpoint cases | 50 / 50 |
| Additional rank / batch / sequence cases | 25 / 25 |
| Historical matched development cases | 75 / 75 |
| Subsequent frozen holdout campaign | 14 / 30 functional passes |
| Largest recorded LoRA rank | 512 |
| Largest recorded physical batch | 32 |
| Longest recorded sequence | 16,384 tokens |

The 75 matched cases accumulated across development revisions; a separate frozen common-build campaign accepted 14 of the 75 before work moved to Source-free preparation. The 30-request holdout campaign ran five updates per request on one frozen revision (`4870a6d`): 14 functional passes, 12 engine/selected-plan failures and four HOST-resource stops. These are case counts, not additive counts of distinct checkpoints. The named examples below establish broad historical coverage; the full deduplicated checkpoint inventory and pinned revisions still need to be reconciled with the original machine-readable ledgers.

All reported accelerator runs use a single Blackhole P150a per training request. Different rank, batch and sequence maxima were demonstrated in different workloads. They do not imply simultaneous R512/B32/S16384 support. Historical development results are not a claim that every configuration works with installed 0.3, every adapter target selection, or every checkpoint revision.

## Dense model training: historical matched results

49 named checkpoint labels recovered from the canonical development journal. Each row records a completed 24-update comparison with matched evolving numerical state. The original campaign includes 50 baseline cases; a complete per-case identity ledger is not yet published.

Most rows are baseline training geometries (R8/B1/S128 where recorded); the archived requests are authoritative for exact R/B/S, adapter targets, revision and precision. Times are reported steady training-update measurements, generally the mean of updates 5–24 after four warmups. They exclude cold preparation; the measurement scope column distinguishes isolated comparisons from development runs with different cards or concurrent activity. These are not performance guarantees or an apples-to-apples ranking.

| Family | Model | Recorded time / update | Updates | Measurement scope |
| --- | --- | --- | --- | --- |
| GPT-2 | GPT-2 124M | 121.047 ms | 24 | Development; different board |
| GPT-2 | GPT-2 Medium | 267.365 ms | 24 | Development |
| GPT-2 | GPT-2 XL | 809.409 ms | 24 | Same-board development |
| GPT-Neo | GPT-Neo 125M | 84.649 ms | 24 | Frozen common-build |
| GPT-Neo | GPT-Neo 1.3B | 300.872 ms | 24 | Development; different board |
| GPT-Neo | GPT-Neo 2.7B | 477.684 ms | 24 | Frozen common-build |
| GPT-NeoX / Pythia | Pythia 410M | 236.347 ms | 24 | Development; different board |
| GPT-NeoX / Pythia | Pythia 2.8B | 700.632 ms | 24 | Same-board development |
| GPT-NeoX / Pythia | Pythia 6.9B | 921.107 ms | 24 | Development; different board |
| Qwen2.5 | Qwen2.5 0.5B | 175.964 ms | 24 | Frozen common-build |
| Qwen2.5 | Qwen2.5 1.5B Instruct | 272.549 ms | 24 | Overlapping development |
| Qwen2.5 | Qwen2.5 3B | 419.866 ms | 24 | Overlapping development |
| Qwen2.5 | Qwen2.5 3B Instruct | 419.607 ms | 24 | Same-board development |
| Qwen2.5 | Qwen2.5 7B | 682.493 ms | 24 | Isolated same-board |
| Qwen2.5 | Qwen2.5 7B Instruct | 682.388 ms | 24 | Isolated same-board |
| Qwen2.5-Coder | Qwen2.5-Coder 7B Instruct | 682.898 ms | 24 | Isolated same-board |
| Qwen3 | Qwen3 0.6B | 209.012 ms | 24 | Development; different board |
| Qwen3 | Qwen3 1.7B | 291.937 ms | 24 | Frozen common-build |
| Qwen3 | Qwen3 4B | 550.861 ms | 24 | Same-board development |
| Qwen3 | Qwen3 4B Instruct 2507 | 547.829 ms | 24 | Same-board development |
| Qwen3 | Qwen3 8B | 728.308 ms | 24 | Isolated same-board |
| BLOOM | BLOOM 560M | 192.215 ms | 24 | Frozen common-build |
| BLOOM | BLOOM 3B | 431.278 ms | 24 | Development; different board, overlap |
| BLOOM | BLOOM 7.1B | 647.833 ms | 24 | Isolated same-board |
| XGLM | XGLM 564M | 301.687 ms | 24 | Non-isolated development |
| XGLM | XGLM 2.9B | 742.906 ms | 24 | Development; different board |
| XGLM | XGLM 7.5B | 863.802 ms | 24 | Isolated same-board |
| OPT | OPT 350M | 191.593 ms | 24 | Same-board development |
| OPT | OPT 2.7B | 538.445 ms | 24 | Both cards active; different board |
| OPT | OPT 6.7B | 875.285 ms | 24 | Isolated same-board |
| CodeGen | CodeGen 350M | 112.985 ms | 24 | Frozen common-build |
| CodeGen | CodeGen 2B | 396.450 ms | 24 | Overlapping development; different board |
| CodeGen | CodeGen 6B Mono | 501.929 ms | 24 | Isolated same-board |
| StableLM | StableLM2 | 385.436 ms | 24 | Same-board development; peer permitted |
| StableLM | StableLM 3B 4E1T | 633.865 ms | 24 | Same-board development |
| StableLM | StableLM 7B | 1,016.423 ms | 24 | Isolated same-board |
| Llama | Llama 3.2 1B Instruct | 190.373 ms | 24 | Development |
| Llama | Llama 3.2 3B Instruct | 385.343 ms | 24 | Development |
| Llama | Llama 3.1 8B | 673.676 ms | 24 | Same-board development; transfer active |
| OLMo | OLMo 1B | 268.474 ms | 24 | Same-board development |
| OLMo 2 | OLMo 2 1B | 282.849 ms | 24 | Same-board development |
| SmolLM3 | SmolLM3 3B | 418.571 ms | 24 | Development; different board |
| MiniCPM | MiniCPM 1B | 582.582 ms | 24 | Frozen common-build |
| SantaCoder | SantaCoder | 733.524 ms | 24 | Frozen common-build |
| OpenELM | OpenELM 450M | 178.585 ms | 24 | Frozen common-build |
| Gemma 2 | Gemma 2 2B | 802.294 ms | 24 | Development; different board |
| Cohere | Cohere Command R7B | 945.998 ms | 24 | Same-board development |
| Phi | Phi-2 | 1.139 s | 24 | Both cards active |
| Nemotron | Nemotron Mini 4B | 492.824 ms | 24 | Same-board development |


## Larger and irregular geometries

Selected BF16 historical results with explicit rank (R), physical batch size (B) and requested sequence length (S). Hardware tile padding may differ from the requested sequence length.

| Model | R | B | S | Time / update | Updates | Scope |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-Neo 125M | 512 | 4 | 128 | 234.314 ms | 24 | Isolated Full Resident, frozen common-build |
| GPT-2 | 8 | 32 | 128 | 1.666710 s | 24 | Isolated Full Resident, frozen common-build |
| Qwen3 0.6B | 8 | 1 | 16384 | 51.318258 s | 24 | Isolated Source-free Layerwise; exact comparison |
| Qwen2.5 0.5B | 128 | 4 | 4096 | 39.556664 s | 24 | Isolated Bounded Resident; exact comparison |
| MiniCPM 1B | 127 | 3 | 1057 | 15.066 s | 24 | Historical accepted comparison |
| OLMo 2 | 128 | 4 | 512 | 2.299525 s | 24 | Source-free Full Resident; alternate card |
| OLMo 1B | 16 | 8 | 160 | 1.221140 s | 24 | Isolated Full Resident |
| Nemotron Mini 4B | 32 | 2 | 1024 | 8.136008 s | 24 | Source-free Full Resident; peer timing lease not exclusive |
| Cohere Command R7B | 8 | 1 | 512 | 2.488011 s | 24 | Isolated Full Resident |
| Gemma 2 2B | 32 | 1 | 1025 | 3.540394 s | 24 | Same-board Full Resident |
| Phi-2 | 16 | 1 | 513 | 4.983150 s | 24 | Isolated Full Resident |
| Phi-2 | 79 | 3 | 897 | 25.183 s | 5 | Layerwise; median updates 2–5; exact matched state |


## Additional frozen holdout checkpoints

These 14 functional passes completed five public API updates, finite losses, evolving AdamW state and zero Source optimizer updates. Ten used Full Resident, one Bounded Resident, and three Layerwise. Independent exact numerical reference comparisons were not available for these sealed configurations. The original 30-request cohort spans R11–129, B1–7 and S256–7617; this range describes the requested roster, not the accepted subset.

| Family | Model | Execution strategy | Recorded steady update time |
| --- | --- | --- | --- |
| Qwen2.5-Coder | Qwen2.5-Coder 0.5B Instruct | Bounded Resident | 38.29 s |
| SmolLM2 | SmolLM2 360M | Layerwise | 6.74 s |
| GPT-2 | GPT-2 Large | Full Resident | 0.853 s |
| GPT-NeoX / Pythia | Pythia 160M | Full Resident | 0.516 s |
| BLOOM | BLOOM 1.7B | Full Resident | 0.568 s |
| SmolLM2 | SmolLM2 1.7B | Layerwise | — |
| GPT-NeoX / Pythia | Pythia 70M deduped | Full Resident | — |
| CodeGen | CodeGen 350M Multi | Full Resident | — |
| Qwen2.5 | Qwen2.5 1.5B | Layerwise | — |
| GPT-NeoX / Pythia | Pythia 1B deduped | Full Resident | — |
| OPT | OPT 125M | Full Resident | — |
| StableLM | StableLM 2 Zephyr 1.6B | Full Resident | — |
| OpenELM | OpenELM 270M | Full Resident | — |
| GPT-NeoX / Pythia | Pythia 160M deduped | Full Resident | — |


An em dash means the timing was not recovered from the reviewed summaries. The full CSV is needed for each holdout's exact geometry and performance. The remaining requests are not counted as passes.

## Earlier public API demonstrations

The following additional historical results are documented in the repository's [benchmark guide](staged-public-source/tt_finetune/docs/BENCHMARKS.md). These are distinct from the 24-update campaign and use their own measured numerical contracts.

| Model | R / B / S | Updates | Median time / update | Contract |
| --- | --- | ---: | ---: | --- |
| SmolLM2 135M | 8 / 1 / 128 | 5,000 | 575.919 ms | Historical public API workload |
| TinyLlama 1.1B | 16 / 1 / 256 | 1,000 | 659.430 ms | Historical public API workload |
| Qwen2.5 7B | 8 / 1 / 32 | 100 | 442.052 ms | Historical reduced BF4 frozen weights; outside current BF16 beta |
| Granite 3.1 1B A400M | 8 / 1 / 128 | 20 | 4.673 s | Historical sparse-MoE path; not installed dense BF16 qualification |

## Adapter target selection in 0.3

Set the intended adapter targets explicitly, for example:

```python
adapter_config = LoRAConfig(r=8, lora_alpha=16, target_modules="all-linear")
```

The automatic target policy can choose an attention-only subset that is not represented by the available Native numerical owners for some models. For example, GPT-2 with the default `auto` targets may be rejected with `Untargeted projection requires its actual fully frozen source owner`. Explicit `all-linear` targeting has allowed that configuration to proceed into compilation; full training completion must be verified separately. This is a documented workaround, not a fix for every geometry or an automatic fallback.

Choose explicit projection names or a supported target policy when the intended training topology is narrower. Changing targets changes trainable parameters, memory and the optimization problem; do not silently substitute it for an existing adapter or resume contract. See [supported configurations](staged-public-source/tt_finetune/docs/SUPPORTED.md) and [known limitations](staged-public-source/tt_finetune/docs/LIMITATIONS.md). Static `SFTTrainer.supports(..., target_modules=...)` is a prediction, not device acceptance.

## Evidence and remaining inventory work

- [Supported configurations](staged-public-source/tt_finetune/docs/SUPPORTED.md)
- [Historical benchmark guide](staged-public-source/tt_finetune/docs/BENCHMARKS.md)
- [Original 30-checkpoint fixture](staged-public-source/blackhole_training/fixtures/native_coverage_matrix.json) (includes historical capacity exclusions; not a pass list).
- [Historical 75-case evidence inventory tool](verification/accepted_inventory.py)

The primary historical sources are the original campaign ledgers, the canonical development status journal and the frozen holdout results CSV/report. This document is a summary of recovered evidence, not a publication of those raw artifacts. A complete case-level inventory with pinned checkpoint identifiers, exact R/B/S, adapter topology, measured times and acceptance receipts will supersede the partial listing once the original ledgers are available. No unseen or queued checkpoint is counted as a successful model solely because its name appears in a test plan.
