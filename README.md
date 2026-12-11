# TT-Finetune

**Parameter-efficient LLM fine-tuning on Tenstorrent Blackhole.**

[Website & documentation](https://tt-finetune.is-a.dev/) · [PyPI](https://pypi.org/project/tt-finetune/) · [Issues](https://github.com/danielisraeli2409-jpg/tt-finetune/issues)

TT-Finetune brings a familiar Hugging Face/PEFT-style training interface to Tenstorrent Blackhole accelerators. Its Native engine automatically selects a compatible execution strategy and manages compilation, memory planning, kernels, and runtime execution behind the Python API.

**Current source version:** 0.3 (beta). The initial release targets BF16 parameter-efficient training on one Blackhole P150a per run.

## Model coverage

**50+ models tested in development · 75/75 matched historical training cases · LoRA ranks up to 512 · physical batches up to 32 · sequences up to 16K tokens.**

These results span separate workloads and development revisions; they are not a universal compatibility guarantee for 0.3. See the **[model coverage and training benchmarks](MODEL_COVERAGE.md)** for model families, measured timings and detailed configurations.

## Installation

```bash
pip install tt-finetune
```

The 0.3 distribution is being published as coordinated PyPI packages. Installation requires all matching components to be available; during the rollout, dependency resolution may fail until publication is complete.

### GitHub Release alternative

The `v0.3` [GitHub Release](https://github.com/danielisraeli2409-jpg/tt-finetune/releases/tag/v0.3) provides all 12 wheels. Install directly from its assets instead of waiting for the matching PyPI components:

```bash
pip install -r https://raw.githubusercontent.com/danielisraeli2409-jpg/tt-finetune/22dde55c3019e563f3cc7e0798033324b0f7e2bf/requirements-github-0.3.txt
```

This version-specific requirements file selects the coordinated release wheels, records their expected SHA-256 hashes, and includes the required CPU PyTorch wheel. It targets CPython 3.12 on Linux x86-64. A clean installation from these assets has passed dependency checks, package-version checks, public API imports and CLI startup; device training qualification is separate.

For accelerator training, use:

- Linux x86-64 and CPython 3.12.
- A Tenstorrent Blackhole P150a with a compatible kernel driver and firmware.
- Configured hugepages and access to `/dev/tenstorrent`.
- A compatible host runtime. The platform wheels use the `manylinux_2_39_x86_64` tag, so a compatible glibc 2.39-or-newer environment is required for normal wheel selection.
- `bubblewrap`, `fuser` (usually from `psmisc`), and a C++20 compiler for applicable on-demand linking paths.

Check your environment:

```bash
tt-finetune doctor
tt-finetune doctor --smoke
```

The smoke check requires the appropriate accelerator runtime. See the [host requirements and offline wheelhouse installation guide](staged-public-source/tt_finetune/docs/INSTALL.md).

## Quick start

```python
from tt_finetune import DataConfig, FastTTModel, LoRAConfig, SFTTrainer, TrainingArguments

model = FastTTModel.from_pretrained(
    "Qwen/Qwen2.5-0.5B",
    revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
    max_seq_length=128,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=[
        {"text": "A primary color is blue."},
        {"text": "Two plus two equals four."},
    ],
    data_config=DataConfig(loss="causal", packing=False),
    adapter_config=LoRAConfig(r=8, lora_alpha=16, target_modules="all-linear"),
    args=TrainingArguments(
        output_dir="./qwen-lora-run",
        max_steps=5,
        per_device_train_batch_size=1,
        learning_rate=2e-4,
    ),
)

trainer.train()
trainer.save_pretrained("./qwen-adapter")
```

This example uses plain-text causal training so base-model tokenizers do not need a chat template. For conversation or prompt/response data, use a tokenizer with a chat template or an explicit compatible named/custom template.

**Choose your LoRA targets explicitly.** The default `target_modules="auto"` can select an unsupported subset of projections on some architectures. For ordinary all-linear LoRA training, use `target_modules="all-linear"` as shown above. Narrower target sets require a compatible numerical owner. Changing targets changes trainable parameters and memory requirements; it is not a transparent fallback. See the [target selection notes](MODEL_COVERAGE.md#adapter-target-selection-in-03).

Adapters are exported in standard PEFT format. `TTTrainer` remains an alias for `SFTTrainer`; `FastLanguageModel` provides the tuple-returning compatibility interface.

## Features

- **Automatic execution planning:** compatible Full Resident, Bounded Resident, and Layerwise strategies.
- **Memory-aware training:** architecture discovery, memory admission, resource planning, and automatic execution selection while preserving the requested BF16 precision.
- **Adapter APIs:** LoRA, rsLoRA, LoRA+, DoRA, IA3, and named adapters, subject to the selected model and execution contract.
- **Dataset pipeline:** Hugging Face datasets, local files, chat templates, tokenization, loss masks, packing, bucketing, and deterministic preprocessing.
- **Training lifecycle:** evaluation, checkpointing, optimizer-state resume, and PEFT adapter export.
- **CPU-only preparation:** inspect and prepare text data without allocating a Blackhole device or loading model weights.

### Check a configuration before compiling

```python
support = SFTTrainer.supports(
    model="Qwen/Qwen2.5-0.5B",
    rank=16,
    batch_size=1,
    sequence_length=2048,
    target_modules="all-linear",
)
print(support.to_dict())
```

The static planner reports compatibility, estimated memory, execution strategy, and evidence. A static prediction is not hardware qualification; actual execution can be inspected with `trainer.execution_report()`.

## Documentation

Start at the **[TT-Finetune website](https://tt-finetune.is-a.dev/)**.

| Guide | Description |
| --- | --- |
| [Public API reference](staged-public-source/tt_finetune/docs/PUBLIC_API_REFERENCE.md) | Configuration options and supported interfaces |
| [Installation](staged-public-source/tt_finetune/docs/INSTALL.md) | Host requirements and offline installation |
| [Supported configurations](staged-public-source/tt_finetune/docs/SUPPORTED.md) | Model semantics and training geometry coverage |
| [Text data preparation](staged-public-source/tt_finetune/docs/TEXT_DATA.md) | CPU data pipeline and examples |
| [Evaluation and epochs](staged-public-source/tt_finetune/docs/EVALUATION_AND_EPOCHS.md) | Training and validation lifecycle |
| [Known limitations](staged-public-source/tt_finetune/docs/LIMITATIONS.md) | Current scope and unsupported workloads |
| [Model coverage & benchmarks](MODEL_COVERAGE.md) | Model families, training geometries and measured historical results |
| [Extended usage](staged-public-source/tt_finetune/README.md) | Detailed examples and feature descriptions |

## Repository structure

| Path | Purpose |
| --- | --- |
| `staged-public-source/` | Python API, kernels and runtime resources |
| `native_engine/` | Native training engine |
| `tools/` | Build and packaging tools |
| `verification/` | Verification and development tooling |
| `release_support/` | Release manifests, patches and packaging support |

See [SOURCE_LAYOUT.md](SOURCE_LAYOUT.md) and [DEVELOPMENT.md](DEVELOPMENT.md) for development context.

The repository contains a recovered 0.3 source snapshot. An independent source build has not yet been established; some historical release and verification scripts still depend on the original development environment. Use the packaged installation path for ordinary usage once publication is complete.

## Scope and release status

This beta focuses on single-device BF16 adapter training. Multi-device training, full-parameter training, and four-bit training are outside its current scope. Consult the release acceptance record for verified configurations; historical development results and static planner estimates are not a substitute for installed-release measurements.

## License

Original TT-Finetune code is licensed under the [Apache License 2.0](LICENSE-tt-finetune.txt). Third-party components retain their respective license terms; see [NOTICE](NOTICE-tt-finetune.txt).

The [0.3 release manifest](release_support/release-0.3-manifest.json) records package hashes and release provenance. Redistribution clearance is not established in that manifest.
