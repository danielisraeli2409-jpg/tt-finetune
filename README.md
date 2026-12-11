# TT-Finetune

**Parameter-efficient LLM fine-tuning on Tenstorrent Blackhole.**

[Website & documentation](https://tt-finetune.is-a.dev/) · [PyPI](https://pypi.org/project/tt-finetune/) · [Issues](https://github.com/danielisraeli2409-jpg/tt-finetune/issues)

TT-Finetune brings a familiar Hugging Face/PEFT-style training interface to Tenstorrent Blackhole accelerators. Its Native engine automatically selects a compatible execution strategy and manages compilation, memory planning, kernels, and runtime execution behind the Python API.

**Current source version:** 0.3 (beta). The initial release targets BF16 parameter-efficient training on one Blackhole P150a per run.

## Model coverage and validation

**50 distinct baseline checkpoints passed historical real-device training qualification.** Development has exercised more than 50 models overall, with a broader 75-case qualification roster comprising 50 baseline checkpoints and 25 additional rank/batch/sequence (R/B/S) configurations.

| Historical development scope | Coverage |
| --- | --- |
| Baseline checkpoint qualification | 50 / 50 accepted in the November 2026 development campaign |
| Broader qualification roster | 75 cases (50 baseline + 25 additional R/B/S cases) |
| LoRA rank | Reported development tests up to 512 |
| Physical batch size | Reported development tests up to 32 |
| Sequence length | Reported development tests up to 16,384 tokens (16K) |
| Numerical comparisons | Selected workloads matched 24 evolving updates, including losses, adapter parameters and AdamW state |

The R/B/S maxima come from different historical tests; they are not a verified simultaneous R512/B32/S16384 configuration. The 75-case roster is not 75 unique models or a completed fresh acceptance run of the installed 0.3 package.

**Documented model-family coverage includes** Qwen2/Qwen2.5, Qwen3, Llama (including TinyLlama), GPT-2, GPT-Neo, GPT-NeoX/Pythia, OPT, BLOOM, XGLM, CodeGen, StableLM, OLMo/OLMo 2 and SmolLM. Historical training records also include MiniCPM and SantaCoder. Broader architecture research has explored Gemma and Nemotron; inclusion in research does not establish release support.

Representative historical checkpoints include GPT-2 124M, GPT-Neo 125M, SmolLM2 135M, CodeGen 350M/2B/6B, Pythia 410M, Qwen2.5 0.5B/3B, Qwen3 0.6B/1.7B/4B/8B, OLMo 1B, OLMo 2 1B, BLOOM 560M/3B/7.1B, XGLM, MiniCPM 1B and TinyLlama 1.1B. These are representative checkpoints, not the complete baseline ledger.

Historical development qualification, research coverage and installed-release acceptance are separate. See the [supported configurations](staged-public-source/tt_finetune/docs/SUPPORTED.md), [historical benchmarks](staged-public-source/tt_finetune/docs/BENCHMARKS.md), [historical 30-checkpoint fixture](staged-public-source/blackhole_training/fixtures/native_coverage_matrix.json) and [75-case evidence inventory tool](verification/accepted_inventory.py). The 30-checkpoint fixture records selected cases, including explicit historical capacity exclusions; it is not a list of successful runs. The complete per-checkpoint acceptance ledger is not yet published.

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
    adapter_config=LoRAConfig(r=8, lora_alpha=16),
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
| [Historical benchmarks](staged-public-source/tt_finetune/docs/BENCHMARKS.md) | Development measurements, distinct from release qualification |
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
