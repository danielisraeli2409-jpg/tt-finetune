# TT-Finetune

[![PyPI](https://img.shields.io/pypi/v/tt-finetune?color=ec9437)](https://pypi.org/project/tt-finetune/0.3.1/)
[![CPU checks](https://github.com/danielisraeli2409-jpg/tt-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/danielisraeli2409-jpg/tt-finetune/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3572a5)](#system-requirements)

**Fine-tune language models on a Tenstorrent Blackhole P150a.** Use `SFTTrainer` to train BF16 adapters, evaluate a held-out dataset, resume a checkpoint and export PEFT weights. The engine compiles the training program, plans memory and selects a compatible Full Resident, Bounded Resident or Layerwise strategy.

[0.3.1 release](https://github.com/danielisraeli2409-jpg/tt-finetune/releases/tag/v0.3.1) · [API reference](staged-public-source/tt_finetune/docs/PUBLIC_API_REFERENCE.md) · [Model coverage](MODEL_COVERAGE.md) · [Validation results](ACCEPTANCE.md) · [Issues](https://github.com/danielisraeli2409-jpg/tt-finetune/issues)

## Installation

Use **CPython 3.12 on Linux x86-64** with glibc 2.39 or newer. Check the [device, driver and power requirements](#system-requirements) before running on hardware.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install tt-finetune
pip check
tt-finetune doctor
```

To reproduce this release, install `tt-finetune==0.3.1`. pip resolves all 13 TT-Finetune packages. The seventh runtime payload contains the SDK components for deferred memory planning. Model weights and datasets are separate.

<details>
<summary>Install from GitHub with CPU PyTorch</summary>

In a fresh Python 3.12 environment, install the [versioned requirements](requirements-github-0.3.1.txt).

```bash
python -m pip install -r https://raw.githubusercontent.com/danielisraeli2409-jpg/tt-finetune/v0.3.1/requirements-github-0.3.1.txt
python -m pip check
```

pip checks SHA-256 for the 13 GitHub wheels and CPU PyTorch. Other dependencies come from your package index. The [offline build guide](SOURCE_BUILD.md) includes a separate pinned dependency set. [Version 0.3](https://github.com/danielisraeli2409-jpg/tt-finetune/releases/tag/v0.3) retains its [original 12-wheel installer](requirements-github-0.3.txt).

</details>

## Quick start

The [tested Python example](tools/wheel_release/release_bundle/examples/train.py) trains Qwen2.5-0.5B for five updates with LoRA rank 8, batch size 1, sequence length 128 and one microbatch per update. Run it in a new directory. It downloads the pinned checkpoint on first use if needed.

```bash
curl -fL https://raw.githubusercontent.com/danielisraeli2409-jpg/tt-finetune/v0.3.1/tools/wheel_release/release_bundle/examples/train.py -o train.py
python train.py --write-config-only
python train.py
```

The first command after download writes `training.yaml` without opening the device. The training run writes resumable checkpoints under `qwen-lora-run/` and exports the adapter to `qwen-adapter/`. To try continuation in a separate empty run directory, use `python train.py --stop-after 2` followed by `python train.py --resume` with the same model and data.

### What training looks like

![Final terminal frame from four Layerwise Llama updates with held-out loss at step 3](docs/images/terminal.png)

This separate Llama-3.2-1B-Instruct run used evaluation and two sequence widths. The first two steps include first-use preparation. [Read the text transcript](docs/terminal.txt) or [compare the hardware controls](ACCEPTANCE.md). Automatic smoke updates are off by default. Explicit diagnostics remain available.

## Model coverage

The [105-case ledger](release_support/qualification-0.3.1.csv) records 75 qualification requests and 30 additional requests across multiple builds. Of these, 104 have matched timing evidence. XGLM-564M has functional and numerical evidence only. The [coverage guide](MODEL_COVERAGE.md) distinguishes those results from the final package checks and the [25 first-attempt trials](release_support/generality-0.3.1.csv).

## System requirements

| Component | Requirements and recommendations |
| --- | --- |
| Accelerator | Tenstorrent Blackhole P150a; one card per training run |
| CPU | Modern Intel or AMD x86-64 processor; 8 or more CPU cores and strong single-thread performance recommended for compilation |
| System memory | **64 GB minimum; DDR5 recommended.** 128 GB or more recommended for larger workloads or concurrent independent runs |
| PCIe | **PCIe 5.0 x16 recommended** (electrical link width). Older generations or narrower links may work, with reduced bandwidth and workload-dependent performance |
| Power supply (PSU) | ATX 3.1 certified or newer, sized for the total system load; see the power safety warning below |
| Storage | NVMe SSD recommended; at least 100 GB free as a starting point, with a 2 TB or larger SSD recommended for models, compiler caches and checkpoints |
| Operating system | Linux x86-64; developed on Fedora Linux. Ubuntu 24.04 LTS is Tenstorrent's recommended distribution and the preferred Ubuntu target for these wheels |
| Python | CPython 3.12 |
| Host ABI | glibc 2.39 or newer for the published `manylinux_2_39_x86_64` wheels; `libstdc++.so.6` with `GLIBCXX_3.4.32` and `CXXABI_1.3.15` |
| Tenstorrent runtime | Compatible kernel driver and firmware, configured hugepages, and read/write access to `/dev/tenstorrent` |
| Host tools | `bubblewrap`, `fuser` (typically `psmisc`), and a C++20-capable `g++` for on-demand linking where needed |

> [!WARNING]
> **Power supply and abnormal power readings.** The Blackhole P150a is officially rated for up to 300 W of total board power. During TT-Finetune development, TT-SMI monitoring reported brief readings above 500 W on a single P150a, including a recorded 507 W sample. These readings have not been independently confirmed as actual electrical power; the telemetry field and transient duration were not established.
>
> Use a power supply that meets Tenstorrent's requirements. An undersized or non-compliant PSU may cause instability or damage. Do not treat these reported readings as a supported operating power or assume that a higher-wattage PSU makes operation above the card's rating safe. If abnormal power readings occur, stop the workload and contact Tenstorrent support before resuming.
>
> See [official Blackhole hardware specifications](https://docs.tenstorrent.com/aibs/blackhole/index.html) and the [host hardware guide](https://docs.tenstorrent.com/aibs/blackhole/host-hardware.html).

Tenstorrent also supports Ubuntu 22.04 LTS for its own software, but its stock glibc 2.35 does not meet the TT-Finetune 0.3 wheel ABI. Other Linux distributions may work if they meet the ABI and driver requirements; Fedora is the project's development environment, not an officially supported Tenstorrent distribution. Ubuntu 24.04 compatibility for TT-Finetune still requires release-specific testing. Windows, WSL and macOS are not supported for accelerator training.

The CPU core count, DDR5, NVMe and larger RAM recommendations are TT-Finetune guidance, not hard software admission thresholds. Required free memory and disk space depend on the model and training geometry. Follow [Tenstorrent's Blackhole host hardware guide](https://docs.tenstorrent.com/aibs/blackhole/host-hardware.html) and [software installation requirements](https://docs.tenstorrent.com/getting-started/README.html) for the hardware and driver setup.

The launcher keeps 10 GiB of available host memory above the workload budget. The qualified host used 1 GiB hugepages. See the [host ABI record](release_support/host-abi-0.3.1.json).

Check your environment with the CLI.

```bash
tt-finetune doctor
tt-finetune doctor --smoke
```

The smoke check requires the appropriate accelerator runtime. See the [host requirements and offline wheelhouse installation guide](staged-public-source/tt_finetune/docs/INSTALL.md).

## Features

- **Automatic execution planning** · compatible Full Resident, Bounded Resident, and Layerwise strategies.
- **Memory-aware training** · architecture discovery, memory admission, resource planning, and automatic execution selection while preserving the requested BF16 precision.
- **Adapter APIs** · LoRA, rsLoRA, LoRA+, DoRA, IA3, and named adapters, subject to the selected model and execution contract.
- **Dataset pipeline** · Hugging Face datasets, local files, chat templates, tokenization, loss masks, packing, bucketing, and deterministic preprocessing.
- **Training lifecycle** · evaluation, checkpointing, optimizer-state resume, and PEFT adapter export.
- **CPU-only preparation** · inspect and prepare text data without allocating a Blackhole device or loading model weights.

### Check a configuration before compiling

```python
from tt_finetune import SFTTrainer

support = SFTTrainer.supports(
    model="Qwen/Qwen2.5-0.5B",
    rank=16,
    batch_size=1,
    sequence_length=2048,
    target_modules="all-linear",
)
print(support.to_dict())
```

The static planner reports compatibility, estimated memory, execution strategy, and evidence. After training, use `trainer.execution_report()` to see the strategy and execution details the device actually used.

## Documentation

The guides below cover installation, configuration, and training directly in this repository.

| Guide | Description |
| --- | --- |
| [Public API reference](staged-public-source/tt_finetune/docs/PUBLIC_API_REFERENCE.md) | Configuration options and supported interfaces |
| [Installation](staged-public-source/tt_finetune/docs/INSTALL.md) | Host requirements and offline installation |
| [Supported configurations](staged-public-source/tt_finetune/docs/SUPPORTED.md) | Model semantics and training geometry coverage |
| [Text data preparation](staged-public-source/tt_finetune/docs/TEXT_DATA.md) | CPU data pipeline and examples |
| [Evaluation and epochs](staged-public-source/tt_finetune/docs/EVALUATION_AND_EPOCHS.md) | Training and validation lifecycle |
| [Known limitations](staged-public-source/tt_finetune/docs/LIMITATIONS.md) | Current scope and unsupported workloads |
| [Model coverage & benchmarks](MODEL_COVERAGE.md) | Model families, training geometries and measured historical results |
| [Release acceptance](ACCEPTANCE.md) | Verified installation and 0.3.1 qualification boundaries |
| [Contributing](CONTRIBUTING.md) | Development and CPU regression checks |
| [Build from source](SOURCE_BUILD.md) | Pinned build inputs, isolated SDK build and archived 0.3 workflow |
| [Security](SECURITY.md) | Private reporting and dependency trust |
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

## Scope and license

This release targets single-device BF16 adapter training. Full-parameter, multi-device and four-bit base training are outside its scope. See [limitations](LIMITATIONS.md) and the [changelog](CHANGELOG.md).

Original TT-Finetune code uses the [Apache License 2.0](LICENSE-tt-finetune.txt). Third-party components retain their respective terms. See [NOTICE](NOTICE-tt-finetune.txt), [third-party materials](release_support/REDISTRIBUTION_REVIEW.md) and the [0.3.1 manifest](release_support/release-0.3.1.json).
