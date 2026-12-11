# Install TT-Finetune on Blackhole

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
| Host ABI | glibc 2.39 or newer for the published `manylinux_2_39_x86_64` wheels; compatible `libstdc++.so.6` |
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

The host C++ runtime must provide `GLIBCXX_3.4.32` and `CXXABI_1.3.15`.
The accelerator's PCI/sysfs metadata must be visible. The Native launcher
keeps at least 10 GiB of available host memory above its workload budget.

## Offline wheelhouse installation

Set `TT_FINETUNE_RELEASE_DIR` to the absolute path to your extracted release
bundle. The command reads the matching distribution version from the bundle
and uses its `wheelhouse/` and `dependencies/`. Run from a clean working
directory.

```bash
export TT_FINETUNE_RELEASE_DIR=/absolute/path/to/tt-finetune-release-bundle
TT_FINETUNE_VERSION="$(python3.12 -c 'import json, sys; from pathlib import Path; print(json.loads(Path(sys.argv[1]).read_text())["version"])' "$TT_FINETUNE_RELEASE_DIR/WHEEL_BUILD.json")"
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated install \
  --no-index \
  --only-binary=:all: \
  --find-links "$TT_FINETUNE_RELEASE_DIR/wheelhouse" \
  --find-links "$TT_FINETUNE_RELEASE_DIR/dependencies" \
  "tt-finetune[data,columnar,templates,documents,recipes,synthetic,polars]==${TT_FINETUNE_VERSION}"
.venv/bin/python -m pip check
.venv/bin/tt-finetune doctor --json
```

The 12 wheels include the TT-XLA/PJRT, TTNN, TT-Metal, compiler, and kernel
resources used by the installed runtime. The doctor command reports the
resolved resources and system readiness. Run
`.venv/bin/tt-finetune doctor --smoke --json` when a supported card is
available to check a tiny accelerator operation. The launcher enforces a
10 GiB available HOST-memory reserve above its workload budget. Allow disk
space for weights, compilation, checkpoints and exports, and use separate
output directories for concurrent training invocations.

`"tt-finetune==${TT_FINETUNE_VERSION}"` without extras installs the base
training dependencies.
For the published 0.3 assets, see the [release manifest](../../../release_support/release-0.3-manifest.json) and [public acceptance record](../../../ACCEPTANCE.md). Historical bundle documentation mentions `WHEEL_SHA256SUMS`, `DEPENDENCY_WHEELS.json`, `HOST_ABI.json` and `CHANGELOG.md`; the full original bundle audit files have not all been published.

## Verify the installation

```bash
.venv/bin/python -c 'import tt_finetune; print(tt_finetune.__version__, tt_finetune.__file__)'
.venv/bin/python "$TT_FINETUNE_RELEASE_DIR/examples/train.py" --write-config-only
.venv/bin/tt-finetune train training.yaml --dry-run --limit 5
```

The example constructs `FastTTModel`, `LoRAConfig`, `TrainingArguments` and
`SFTTrainer` directly. It uses five plain-text causal records, explicit `all-linear` LoRA targets,
BF16 at R8/B1/S128, and a pinned Qwen2.5-0.5B checkpoint. Model weights, tokenizers and
remote datasets are obtained separately. For offline use, cache the exact
checkpoint and tokenizer revision or supply local paths through the public API.

```bash
.venv/bin/python "$TT_FINETUNE_RELEASE_DIR/examples/train.py"
.venv/bin/tt-finetune adapter inspect qwen-adapter
```

For YAML training, run `.venv/bin/tt-finetune train training.yaml` after
generating the configuration. For exact resume, start with
`examples/train.py --stop-after 2` and then run the same example with
`--resume`. Keep the matching model, tokenizer, data, optimizer state and
training horizon in the original working directory. Use trusted local
training checkpoints, since loading their `.pth` files may deserialize objects.

See the [public API reference](PUBLIC_API_REFERENCE.md) and
[known limitations](LIMITATIONS.md) for model, data and execution constraints.
