# TT-Finetune @DISTRIBUTION_VERSION@ for Blackhole

Train BF16 parameter-efficient adapters with the public Python or CLI
interface. TT-Finetune automatically prepares a Source-free program and
selects a compatible Full Resident, Bounded Resident or Layerwise strategy.
Check the [acceptance record](ACCEPTANCE.md) for the verified configurations
and measurements, and [limitations](LIMITATIONS.md) for numerical and
physical constraints. [Changelog](CHANGELOG.md) · [Build and provenance](BUILD.md)

## Requirements

- CPython 3.12 on x86-64 Linux, glibc 2.39 or later, and `libstdc++.so.6`
  providing `GLIBCXX_3.4.32` and `CXXABI_1.3.15`. [HOST ABI receipt](HOST_ABI.json)
- One supported Tenstorrent Blackhole P150a per invocation, with a compatible
  kernel driver and firmware. The original beta's acceptance host used KMD
  2.11.0 and firmware 19.17.1. The SDK needs configured hugepage mounts,
  including 1 GiB pages on the qualified host, visible PCI/sysfs metadata,
  and read/write access to the card's `/dev/tenstorrent` character node.
- `bubblewrap` and `fuser` (`psmisc` on Debian-family systems). Some on-demand
  linking passes require a C++20-capable system `g++`. The wheels include the
  native runtime, common compiler helpers, SDK and kernel resources.
- Disk space for model files and run outputs, and sufficient HOST RAM. The
  launcher enforces a 10 GiB available HOST-memory reserve above the workload
  budget. Use separate output directories for concurrent training jobs.

## Install

If your package index carries all components of this release, install
`tt-finetune==@DISTRIBUTION_VERSION@` with pip in a fresh CPython 3.12 environment.
For a local installation, use the offline wheelhouse below. This installs the
main package, core, data, engine, kernels, runtime and seven runtime payloads.
The seventh payload supplies the additional SDK components for deferred memory planning.

Set `TT_FINETUNE_RELEASE_DIR` to this bundle's absolute path. Its 13 product
wheels and pinned dependencies are under `wheelhouse/` and `dependencies/`.
Install from any clean working directory.

```bash
export TT_FINETUNE_RELEASE_DIR=/absolute/path/to/tt-finetune-release-bundle
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated install \
  --no-index --only-binary=:all: \
  --find-links "$TT_FINETUNE_RELEASE_DIR/wheelhouse" \
  --find-links "$TT_FINETUNE_RELEASE_DIR/dependencies" \
  'tt-finetune[data,columnar,templates,documents,recipes,synthetic,polars]==@DISTRIBUTION_VERSION@'
.venv/bin/python -m pip check
.venv/bin/tt-finetune doctor --json
```

For base training dependencies, use `tt-finetune==@DISTRIBUTION_VERSION@`.
Run `.venv/bin/tt-finetune doctor --smoke --json` when a card is available to
test a tiny accelerator operation. The [verification installer](isolation/install_release.py)
also checks archive hashes and resolved wheel identities. Model checkpoints,
tokenizers and remote datasets are obtained separately. To run offline, cache
the pinned revision and tokenizer or pass accessible local paths.

## Train in Python or YAML

The [Python example](examples/train.py) directly constructs `FastTTModel`,
`LoRAConfig`, `TrainingArguments` and `SFTTrainer`. It uses a pinned
Qwen2.5-0.5B model and requests five BF16 LoRA updates at R8/B1/S128. It prints
the execution report and exports a PEFT adapter.

```bash
.venv/bin/python "$TT_FINETUNE_RELEASE_DIR/examples/train.py"
.venv/bin/tt-finetune adapter inspect qwen-adapter
```

The example can write the configuration without running training. In a fresh
working directory, generate the configuration, inspect the data path, then
launch the same request using the CLI.

```bash
.venv/bin/python "$TT_FINETUNE_RELEASE_DIR/examples/train.py" --write-config-only
.venv/bin/tt-finetune train training.yaml --dry-run --limit 5
.venv/bin/tt-finetune train training.yaml
```

To resume, use a fresh working directory for a new run and then keep that
directory across both commands. Keep the original training horizon and exact
model, tokenizer, data ordering and optimizer state.

```bash
.venv/bin/python "$TT_FINETUNE_RELEASE_DIR/examples/train.py" --stop-after 2
.venv/bin/python "$TT_FINETUNE_RELEASE_DIR/examples/train.py" --resume
```

The CLI also supports `tt-finetune train training.yaml --resume` and
`--resume PATH` for a specific training checkpoint. Only load an existing
checkpoint you trust, since `.pth` files may deserialize Python objects.

## Read progress and diagnose failures

Training starts with the requested updates. To run a separate diagnostic,
use `trainer.smoke(steps=2)` or opt in with `auto_smoke=True`. Required
device, memory and ownership checks run even when smoke is off.

The terminal shows the dataset, resolved target modules when available and
the five most recent logged updates. Enable evaluation with a held-out
`eval_dataset` and an evaluation schedule to see **Eval loss**. A dash
marks an unreported value. Narrow terminals display fewer columns.

Use `NO_COLOR=1` for monochrome output. Redirect stderr to preserve every
logged update and keep stdout available for the CLI result. If training
fails, check the reported stage and suggested action. For a traceback, run
`tt-finetune --debug train training.yaml`. Python callers can inspect
`trainer.execution_report()` alongside the original exception.

## Check compatibility

Inspect the example's static compatibility prediction and locate the installed
API reference.

```bash
.venv/bin/tt-finetune supports Qwen/Qwen2.5-0.5B \
  --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --rank 8 --batch-size 1 --sequence-length 128
.venv/bin/python -c 'from importlib.resources import files; print(files("tt_finetune").joinpath("docs/PUBLIC_API_REFERENCE.md"))'
```
