# Install TT-Finetune on Blackhole

Use CPython 3.12 on x86-64 Linux, with glibc 2.39 or later and
`libstdc++.so.6` providing `GLIBCXX_3.4.32` and `CXXABI_1.3.15`. Accelerator
execution requires a Tenstorrent Blackhole P150a, compatible kernel driver
and firmware, configured hugepage mounts, read/write access to the card's
`/dev/tenstorrent` node, and visible device PCI/sysfs data. Install
`bubblewrap` and `fuser` (`psmisc` on Debian-family systems). Some on-demand
linking passes also need a C++20-capable system `g++`.

For installations from a package index that carries the complete version,
use a clean Python 3.12 environment and run `python -m pip install tt-finetune`.
Use the commands below for a local release bundle with pinned dependencies.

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

The 13 coordinated wheels include the TT-XLA/PJRT, TTNN, TT-Metal, compiler,
kernel and deferred resource planning components. The main package declares
the component dependencies, so pip resolves the complete set. The doctor command reports the
resolved resources and system readiness. Run
`.venv/bin/tt-finetune doctor --smoke --json` when a supported card is
available to check a tiny accelerator operation. The launcher enforces a
10 GiB available HOST-memory reserve above its workload budget. Allow disk
space for weights, compilation, checkpoints and exports, and use separate
output directories for concurrent training invocations.

`"tt-finetune==${TT_FINETUNE_VERSION}"` without extras installs the base
training dependencies.
See the bundle's `WHEEL_SHA256SUMS`, `DEPENDENCY_WHEELS.json`, `HOST_ABI.json`,
`ACCEPTANCE.md`, and `CHANGELOG.md` for hashes, platform evidence and coverage.

## Verify the installation

```bash
.venv/bin/python -c 'import tt_finetune; print(tt_finetune.__version__, tt_finetune.__file__)'
.venv/bin/python "$TT_FINETUNE_RELEASE_DIR/examples/train.py" --write-config-only
.venv/bin/tt-finetune train training.yaml --dry-run --limit 5
```

The example constructs `FastTTModel`, `LoRAConfig`, `TrainingArguments` and
`SFTTrainer` directly. It uses five prompt-response records, BF16 LoRA at
R8/B1/S128, and a pinned Qwen2.5-0.5B checkpoint. Model weights, tokenizers and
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
