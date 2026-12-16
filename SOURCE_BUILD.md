# Rebuild TT-Finetune 0.3.1

Training only needs the [installed wheels and system prerequisites](README.md#installation). This guide is for maintainers rebuilding the engine and modified SDK. It uses the public Git tag, the SDK input archive, and a hash-locked set of Python wheels. It needs no training data, accelerator or private Git history.

## Verify the checkout

Use a full Git clone. The isolated builder creates a Git bundle from the current commit. GitHub's automatic source ZIP lacks that history.

```bash
git clone --branch v0.3.1 https://github.com/danielisraeli2409-jpg/tt-finetune.git
cd tt-finetune
bash build.sh check
```

This checks the 3,795 source identities from build 56, including modes and symlink targets, the tested training example, the 13-wheel manifest, the dependency lock and the coverage records. The original engine commit is `1e5d58c955cdf9640719cd9306c70b3e36f07663`. The public commit adds repository documentation, release metadata and CI. To compare the posted file sizes and SHA-256 digests against both services, run `bash build.sh check --github --pypi`.

## Get the inputs

Use an empty directory outside the checkout. This download step needs network access, CPython 3.12 on the target platform, curl, GNU tar and zstd. The [input lock](tools/release_sdk/distribution-inputs.json) covers 31 SDK inputs and 92 Python wheels. It includes pinned binary components for compiler, firmware and PJRT use. The build does not compile every upstream dependency from source.

```bash
set -euo pipefail
work="$(mktemp -d "$PWD/../tt-build.XXXXXXXX")"
url=https://github.com/danielisraeli2409-jpg/tt-finetune/releases/download/v0.3.1
kit=tt-finetune-0.3.1-build-inputs.tar.zst
curl -fL --retry 3 "$url/$kit" -o "$work/$kit"
python3.12 -IB - "$work/$kit" <<'PY'
import hashlib, json, pathlib, sys
path = pathlib.Path(sys.argv[1])
manifest = json.loads(pathlib.Path("release_support/release-0.3.1.json").read_bytes())
expected = next(r for r in manifest["resources"] if r["filename"] == path.name)
with path.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
        raise SystemExit("SDK input archive hash mismatch")
PY
tar --zstd --no-same-owner -xf "$work/$kit" -C "$work"
python3.12 -m venv "$work/venv"
"$work/venv/bin/python" -m pip --isolated download --no-deps --only-binary=:all: \
  --require-hashes -r release_support/python-0.3.1.lock -d "$work/dependencies"
```

Use the source kit only for rebuilding. Its SDK inputs include older pinned vendor payloads for the build tools. Do not install those as the 0.3.1 package set. The [release assets](https://github.com/danielisraeli2409-jpg/tt-finetune/releases/tag/v0.3.1) also contain third-party notices and a separate corresponding-source archive.

## Run the isolated build

The verified build uses x86-64 Linux, CPython 3.12 with venv, Git, bubblewrap with user namespaces, GNU tar, zstd, xz, bzip2, GNU Make, binutils, CMake, Ninja, Clang and LLD 20, the host GNU C++ toolchain and development headers. Provide at least 32 GiB free **after** collecting inputs and keep more than 10 GiB of available host memory beyond active build needs.

Check the exact paths and hashes in the [toolchain record](tools/release_sdk/inputs.json). The firmware compiler is pinned at `/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++`. A compatible application host alone may lack the pinned build tools. Keep the checkout clean, keep `work` set from the previous step and use a fresh output path.

```bash
bash build.sh offline "$work/source-kit" "$work/dependencies" "$work/rebuilt" --jobs 5
test -s "$work/rebuilt/product/OFFLINE_BUILD.json"
```

[The offline driver](tools/release_sdk/offline.py) verifies the input hashes, creates a new checkout in a network-isolated sandbox and runs the SDK and product builders without device access. It rebuilds modified TT-Metal and TTNN libraries, native controllers, workers and host helpers, and verifies the wheel contents. Inspect `product/OFFLINE_BUILD.json`, `product/WHEEL_BUILD.json` and `logs/` in the output. Rebuilt wheels carry their own provenance and require installed numerical and device checks before release.

## Reproduce 0.3

The [original instructions](https://github.com/danielisraeli2409-jpg/tt-finetune/blob/35f7813fe22ba2d5198ec7a1bb86b695dbf69df7/SOURCE_BUILD.md) describe the separate 12-wheel process. Its source, inputs and manifest are frozen. Use the following commands from a full clone.

```bash
bash build.sh legacy-check
bash build.sh reproduce-0.3 --help
git worktree add --detach ../tt-finetune-0.3 35f7813fe22ba2d5198ec7a1bb86b695dbf69df7
(cd ../tt-finetune-0.3 && bash build.sh check)
```

The `host` and `reproduce-0.3` shortcuts stage that exact commit in a temporary local clone. Pass absolute paths for persistent inputs and outputs. The older tooling and its tests run from the historical checkout.
