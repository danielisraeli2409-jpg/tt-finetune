# Rebuild TT-Finetune @DISTRIBUTION_VERSION@

The offline build uses the [Git bundle](build-inputs/source.bundle), the
source kit under `build-inputs/source-kit/` and the Python archives under
`dependencies/`. Keep this material separate from the wheels used to train.
Only install wheels from a trusted source. Check the external release digest
before extracting the bundle.

## Build host

Use x86-64 Linux, CPython 3.12 with venv, Git, bubblewrap with user namespaces,
GNU tar, zstd, xz, bzip2, GNU Make, binutils, CMake, Ninja, Clang and LLD 20,
and the host GNU C++ toolchain. The host needs development headers, coreutils
and a working native build environment. Check the exact compiler paths and
SHA-256 values in `tools/release_sdk/inputs.json` after checkout. The firmware
compiler is pinned at `/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++`.
The SDK build verifies these tools before compilation. Provide at least
32 GiB of free disk and keep more than 10 GiB of HOST memory available beyond
the active build. The build runs without access to a card or the network.

## Clean rebuild

Set `TT_FINETUNE_INPUT_BUNDLE` to the extracted release directory. Use an
empty working directory with space for both the source and build output.

```bash
set -euo pipefail
export TT_FINETUNE_INPUT_BUNDLE=/absolute/path/to/tt-finetune-release
B="$TT_FINETUNE_INPUT_BUNDLE"
OUT="$PWD/rebuilt-tt-finetune"
git init tt-finetune-source
git -C tt-finetune-source fetch "$B/build-inputs/source.bundle" HEAD
git -C tt-finetune-source checkout --detach FETCH_HEAD
REV=$(python3.12 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["canonical_commit"])' "$B/WHEEL_BUILD.json")
test "$(git -C tt-finetune-source rev-parse HEAD)" = "$REV"
cd tt-finetune-source
python3.12 -I -B tools/release_sdk/offline.py \
  "$B/build-inputs/source-kit" "$B/dependencies" "$OUT" --jobs 5
test -s "$OUT/product/OFFLINE_BUILD.json"
```

The input lock in `tools/release_sdk/distribution-inputs.json` covers the
SDK sources, tool inputs, original binary dependencies and Python wheels.
The build regenerates the modified TT-Metal and TTNN libraries, native
controllers, workers and host helpers. It consumes pinned vendor components
for TT-XLA/PJRT, the compiler and firmware tools. It checks the generated
headers, role dependencies and toolchain before sealing the result.

Use `product/WHEEL_BUILD.json`, `product/OFFLINE_BUILD.json` and the build
logs to audit the output. The [original build manifest](WHEEL_BUILD.json)
records the source revision and wheel hashes. Rebuilt wheels need their own
installed numerical and hardware verification. See [installation](README.md)
and the [original acceptance record](ACCEPTANCE.md).
