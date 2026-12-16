# Local Blackhole wheels

The local release contains 13 coordinated distributions. The installer
resolves the main package, core, data, engine, kernels, runtime and seven
payloads. Six payloads carry the original SDK. The engine pins payload 007
for the modified libraries and worker roles that enforce deferred resource
plans. Keep its identity paired with the base SDK and the engine.

Use the [offline source procedure](release_bundle/BUILD.md) for reproducible
assembly. The driver verifies the input archives before compiling, then
rebuilds TT-Metal, TTNN, the native roles and the public wheels in an isolated
namespace. The final verification step runs in a separate clean installation.
The wheel builder checks package versions, ownership and the size of each file.

`build_local_wheels.py` and `runtime_resolver.py` come from
`tt-finetune-next/handoffs/parallel-packaging-20261110`. The original SHA-256
digests are preserved here.

| File | Original SHA-256 |
| --- | --- |
| `build_local_wheels.py` | `f71565f9152912d8328933a953182137837612d24c951a7d78cc0df20f24d7aa` |
| `runtime_resolver.py` | `a467fdd0d58e3516f8198bacc7a9d9b34ca0c97157c2911975b36fefa46eb435` |

The wheel writer fixes the timestamp on `RECORD` so assembly of an identical
payload is deterministic. The coordinated release build requires every source
relocation to be present in the pinned Git source. The SDK wheel hashes come
from the qualified SDK bundle recorded in the December 5 local build receipt.
`dependency-baseline.json` starts with the December 5 installed API versions
and pins the two additional requirements verified against the embedded
Tenstorrent SDK metadata. PyTorch uses the exact CPython 3.12 CPU build and
can be resolved from the offline dependency wheelhouse.

For maintainers running the packaging subcommand separately, use the sealed
directory produced by `tools/release_sdk/seal.py` for `SEALED_DEFERRED_SDK`.
The complete offline build also copies the source kit and verifies the build
and toolchain receipts.

```sh
python3.12 tools/wheel_release/build_release.py fetch-dependencies "$RELEASE/dependencies"
python3.12 tools/wheel_release/build_release.py assemble \
    --revision "$SOURCE_COMMIT" \
    --sdk-wheelhouse "$SEALED_SDK_WHEELHOUSE" \
    --deferred-sdk "$SEALED_DEFERRED_SDK" \
    --dependencies "$RELEASE/dependencies" \
    --host-abi "$HOST_ABI_AUDIT" \
    --work "$RELEASE/build/assembly" \
    --output "$RELEASE/wheelhouse"
```

The assembler builds the reusable Native host tools from the pinned source
using the installed SDK payload and host compiler. The host build uses the
verified default SDK cache associated with its registered hardware lease
namespace. Supply `--prebuilt` to reuse
the tools only if the source, build recipe, SDK, ABI and each binary hash still
verify. With `--prebuilt`, `--sdk-cache` can reuse an already extracted SDK
directory, which is rechecked against the sealed manifest. The build's
installation of its tool inputs uses local wheel archives.

`WHEEL_BUILD.json` records the source, toolchain and wheel identities.
`WHEEL_SHA256SUMS` verifies the project archives. `DEPENDENCY_WHEELS.json`
records dependency metadata and `dependencies.lock` verifies its archives
during local installation. `SDK_DEPENDENCIES.json` verifies the read-only
embedded SDK package requirements against a base install resolved from the
staged local wheelhouses. The output receipts record assembly and provenance.
Standalone behavior is verified separately inside the installed environment.
The output directory includes the installation guide, examples, ABI audit,
dependency archives, and an offline Git source bundle and build inputs for
the approved checkout. The documented training path uses the installed
wheels without those source and build inputs.
