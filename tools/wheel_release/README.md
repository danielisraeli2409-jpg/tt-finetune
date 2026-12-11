# Local Blackhole wheels

The build joins the four package components from one Git revision with the
coordinated SDK runtime and its six sealed payload wheels. When the release
version changes, it rewrites the seven SDK wheel wrappers and pins every
runtime dependency to the new release version. It verifies each payload
member's digest and permissions after writing the wheel. The sealed SDK
manifest, identity and installed resource bytes stay identical. The public
distribution requires the four components through `tt-finetune-core`.
Assembly checks that all twelve wheels use one version, each wheel stays below
100 MB, and every installed path has one owner.

`build_local_wheels.py` and `runtime_resolver.py` come from
`tt-finetune-next/handoffs/parallel-packaging-20261110`. The original SHA-256
digests are preserved here for historical provenance. They describe the
original handoff, not the current file hashes. The active wheel writer now
uses the repository URL for future builds. The archived 0.3 packaging inputs
and the already published wheel bytes are unchanged. The template's version
and staging layout still need reconciliation as part of the independent
source-build work; they are not a supported build-from-checkout procedure.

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

```sh
python3.12 tools/wheel_release/build_release.py fetch-dependencies "$RELEASE/dependencies"
python3.12 tools/wheel_release/build_release.py assemble \
    --revision "$SOURCE_COMMIT" \
    --sdk-wheelhouse "$SEALED_SDK_WHEELHOUSE" \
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
