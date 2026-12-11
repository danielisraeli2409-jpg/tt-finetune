# Independent source-build development

This is the first stage of replacing the historical release assembly with a
clean, checkout-based build. It is not yet a complete source-to-12-wheels
release builder. The frozen v0.3 packages and historical qualification
authorities are not modified.

## Check a fresh clone

Requires CPython 3.12 on Linux x86-64 for compilation. The source-only check
uses only the standard library.

```bash
git clone https://github.com/danielisraeli2409-jpg/tt-finetune.git
cd tt-finetune
bash build.sh check
```

The check validates the 202 pinned Native source files and the compiler helper
source identities. It reports missing historical staging files separately
from verified source inputs. The SDK and historical ELF authorities must not
be inferred from filenames alone.

## Compile local candidate HOST tools

Use an idle, appropriately provisioned Linux x86-64 build host with CPython
3.12, C++20-capable g++, and binutils. The build runs one compiler at a time,
requires 26 GiB available memory before each compile, stops on loss of the
10 GiB reserve, and requires at least 5 GiB free disk. It does not open a
Blackhole device, modify the checkout, change the installed runtime or upload
anything. Do not run it concurrently with training.

Three creator/retention helpers can be compiled without a Tenstorrent SDK:

```bash
bash build.sh host --helpers-only --output "$HOME/ttf-helpers-candidate"
```

To compile the complete five-tool HOST roster, supply a locally available,
authorized, exact SDK tree and its manifest:

```bash
bash build.sh host \
  --sdk-root /absolute/path/to/verified-sdk-tree \
  --sdk-manifest /absolute/path/to/SDK_MANIFEST.json \
  --output "$HOME/ttf-host-candidate"
```

Both the SDK inventory and every pinned runtime input are verified before
compilation. The candidate compiler uses the original command template with
explicit checkout and SDK paths, and explicitly appends `-mtls-dialect=gnu`,
which the original portable-host compiler wrapper supplied. The wrapper hash
and the real GCC executable hash identify different files. The output includes the commands, compiler
logs, ELF inspection and a new CANDIDATE_HOST_BUILD.json receipt. The receipt
does not qualify the tools for use by the released engine. No historical
hash or numerical acceptance record is changed.

## Compare rebuilt tools

The first clean-clone build completed all five HOST tools, using the final
verified SDK. Its initial comparison with the released binaries found 0/5
byte-identical artifacts, 5/5 matching dynamic export sets, 4/5 matching
dynamic import sets and 3/5 matching examined dynamic link contracts. That
initial build omitted the historical wrapper's GNU TLS flag. The next local
build completed all five tools with the flag; all five matched the
pre-relocation reference in size and examined dynamic import/export sets.
Three matched the dynamic link contract; two link against the final SDK's
renamed libraries. None was byte-identical. The log also confirmed embedded
source path differences. No device qualification was performed.

Use `--path-layout historical` with `build.sh host` to test the effect of
mapping embedded source and SDK paths to the historical recorded layout
without accessing those directories. For new builds, `--path-layout canonical`
uses stable virtual paths under `/usr/src/tt-finetune`. The default `local`
retains the previous behavior. Both optional layouts use GCC's
`-ffile-prefix-map`; neither changes runtime linkage or historical acceptance.
The first historical-path candidate compiled successfully: 3/5 byte-identical
artifacts (all three creator/retention executables), 3/5 identical `.text`
sections, 4/5 identical `.rodata` sections, and 5/5 matching examined dynamic
imports and exports. Both shared objects still differ and retain the final
SDK's renamed dependencies. These are maintainer-reported local comparisons,
not a fresh installed-release or device acceptance result.

Compare a new candidate with the hash-pinned historical HOST tools from
before final ELF relocation:

```bash
python3.12 tools/wheel_release/compare_host.py \
  --reference /absolute/path/to/pre-relocation-native-prebuilt \
  --candidate /absolute/path/to/candidate-host-output
```

For an isolated comparison against the original SDK, use the explicit
`--sdk-profile historical` option with `--path-layout historical`. Supply the
original SDK tree and either its exact manifest (`--sdk-manifest`) or the
hash-pinned local original runtime wheel (`--sdk-runtime-wheel`). The tool
checks the complete original tree and the original runtime dependency pins;
the default `final` profile retains the final SDK checks. Historical-profile
outputs are diagnostic candidates and must not be installed or published as
final-SDK artifacts.

### Verified historical HOST reconstruction

The maintainer's subsequent clean-checkout build using the verified original
SDK, GNU TLS flag, and historical path layout reproduced **all five original
pre-relocation HOST binaries byte for byte** (4,825,904 bytes total).
The comparison reported 5/5 exact full-file hashes, executable text, read-only
data, dynamic import and export sets, and dynamic link contracts. All 202
pinned Native source files and SDK input identities passed before and after
the build. This is local maintainer-reported evidence, not independent CI
compilation or new hardware qualification.

The next separate gate is relocation of the two shared objects to the final
SDK's private SONAMEs and relative RUNPATH. The other three tools already
match the published identities. The diagnostic replay helper verifies the
five pre-relocation hashes and the original patchelf 0.19.3 executable hash,
patches only copies in a fresh directory, checks the text section and dynamic
linkage, and compares all five outputs with the pinned final 0.3 hashes.
The maintainer subsequently ran the replay on the source-built tools and
reported **5/5 exact final-release HOST binaries** (5,392,762 bytes). This
reproduces the two shared-object relocations as well as the unchanged helper
executables. It does not independently rebuild the SDK or qualify a new
installed training run.

```bash
python3.12 tools/wheel_release/replay_host_relocation.py \
  --candidate /absolute/path/to/bit-exact-historical-host \
  --patchelf /absolute/path/to/original/patchelf-0.19.3 \
  --output /absolute/path/to/new-relocated-host
```

Even a 5/5 final HOST match would not establish independent construction of
the full SDK or all twelve wheels, nor grant redistribution clearance.

The comparison examines ELF section bytes, dynamic symbols, dependencies,
and diagnostic source-path strings. The historical pre-relocation artifacts
were linked against a predecessor SDK, so different library names or other
relocation-related differences may remain. A source match, identical exports,
or even identical selected sections is not a new numerical qualification.

## Auxiliary engine ELF inputs

Three additional ELF derivations are outside the five-tool HOST roster:
the historical public-program metadata helper, embedding-backward repair,
and compiler-statistics interposer. Their original binary identities are
recorded in the portable derivation. The first two have source and recorded
build commands in the checkout. The separate diagnostic builder attempts to
recompile them from those recipes using the verified historical SDK and
checks the embedding repair's pinned compiler/header dependencies. It checks
the output hashes against the historical pre-relocation identities. These
outputs retain the historical absolute RUNPATH for comparison only; they must
not be loaded or installed.

```bash
python3.12 tools/wheel_release/build_aux_host.py \
  --sdk-root /absolute/path/to/verified-historical-sdk \
  --sdk-runtime-wheel /absolute/path/to/original-runtime.whl \
  --output /absolute/path/to/new-auxiliary-build
```

The maintainer subsequently rebuilt the embedding-backward repair with the
exact historical pre-relocation SHA-256. All 703 pinned compiler/header/link
inputs matched before and after compilation. The public-program metadata
helper failed to compile because a generated TT-MLIR header was missing from
the compiler's include search path. The header exists in the verified source
inventory under `device-headers-002/include`. The diagnostic builder now
adds that generated include root and its companion runtime include root;
the revised metadata compile succeeded but its SHA-256 differs from the
historical pre-relocation ELF. A comparison against the original headers
and compiler output remains necessary.
The separate `replay_aux_relocation.py` diagnostic attempts to reconstruct the
auxiliary ELF transformation on an exact pre-relocation input. It uses the
hash-pinned original wheel only to inspect the target linkage and compare
hashes, not as a source of candidate output bytes. The maintainer subsequently reproduced the final embedding-backward ELF
byte for byte (`c8996a9625f576e571b6a7d3dad541cb66ce2dd2aafdb96617c7f6a250f1ab83`).
The source and build script for the compiler-statistics interposer were
located in the historical handoff. The 4,316-byte interposer source matches
the handoff SHA-256 `d19313b5dad4cc7754ba024c6f1936015964e5603b1da4cc7059c5271c0b3bf0`.
The build script records TT-MLIR commit `9f06802f5494f41ccdce4d3f725462f7ce13cdc1`,
generated headers and the LLVM toolchain include roots. The new
`diagnose_remaining_host.py` uses those local header inputs for diagnostic
compilation only, records their observed dependency hashes, and compares the
outputs against the original ELF identities. No old build script or preload
control is executed. Independent acquisition of the header inputs and
source packaging remain open.

The maintainer subsequently reconstructed the compiler-statistics interposer
exactly from the recovered source, historical TT-MLIR/LLVM headers, and
verified SDK. The diagnostic recorded 608 local compiler/header/link
dependency identities and verified that they remained unchanged. Relocation
also reproduced the final released SHA-256
`2d259709b52449c11c20c24788b2564b501edc7887538a5baa5b9e263550e774`.
The exact 4,316-byte first-party source is now preserved in
[aux_sources/compiler_statistics_local](tools/wheel_release/aux_sources/compiler_statistics_local/).
This source recovery does not authorize redistribution of the external
toolchain/header bundle.

**Seven of the eight tracked engine ELF outputs are now final-release
byte-identical.** The eighth (public-program metadata) compiles successfully
with matching section bytes except `.comment`, `.note.gnu.build-id`,
`.strtab`, and `.symtab`. Its examined dynamic imports, exports, and link
contract match. The original GCC comment records Red Hat GCC 16.2.1-2
(20260819), while the current compiler is 16.2.1-3 (20261029). The original
source basename also differs from the recovered checkout name. The builder
now stages the same verified source bytes using the original basename, in a
private build directory. The subsequent maintainer comparison reported
28/30 inspected sections identical; only `.comment` and
`.note.gnu.build-id` differ. In particular, `.text`, `.rodata`, `.strtab`,
`.symtab`, and the dynamic and relocation sections match. The full
pre-relocation SHA-256 still differs. The optional
`--metadata-cc1plus` argument (metadata component only) permits a trusted
historical GCC frontend to be selected from a private directory, without
replacing the system compiler. The driver, headers, assembler and linker
remain those of the current host in this diagnostic. The maintainer obtained the signed Fedora 44 `gcc-c++-16.2.1-2.fc44.x86_64`
RPM, verified its package signature and digests, and selected its extracted
`cc1plus` (SHA-256
`59c2d552fcf1dac97ec1946b2d9c10da33b8c93e480470c264388ff906c15450`).
Compilation succeeded but the historical pre-relocation SHA-256 still did
not match (`f589f15e5feab4b41fe02b334d9b0173d9c820720bdd5b5c8a4f5be7f396b152`).
The optional `--metadata-crt-dir` argument permits the two historical
shared-object CRT inputs (`crtbeginS.o`, `crtendS.o`) to be selected from a
separate directory alongside the historical frontend. Their observed hashes
and actual selection are checked and recorded. The CRT experiment remains
untested; availability of the original signed GCC package is not established.
Neither experiment edits ELF identity metadata or replaces the host compiler.
Reproduction with the older toolchain remains a separate diagnostic, not a
reason to rewrite the original ELF identity. No new device qualification is
claimed.

## Reassemble the frozen twelve-wheel release

For the exact historical 0.3 release, the priority is now packaging rather
than continuing to reconstruct the eighth ELF's GCC identity. The
`bash build.sh reproduce-0.3` command uses seven hash-matching, previously
source-built final ELF artifacts and the already committed, hash-pinned
historical public-program metadata binary, applying its recorded final ELF
relocation to a private copy. It resolves all first-party installed source
members from the checkout or the frozen Git source commit
`d3d3cdc8298b14d0d3e9245ac9df63f16f2b8581`. It checks the full sealed final
SDK tree and its six compressed payload identities. If the original sealed
SDK part files are missing, it attempts deterministic regeneration from the
verified tree.

The original twelve local wheel archives are required as verified,
read-only packaging references. Their ZIP layout, dist-info metadata and
notices, and the otherwise missing historical
`native_prebuilt/manifest.before-portable.json` and two portable repair
qualification JSON receipts are reused explicitly. The helper
`restore_frozen_receipts.py` restores these three exact published JSON files
into the Git source-patch tree, after checking the complete original engine
wheel hash and each member identity. No acceptance claim is regenerated.
All other wheel body members must be resolved from Git or verified external
SDK/ELF inputs, never extracted from the reference wheels as build outputs.
The resulting archives are written anew and checked against the frozen
member digests, sizes, permissions, RECORD and complete wheel SHA-256s.
Any missing code or resource is reported instead of silently copied from
a wheel. No publication, installation or authority rewrite occurs.

```bash
bash build.sh reproduce-0.3 \
  --reference-wheelhouse /path/to/verified-local-0.3-wheels \
  --sdk-root /path/to/final-sdk \
  --sdk-manifest /path/to/SDK_MANIFEST.json \
  --sdk-parts /path/to/sealed-sdk-parts \
  --host-dir /path/to/rebuilt-final-host \
  --embedding /path/to/rebuilt-final/embedding_bw_repair.so \
  --statistics /path/to/rebuilt-final/libbn_statistics_cow_effects.so \
  --patchelf /path/to/patchelf-0.19.3 \
  --output /path/to/new-output
```

The `REBUILD_REPORT.json` separates byte-identical wheel archives from
identical installed member payloads with different ZIP bytes, and from
missing inputs. This command is a **frozen-release reconstruction using
explicit external inputs**, not a fully independent new source build;
the exact reference metadata, one historical prebuilt, the previous
source-build ELF outputs and the external SDK remain required. A
synthetic offline CI test exercises archive equality and missing-source
rejection. The maintainer's first complete replay produced 11/12 byte-identical
wheel archives and relocated the historical eighth ELF exactly. The engine
wheel was blocked only by two missing historical qualification JSON files.
The `--resume` option revalidates and retains the existing exact archives,
rebuilding only missing wheels. This continuation still requires a successful
local run to establish 12/12. The original release's redistribution review
remains open.

## Remaining source-to-wheel work

The supplied 0.3 build evidence establishes the final sealed SDK identity
and the predecessor audit, as summarized in
[source-build-inputs.json](tools/wheel_release/source-build-inputs.json).
The historical assembler still refers to the older SDK, wrapper version
and prebuilt-tool qualification contract. In particular, the current
portable loader checks an exact historical binary derivation and cannot
admit a different compiler output just because its source matches.

To complete the independent build:

1. Establish a complete authorized SDK acquisition/build recipe, including
   exact upstream revisions, patches, required license notices, and all
   external compiler and host libraries.
2. Rebuild and qualify the HOST tools and any required repair and metadata
   binaries. Produce new source/SDK/ABI-bound receipts, not rewritten
   historical hashes.
3. Integrate a separate candidate-admission path and test positive and
   corrupted-input cases. Preserve the published runtime's existing guards.
4. Stage the correct source and SDK versions, build the twelve coordinated
   components with a distinct candidate version, verify file ownership,
   hashes and dependency resolution, then perform a clean installation.
5. Run fresh device acceptance on a supported Blackhole host. Only after
   technical and redistribution review should a new release be published.

The source-build input summary is derived from historical maintainer records;
it is not the full upstream build recipe or a redistribution grant. See the
[open redistribution review](release_support/REDISTRIBUTION_REVIEW.md).
