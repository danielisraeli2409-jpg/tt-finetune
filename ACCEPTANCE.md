# TT-Finetune 0.3.1 verification

## Published package

On 16 December 2026, a clean Linux x86-64 environment with CPython 3.12.14 resolved `pip install tt-finetune` to 0.3.1 on PyPI. It had no development checkout, wheel cache or preinstalled TT-Finetune packages. All 13 product wheels matched the sealed build 56 SHA-256 values. The resolver also installed 93 third-party distributions. Imports, CLI startup, `pip check` and an explicit `tt-finetune doctor --smoke` passed.

The [unchanged example](tools/wheel_release/release_bundle/examples/train.py) used a hash-verified local copy of the pinned Qwen2.5-0.5B revision. It completed five BF16 LoRA updates on one Blackhole P150a with Full Resident execution at R8/B1/S128/G1. Losses were 9.4375, 5.28125, 6.875, 6.40625 and 7.0. The device closed cleanly. Training ran zero automatic smoke updates and zero Source updates.

Training frames, loss words, optimizer state at steps 2, 4 and 5, and all 96 exported adapter tensors matched the earlier installed build 24 control. The data-plan fingerprint changed with the automatic smoke default and PyArrow version. Reconstructing each fingerprint accounted for the difference. This test did not establish resume across changed environments.

See the [published hashes and hardware receipt](release_support/release-0.3.1.json). The `commit` field records the original build revision. The GitHub tag includes the same 3,795 source files plus repository documentation and CI. The [control identities](release_support/controls-0.3.1.json) describe the sealed candidate before publication. Their original publication flags are preserved.

## Targeted pre-publication controls

| Installed build | BF16 request | R / B / S / G | Outcome | Compared with |
|---|---|---|---|---|
| 55 | Qwen2.5-0.5B | 128 / 4 / 4096 / 1 | Bounded Resident, 24/24 | Build 29 RBS-07 |
| 55 | Qwen2.5-Coder-0.5B | 97 / 4 / 4096 / 1 | Automatic recovery from Full Resident to Layerwise, 5/5 | Build 40 NEW10 |
| 56 | Llama-3.2-1B-Instruct | 8 / 2 / 256 / 1 | Layerwise, 4/4, evaluation at step 3 | Frozen uninterrupted lifecycle and build 40 prefix/resume |

The public requests used automatic selection, fresh model caches and zero smoke or Source updates. All recorded training losses, optimizer clocks, complete packed optimizer states and exported adapter tensors matched their frozen references. Input frames or staged input tensors were checked for all three. The device was idle after each control. These are regression comparisons against existing implementations.

## Evidence boundaries

- Bounded Resident completed 552 regions and retired all 552 command buffers. Routed DRAM and L1 intervals had no overlaps or unmatched receipts. The runtime recorded zero unexpected training allocations. This scope excludes a complete SDK startup allocation trace.
- The first concurrent Coder attempt stopped before training at 9.74 GiB of available HOST memory. The 10 GiB reserve remained enforced. After clean release, the identical isolated request declined Full Resident during physical admission before any update. The engine chose Layerwise automatically. The physical verification matched the approved binding and reported zero unexpected allocations.
- The Llama run used eight examples and physical widths 128 and 256. Its held-out batch contained 254 supervised tokens. Evaluation loss was 8.1875 at step 3. The original Layerwise evaluation path passed memory admission and worker supervision. It has no deferred per-allocation receipt. The null unexpected-allocation field for evaluation means unmeasured.

## Distribution and presentation

The build 56 source commit is `1e5d58c955cdf9640719cd9306c70b3e36f07663`. The TT-Metal base is `40026a0bd42d7db8a7a7f2ce9324a28aace78743`. The [public manifest](release_support/release-0.3.1.json) identifies the SDK, wheels and source fingerprints. Twelve of the 13 wheels match build 55 byte for byte. Within the core wheel only the terminal renderer, README and wheel RECORD changed. Hardware results remain attributed to their actual build.

The 94-column terminal showed the evaluation value on the correct update. Record replays checked the five most recent rows, resolved target modules, actual dataset counts and omission of the evaluation column when disabled. Three invalid CLI configurations produced actionable errors and supported debug tracebacks. The offline installation passed dependency checks, three installed public tests and 167 native loader checks. All 13 wheels passed strict metadata checks. The development suite passed 166 tests and seven subtests.

The earlier build 40 ledger recorded 104 timing matches and one functional and numerical result without a matched timing reference. The full 105 cases were not rerun or reassigned to this build. See [control identities](release_support/controls-0.3.1.json), [timings](#installed-blackhole-controls) and [coverage limits](LIMITATIONS.md).

## Installed Blackhole controls

All times are in seconds. The fit column spans the public training call. Individual step measurements follow the executor's own observation boundary.

| Control | Build | Updates | Fit | Mean reported step |
|---|---|---:|---:|---:|
| Bounded Resident | 55 | 24 | 2873.469 | 38.298 |
| Automatic recovery | 55 | 5 | 3078.485 | 21.647 |
| Evaluation enabled | 56 | 4 | 248.483 | 41.067 |

The 24 Bounded Resident updates averaged 38.298070 seconds compared with 38.290288 on build 29 (+0.020% elapsed time). The Layerwise times include first use of a width and can include compilation. They do not establish steady-state throughput. Evaluation took 0.338 seconds.

The first concurrent attempt stopped at the HOST guard and is recorded separately. [Observations](release_support/observations-0.3.1.json) contains individual times, HOST headroom samples and scoped physical receipts. The evaluation memory estimate in [control identities](release_support/controls-0.3.1.json) is an admission bound, not a measured allocation peak.

## Earlier evidence

The [105-case ledger](release_support/qualification-0.3.1.csv) records each request’s originating build. [Additional first attempts](release_support/generality-0.3.1.csv) retain the one failed attempt. [Model coverage](MODEL_COVERAGE.md) explains the boundaries of those campaigns. Numerical matches here establish regression against the identified controls. They do not establish independent mathematical verification for every model.

The [0.3 acceptance record](https://github.com/danielisraeli2409-jpg/tt-finetune/blob/35f7813fe22ba2d5198ec7a1bb86b695dbf69df7/ACCEPTANCE.md) and [0.3 wheel manifest](release_support/release-0.3-manifest.json) remain available.
