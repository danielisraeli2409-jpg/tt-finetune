# TT-Finetune 0.3 — public acceptance record

[Release v0.3](https://github.com/danielisraeli2409-jpg/tt-finetune/releases/tag/v0.3) · [Release manifest](release_support/release-0.3-manifest.json) · [Historical model coverage](MODEL_COVERAGE.md)

## Released wheel set

The published release is a pre-release consisting of 12 coordinated wheels (537,821,191 bytes). GitHub's recorded asset sizes, upload status and SHA-256 digests were compared with the release manifest: all 12 matched. The version-specific [installation requirements](requirements-github-0.3.txt) pin the same wheel hashes and CPU PyTorch build.

| Check | Result |
| --- | --- |
| All 12 wheel assets present and uploaded | PASS |
| Asset size and SHA-256 metadata vs manifest | 12/12 PASS |
| Clean CPython 3.12 virtual environment on Fedora Linux, installation from GitHub assets | PASS, maintainer-reported terminal log |
| Installed component versions | 12/12 at 0.3 |
| `python -m pip check` | PASS |
| Public API imports and `TTTrainer is SFTTrainer` | PASS |
| CPU PyTorch version | 2.11.0+cpu |
| `tt-finetune --help` | PASS |

These are installation and API checks, not a certification of accelerator training. The table summarizes the maintainer's recorded installation output; the full original log and independent reproduction receipts are not yet published.

## Installed hardware qualification

The fresh GitHub-installed GPT-2 test at R8/B1/S128 initially declined before training because the automatic target selection did not admit a compatible numerical owner. Switching to explicit `target_modules="all-linear"` allowed compilation to begin. Completed training updates, adapter export and numerical comparisons for this specific fresh-install run have not yet been documented here.

The final 0.2.2 predecessor packaging evidence records five exact historical input frames, five exact direct-baseline losses, 49,152 matching physical state bytes, exact exports, zero Source optimizer updates, and 153/153 ELF inspection passes. The maintainer's later 0.3 manifest links its twelve wheels to the predecessor hashes. This remains predecessor evidence, not a fresh installed 0.3 qualification or a manylinux certification. Receipt digests and their scope are listed in [source-build input identities](tools/wheel_release/source-build-inputs.json).

Earlier candidate releases and development builds have extensive real-device training evidence. Their results must not be counted as fresh qualification of every configuration on the exact 0.3 wheel hashes. The [model coverage document](MODEL_COVERAGE.md) separates those historical results.

## Platform and distribution status

- Current wheels target Linux x86-64, CPython 3.12, with platform tags requiring glibc 2.39 or later.
- The original full HOST ABI audit receipts and installed hardware acceptance records are pending publication and hash binding to this release. No manylinux certification is asserted.
- Complete PyPI availability is not established by this record; it must be checked separately.
- The manifest records `redistribution_clearance: false`. Third-party redistribution review remains open. Do not interpret installation success as license clearance.

Use the read-only verification utility:

```bash
python3 verification/check_release_manifest.py
python3 verification/check_release_manifest.py --github --pypi
```

The first command checks local release metadata. The second queries remote release metadata, without downloading or installing wheel payloads. Neither verifies accelerator execution.
