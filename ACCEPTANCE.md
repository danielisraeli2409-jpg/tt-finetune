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

Fresh installation of the 0.3 wheels has been verified. Explicit `target_modules="all-linear"` is required for some models (e.g. GPT-2) where the automatic target policy selects an unsupported projection subset.

Historical development evidence and predecessor packaging results are documented in [MODEL_COVERAGE.md](MODEL_COVERAGE.md).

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
