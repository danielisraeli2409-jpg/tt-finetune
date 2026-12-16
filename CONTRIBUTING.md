# Contributing to TT-Finetune

Thank you for helping improve Blackhole fine-tuning.

## Before making changes

- Open an issue describing the problem, expected behavior and a minimal reproducible case, or submit a focused pull request.
- Use Linux and CPython 3.12. Read [installation requirements](staged-public-source/tt_finetune/docs/INSTALL.md) and [known limitations](staged-public-source/tt_finetune/docs/LIMITATIONS.md).
- Preserve the Native numerical, allocator and hardware safety contracts. Never work around a resource or safety guard merely to obtain a passing run.
- Keep source changes separate from generated artifacts and archived evidence. Do not commit model weights, caches, local environment paths, credentials, proprietary inputs or new third-party binaries.
- Confirm applicable licenses and provenance before contributing or redistributing third-party material.

## CPU checks

Run these commands from the repository root with a clean Python 3.12 virtual environment activated.

```bash
grep '^torch @ ' release_support/python-0.3.1.lock > "$VIRTUAL_ENV/torch.txt"
python -m pip install --no-deps -r "$VIRTUAL_ENV/torch.txt"
python -m pip install pytest==9.0.2 PyYAML==6.0.3 numpy==2.5.1 safetensors==0.8.0 'torch==2.11.0+cpu'
python -m pip check
export PYTHONPATH="$PWD/staged-public-source:$PWD"
python verification/verify_031.py
python -m pytest -q verification/test_public_input_validation.py verification/test_documented_example.py verification/test_public_terminal.py
```

These checks exercise source-level public input validation and the documented example's CPU configuration path. They do not build the release or open a device. See [source layout](SOURCE_LAYOUT.md) and [build instructions](SOURCE_BUILD.md) for source verification and the legacy rebuild.

## Reporting accelerator results

Include the exact package versions or commit, checkpoint identifier and revision, adapter type and target modules, rank, batch size, sequence length, precision, selected execution strategy, completed update count, and whether any fallback occurred. For performance comparisons, distinguish cold preparation from steady optimizer updates, identify the hardware and measurement scope, and retain relevant numerical evidence. Do not label a compilation-only or CPU-only check as a successful training run.

Remove personal information, secrets and private filesystem paths from logs before sharing. For security-sensitive findings, follow [SECURITY.md](SECURITY.md).

## Pull requests

Keep changes reviewable and describe their effect on the public API and numerical contracts. Add targeted regression coverage. Passing CPU CI is necessary but not sufficient for changes to device execution. New hardware claims require reproducible real-device evidence; release assets and historical checksums must not be silently replaced.
