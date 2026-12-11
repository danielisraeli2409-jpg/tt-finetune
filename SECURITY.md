# Security policy

TT-Finetune is an experimental training library. Version 0.3 is a pre-release; no long-term security maintenance commitment is currently established.

## Reporting a vulnerability

If private vulnerability reporting is available, use the repository's [Security advisories](https://github.com/danielisraeli2409-jpg/tt-finetune/security/advisories) page to report a vulnerability privately. If it is not available, open a brief issue requesting a private reporting channel, without posting exploit details, credentials, private data or sensitive logs.

Please include the affected version, platform, minimal reproduction, impact, and any relevant sanitized diagnostics. Coordinate disclosure with the maintainers before publishing sensitive details. There is no guaranteed response timeline.

## Safe operation and dependency trust

- Install only trusted, hash-verified release files and dependencies.
- Load model checkpoints, datasets, custom templates and Python model code only from sources you trust. Do not enable remote model code without reviewing it.
- Do not load untrusted Python-serialized checkpoints, including arbitrary `.pth` files.
- Keep drivers, firmware, the operating system and dependencies maintained.
- Follow Tenstorrent's hardware safety requirements; stop a workload if abnormal power or hardware behavior occurs and contact the hardware vendor.

Reports involving hardware or third-party dependencies may need coordination with their respective vendors. A successful CI run does not establish that the full distribution is security-audited.
