# Developing TT-Finetune

Use the [0.3.1 tag](https://github.com/danielisraeli2409-jpg/tt-finetune/tree/v0.3.1) to inspect the first public snapshot of the released sources. The engine, Python package, tools and verification code are in this repository. The [source guide](SOURCE_BUILD.md) explains the input lock and the historical 0.3 workflow.

## Verify changes

- Follow the [CPU checks](CONTRIBUTING.md#cpu-checks) for public input handling, training configuration, the terminal and CLI errors. They run without accelerator access.
- `bash build.sh check` verifies the unchanged 0.3.1 tree. New development commits can run `python3.12 -IB verification/verify_031.py` to check release metadata separately. Keep the original hashes frozen.
- For numerical or placement changes, pin the actual checkpoint revision, data, precision, adapter targets, optimizer, accumulation schedule and device. Preserve the host memory reserve, device lease and reset guards. Verify committed updates, loss words, optimizer state, checkpoint cursor, adapter tensors and device release.
- Report cold start separately from recurring execution. A new execution path must identify its physical checks and their scope. Distinguish measured allocation receipts from admission estimates.

The [acceptance record](ACCEPTANCE.md) separates earlier campaign results from the final installed controls. Keep first attempts and their original build identities when recording further results.
