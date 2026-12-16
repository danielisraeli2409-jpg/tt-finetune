# TTMLIR reference-DRAM matmul restoration

This is an isolated development component. It reconstructs the original runtime's
MatmulOp/LinearOp glue from upstream TTMLIR plus the accepted binary and qualified
schema. The historical patched source was not recovered. The SDK selector remains
the actual original/rebuilt SDK implementation; this patch adds no alternate
mathematical implementation, planner, or execution strategy.

`ttmlir-matmul.patch` modifies only upstream
`runtime/lib/ttnn/operations/matmul/matmul.cpp` and its existing `matmul.fbs`.
`ttmlir-matmul-source-contract.json` pins the two upstream/patched source identities,
the qualified schema, and the original runtime oracle. The patch restores the
`__tt_reference_dram_schedule` branch and already-qualified optional-output fields
for MatmulOp and LinearOp. SparseMatmul remains unchanged.

The generated MatmulOp/LinearOp classes and builders must match the qualified
schema bytes exactly. Marker plus explicit config retains each original fatal
collision diagnostic (Matmul and Linear have different message text). Linear bias
tile size uses the original dtype/data-format converter and tile-size function.
All other activation/compute handling and final matmul/linear calls remain intact.

## Focused reproduction

Run from the canonical development checkout, with the following existing inputs:

```bash
python3 tools/sdk_deferred_resources/build_ttmlir_matmul_check.py \
  --recipe "$VERIFIED_TTMLIR_COMPONENT_RESULT" \
  --ttmlir-source-root "$PINNED_TTMLIR_9F06802_SOURCE" \
  --flatc "$PINNED_FLATC" \
  --qualified-schema staged-public-source/tt_finetune/_resources/native_compiler/creators/qualified_schema_ordered_002.h \
  --output "$FRESH_OUTPUT_DIRECTORY"
```

The command above uses the original SDK libraries from the verified recipe.
Add `--native-library-manifest "$CANDIDATE_NATIVE_MANIFEST"` to test the rebuilt
SDK. Both modes reject the old interposition overlay and verify actual SDK loaded
library origins. The manifest mode validates native artifact hashes first. A fresh
output directory is required; all source copies, actual commands, dependency
hashes, generated schema, loader evidence and logs are retained there. The helper
runs one HOST compile and requires at least 10 GiB available HOST memory and
12 GiB free disk before starting.

## Evidence and scope

The focused fixture calls the real original runtime binary and the reconstructed
source side by side, using real SDK mock tensors, tensor-pool validation and the
real reference selector. It compares all forwarded arguments, chosen program
config, compute config, transpose flags, bias tile size, optional-output ownership,
activation handling and collision behavior. The final numerical calls are
intentionally captured before kernel execution. This proves glue and selector
composition, **not** numerical matmul output, physical fit, training, or complete
TTMLIR-runtime rebuild. No physical device is opened and no training update runs.

The namespaced translation-unit copy and final-call interception exist only in
`ttmlir_matmul_bindings.cpp`; neither is part of the production source patch.
The default engine and accepted releases are unchanged.

Final HOST evidence is under
`run-records/POST-BETA-ENGINE-20261210-001/DEFERRED_RESOURCE_CONSTRUCTION/MATMUL_RESTORE/ttmlir/`:

- `check-007-original-sdk`: original SDK, 32 cases / 221 checks.
- `check-008-matched-sdk`: rebuilt matched native SDK, 32 cases / 221 checks.
- `REPRODUCE.sh`, `VERIFIED.json`, `STATUS.md`: full commands, identities and limits.

Each final result must have top-level `status: PASS`; a C++ fixture PASS alone is
insufficient if the outer dependency, loader or diagnostic gate fails. Earlier
`check-001` through `check-006` are preserved development failures, not acceptance.
