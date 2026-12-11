# Rebuild this TT-Finetune release

Installing and training use the wheels in this directory. Rebuilding uses
the exact Git source and tool inputs under [build-inputs](build-inputs/source.bundle).
The [wheel build manifest](WHEEL_BUILD.json) pins that source, the original
SDK archives, the compatible prebuilt HOST tools, and the wheel hashes. The
[dependency manifest](DEPENDENCY_WHEELS.json) pins the offline Python archives.
The build needs CPython 3.12, Git, and the [qualified HOST ABI](HOST_ABI.json).

Use a fresh checkout and output directory. Set `TT_FINETUNE_INPUT_BUNDLE`
to the absolute path of this release bundle.

```sh
export TT_FINETUNE_INPUT_BUNDLE=/absolute/path/to/tt-finetune-release
export TT_FINETUNE_BUILD_OUTPUT="$PWD/rebuilt-tt-finetune"
export TT_FINETUNE_SOURCE_CHECKOUT="$PWD/tt-finetune-source"

git init "$TT_FINETUNE_SOURCE_CHECKOUT"
git -C "$TT_FINETUNE_SOURCE_CHECKOUT" fetch \
  "$TT_FINETUNE_INPUT_BUNDLE/build-inputs/source.bundle" HEAD
git -C "$TT_FINETUNE_SOURCE_CHECKOUT" checkout --detach FETCH_HEAD

TT_FINETUNE_RELEASE_REVISION=$(python3.12 -c \
  'import json, sys; print(json.load(open(sys.argv[1]))["canonical_commit"])' \
  "$TT_FINETUNE_INPUT_BUNDLE/WHEEL_BUILD.json")
test "$(git -C "$TT_FINETUNE_SOURCE_CHECKOUT" rev-parse HEAD)" = "$TT_FINETUNE_RELEASE_REVISION"

cd "$TT_FINETUNE_SOURCE_CHECKOUT"
python3.12 -B tools/wheel_release/build_release.py assemble \
  --revision "$TT_FINETUNE_RELEASE_REVISION" \
  --sdk-wheelhouse "$TT_FINETUNE_INPUT_BUNDLE/build-inputs/sdk-wheels" \
  --dependencies "$TT_FINETUNE_INPUT_BUNDLE/dependencies" \
  --prebuilt "$TT_FINETUNE_INPUT_BUNDLE/build-inputs/native-host-prebuilt" \
  --host-abi "$TT_FINETUNE_INPUT_BUNDLE/HOST_ABI.json" \
  --work "$TT_FINETUNE_BUILD_OUTPUT/assembly" \
  --output "$TT_FINETUNE_BUILD_OUTPUT/wheelhouse"
```

The SDK inputs are the original build archives. The retagged SDK wheels in
`wheelhouse/` are the installed distribution components. The builder checks
the matching native tool manifests and installs its tooling offline. It verifies
the new versioned wheel set, the locked dependencies, the documentation links,
and the shipped example. The standalone install test is a separate acceptance
step for any rebuilt bundle.
