#!/usr/bin/env bash
# Use the flatbuffers include directory from the pinned flatc build.
set -euo pipefail
includes=$(realpath -e "${1:?pass the FlatBuffers include directory}")
result=$(realpath -m "${2:?pass a fresh build output path}")
cd "$(dirname "$0")"/../../native_engine/resources/original-optimization/originals
assets=modular-compiled-training-20261028-001
test ! -e "$result"
test -f "$includes/flatbuffers/flatbuffers.h"
g++ -std=c++17 -O2 -I "$includes" -I "$assets/ttnn-opaque-programs-001" -I . \
    -x c++ -o "$result" - < modular_tiled_concat_linker_1261.cpp
sha256sum "$result" "$assets/tiled-concat-linker-build-1261/concat-linker"
