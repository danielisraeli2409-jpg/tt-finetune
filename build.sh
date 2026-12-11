#!/usr/bin/env bash
# No installs, downloads, device access or publication.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 ]]; then
    set -- check
fi
exec python3.12 -B "$ROOT/tools/wheel_release/source_build.py" "$@"
