#!/usr/bin/env bash
# No installs, downloads, device access or publication.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 ]]; then
    set -- check
fi
if [[ "$1" == "reproduce-0.3" ]]; then
    shift
    exec python3.12 -B "$ROOT/tools/wheel_release/rebuild_frozen_release.py" "$@"
fi
exec python3.12 -B "$ROOT/tools/wheel_release/source_build.py" "$@"
