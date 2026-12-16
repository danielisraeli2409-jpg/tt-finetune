#!/usr/bin/env bash
# Entry points for the 0.3.1 source and the archived 0.3 rebuild.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
legacy=35f7813fe22ba2d5198ec7a1bb86b695dbf69df7
if (( $# == 0 )); then set -- check; fi
case "$1" in
  check)
    shift
    exec python3.12 -IB "$root/verification/verify_031.py" --source "$@"
    ;;
  offline)
    shift
    python3.12 -IB "$root/verification/verify_031.py" --source
    exec python3.12 -IB "$root/tools/release_sdk/offline.py" "$@"
    ;;
  legacy-check|host|reproduce-0.3)
    if [[ "$1" == legacy-check ]]; then shift; set -- check "$@"; fi
    if ! git -C "$root" cat-file -e "$legacy^{commit}" 2>/dev/null; then
      echo "The 0.3 workflow needs a full clone with the original history. See SOURCE_BUILD.md." >&2
      exit 1
    fi
    tmp="$(mktemp -d)"
    trap 'rm -rf -- "$tmp"' EXIT
    git clone --quiet --no-hardlinks --no-checkout --local "$root" "$tmp/source"
    git -C "$tmp/source" checkout --quiet --detach "$legacy"
    bash "$tmp/source/build.sh" "$@"
    ;;
  *)
    echo 'Usage: bash build.sh {check [--github] [--pypi]|offline INPUTS DEPS OUTPUT [--jobs N]|legacy-check|host|reproduce-0.3}' >&2
    exit 2
    ;;
esac
