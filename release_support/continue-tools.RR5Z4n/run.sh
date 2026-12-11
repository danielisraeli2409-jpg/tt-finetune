#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T="$HOME/tt-finetune-release-test.bTVwWx"; W="$T/public-packaging.bXK7Cr"; D="$W/public-0.2.2.lyJBFL"
F="$D/bounded-release.Y6Wz9J"; G="$D/distribution-gate.SrUiXa"; OLD="$D/portable-runtime.vmXFcx/runtime-cache"
O="$OLD/1e8fb878444f9853424d6cb5737e544956e93fe2bc7b51e328a07dd0fec4ae5f"
R="$HOME/tt-finetune-local-releases/0.2.2-beta.8"; A="$W/tools/bin/python"; P="$W/portable-training.0vzIqH/.venv/bin/python"
Q=${TTF_SFPI_RESUME_DIR:?}; echo "WORKSPACE: $Q"; touch "$Q/NOT_FOR_UPLOAD"
(
set -euo pipefail
unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH TT_FINETUNE_NATIVE_INTEGRATION_CANDIDATE TT_FINETUNE_PORTABLE_COMPILER_PROBE
: # Existing stage verified above
docker run --rm --pull=never --user 0:0 --ulimit core=0:0 \
 --mount "type=bind,src=$Q,dst=/out" --mount "type=bind,src=$O,dst=/old,readonly" \
 --mount "type=bind,src=$HERE,dst=/scripts,readonly" \
 --mount "type=bind,src=$D/portable-elf-fixed.vHDVqo/patchelf-0.19.3,dst=/patch-tool,readonly" \
 --mount "type=bind,src=$D/portable-elf-fixed.vHDVqo/relocation-report.json,dst=/old-report.json,readonly" \
 ttf-packaging-audit:0.2.2b8 /opt/audit/bin/python -I -B -u /scripts/relocate_sfpi.py
"$A" -I -B -u "$HERE/seal.py" "$F" "$G" "$Q"
"$W/tools/bin/twine" check --strict "$Q/wheels/"*.whl
# Reuse the previous final audit in a completely fresh install, with no SDK,
# venv, host library directory, source checkout or accelerator mounted.
docker run --rm --network none --pull=never --user 0:0 --ulimit core=0:0 \
 --tmpfs /fresh:rw,exec,size=8g \
 --mount "type=bind,src=$Q/wheels,dst=/wheels,readonly" \
 --mount "type=bind,src=$R/dependencies,dst=/dependencies,readonly" \
 --mount "type=bind,src=$HERE,dst=/scripts,readonly" \
 --mount "type=bind,src=$Q,dst=/out" \
 -e HOME=/fresh/home -e XDG_CACHE_HOME=/fresh/cache -e TT_FINETUNE_RUNTIME_CACHE=/fresh/runtime -e PYTHONDONTWRITEBYTECODE=1 \
 ttf-packaging-audit:0.2.2b8 bash -euo pipefail -c '
    mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TT_FINETUNE_RUNTIME_CACHE"
    test ! -e /dev/tenstorrent
    python3 -m venv /fresh/venv
    P=/fresh/venv/bin/python
    "$P" -m pip --isolated install --no-index --no-cache-dir --only-binary=:all: --find-links /dependencies "torch==2.11.0+cpu" > /out/torch-install.log
    "$P" -m pip --isolated install --no-index --no-cache-dir --only-binary=:all: --find-links /wheels --find-links /dependencies --report /out/install.json tt-finetune > /out/ttf-install.log
    "$P" -m pip check
    "$P" -I -B -u /scripts/installed.py
    /opt/audit/bin/python -I -B -u /scripts/elf_audit.py
 '
# Optional one real-device end-to-end check on the changed toolchain, never
# rerun the historical baseline or a component campaign. Explicitly requested
# by passing --device-smoke; the default freezes the host-qualified candidate.
if [[ "${1:-}" == --device-smoke ]]; then
    if fuser -v /dev/tenstorrent/[0-9]*; then echo 'Device busy; stopping'; exit 1; fi
    unset TT_METAL_HOME TT_METAL_RUNTIME_ROOT TT_PJRT_PLUGIN_DIR TT_FINETUNE_SOURCE_QUALIFIED_SDK_REPAIRS TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR TT_FINETUNE_NATIVE_RUNTIME_CONFIG TT_METAL_VISIBLE_DEVICES
    export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TT_VISIBLE_DEVICES=0
    export XDG_CACHE_HOME="$Q/cache" XDG_STATE_HOME="$Q/state" TT_FINETUNE_RUNTIME_CACHE="$Q/runtime-cache"
    "$P" -m pip --isolated install --no-index --no-deps --no-cache-dir --force-reinstall "$Q/wheels/"tt_finetune_engine-*.whl "$Q/wheels/"tt_finetune_runtime*.whl
    "$P" -m pip check
    H="$HOME/model_zoo/reference-system-20261011/modular-compiled-training-20261028-001"
    (cd "$Q"; "$P" -I -B -u "$HERE/normal_smoke.py" "$H" "$Q" "$D/direct-baseline.UuK4VN")
    if fuser -v /dev/tenstorrent/[0-9]*; then echo 'Device still in use'; exit 1; fi
fi
# Preserve source publication inputs and the exact ELF substitution recipe.
# No network publication or legal assertion is made here.
cp -al -- "$G/source-publication" "$Q/source-publication"
cp -a "$Q/extra-host-sources" "$Q/extra-host-licenses" "$Q/extra-host-provenance.json" "$Q/source-publication/"
mkdir "$Q/source-publication/sfpi-debian-substitution"
cp -- "$HERE/stage.py" "$HERE/relocate_sfpi.py" "$HERE/seal.py" "$Q/sfpi-replacement.json" "$Q/source-publication/sfpi-debian-substitution/"
(cd "$Q/source-publication"; find . -type f ! -name SHA256SUMS ! -name SHA256SUMS.new -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.new; mv SHA256SUMS.new SHA256SUMS)
echo 'FINAL SFPI SUBSTITUTION AND COLD INSTALL / ELF AUDIT: PASS'  
echo 'WHEELS:' "$Q/wheels"
echo 'KNOWN CORRESPONDING SOURCE:' "$Q/source-publication"
echo 'NO UPLOAD: unresolved original SDK dependency provenance and source publication; PEP 600 review is not a certificate.'
) 2>&1 | tee "$Q/run.log"
