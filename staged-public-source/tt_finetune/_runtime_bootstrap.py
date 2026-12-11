"""Locate the binary runtime bundled with the preview wheel."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def bundled_site_packages() -> Path:
    embedded=Path(__file__).resolve().parent / "_runtime" / "site-packages"
    if embedded.is_dir():return embedded
    try:
        from tt_finetune_runtime import default_site_packages
    except ModuleNotFoundError as error:
        if error.name!='tt_finetune_runtime':raise
        return embedded  # Existing source-only/documentation behavior.
    return default_site_packages()


def activate_bundled_runtime() -> Path:
    root = bundled_site_packages()
    if not root.is_dir():
        # Source-only development and documentation builds intentionally do
        # not carry the multi-hundred-megabyte binary runtime.
        return root
    text = str(root)
    if text not in sys.path:
        sys.path.insert(0, text)
    plugin = root / "pjrt_plugin_tt"
    # A controlled worker can inherit a qualified plugin/private toolchain.
    # Re-entering bootstrap must not replace those explicit runtime roots.
    # Ordinary installed use still receives the package-relative defaults.
    os.environ.setdefault("TT_PJRT_PLUGIN_DIR", str(plugin))
    os.environ.setdefault("TT_METAL_RUNTIME_ROOT", str(plugin / "tt-metal"))
    # Native resident programs reuse selected TTNN kernel sources at lowering
    # time.  The binary plugin already vendors the matching TT-Metal tree, so
    # expose that package-relative tree through the conventional source-root
    # variable as well.  Respect an explicit developer override.
    os.environ.setdefault("TT_METAL_HOME", str(plugin / "tt-metal"))
    # TT-Train operations embedded in the PJRT runtime refer to kernels by
    # paths rooted at ``tt-train/...``.  Those sources are package resources,
    # not part of TT-Metal's own root, so expose their parent through Metal's
    # supported package-independent kernel search path.  This is required for
    # FlashAttention forward/backward from an arbitrary working directory.
    ttml_resources = Path(__file__).resolve().parent / "_resources" / "ttml"
    if ttml_resources.is_dir():
        os.environ.setdefault("TT_METAL_KERNEL_PATH", str(ttml_resources))
        # TT-Train kernel sources include shared headers from the same logical
        # root (``#include \"tt-train/...\"``).  Metal adds the individual
        # kernel directory to the compiler, but not TT_METAL_KERNEL_PATH
        # itself, so expose this package root through GCC's supported include
        # search variable as well.  Preserve any host-provided include roots.
        include_roots = [
            item for item in os.environ.get("CPATH", "").split(os.pathsep)
            if item
        ]
        if str(ttml_resources) not in include_roots:
            include_roots.insert(0, str(ttml_resources))
            os.environ["CPATH"] = os.pathsep.join(include_roots)
    os.environ.setdefault("PJRT_DEVICE", "TT")
    os.environ.setdefault("XLA_STABLEHLO_COMPILE", "1")
    return root


RUNTIME_ROOT = activate_bundled_runtime()


__all__ = ["RUNTIME_ROOT", "activate_bundled_runtime", "bundled_site_packages"]
