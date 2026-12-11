"""Load an isolated PJRT binary for diagnostics without replacing the bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("module")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    plugin = args.plugin.resolve(strict=True)
    if plugin.name != "pjrt_plugin_tt.so":
        parser.error("candidate must be named pjrt_plugin_tt.so")
    import tt_finetune  # noqa: F401
    if "torch_xla" in sys.modules or "pjrt_plugin_tt" in sys.modules:
        raise RuntimeError("candidate selection must precede runtime initialization")
    os.environ["TT_PJRT_PLUGIN_DIR"] = str(plugin.parent)
    sys.argv = [args.module, *args.arguments]
    completed = False
    try:
        runpy.run_module(args.module, run_name="__main__")
        completed = True
    finally:
        libraries = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                            if ".so" in line and ("pjrt_plugin_tt" in line or "libTTMLIR" in line)})
        loaded = str(plugin) in libraries
        args.evidence.write_text(json.dumps(dict(
            requested_plugin=str(plugin), sha256=hashlib.sha256(plugin.read_bytes()).hexdigest(),
            candidate_loaded=loaded, completed=completed, libraries=libraries), indent=2)+"\n")
    if not loaded:
        raise AssertionError("candidate did not appear in actual loaded library paths")


if __name__ == "__main__":
    main()
