"""Extract diagnostic TT IR from an existing XLA serialized cache entry.

This does not deserialize or execute the cached program. In particular it
does not imply that PJRT supports cross-process executable reuse.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import tt_finetune  # noqa: F401
from ttxla_tools.serialization import parse_executable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    payload = args.entry.read_bytes()
    offset = payload.find(b"TTSERv00")
    if offset < 0:
        raise ValueError("No TT serialized executable header in cache entry")
    ttir, ttnn, _ = parse_executable(io.BytesIO(payload[offset:]))
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for dialect, text in (("ttir", ttir), ("ttnn", ttnn)):
        path = args.output_prefix.with_suffix(f".{dialect}.mlir")
        path.write_text(text, encoding="utf-8")
        print(f"{dialect}: {len(text)} characters -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
