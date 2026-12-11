#!/usr/bin/env python3
"""One-off full-model liveness check for the Qwen 11008-wide fused MLP."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tt_finetune  # noqa: F401
from tt_finetune.runtime import execution_runtime
from tt_finetune import worker


def main() -> None:
    original = execution_runtime.pack_transformer_stack

    def diagnostic_pack(*args, **kwargs):
        packed = original(*args, **kwargs)
        # The current exact-attention diagnostic owner accepts only the
        # power-of-two 0.125 scale.  This one-off override is intentionally
        # outside production code: this run qualifies MLP lifecycle only.
        return replace(
            packed, shape=replace(packed.shape, attention_scale=0.125)
        )

    execution_runtime.pack_transformer_stack = diagnostic_pack
    sys.argv = [
        "tt-finetune-worker",
        "--config",
        "generated/configs/qwen25-medium-native-mlp.yaml",
    ]
    worker.main()


if __name__ == "__main__":
    main()
