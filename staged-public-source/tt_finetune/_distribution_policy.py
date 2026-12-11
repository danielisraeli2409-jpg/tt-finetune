"""Exact component exclusions for the BF16 public distribution.

Never filter by fp32/bfp substrings: BF16 execution depends on internal FP32
LoRA, gradients, moments, norms, attention and physical-word utilities.
"""
EXCLUDED_PRECISION_PATHS = frozenset({
    "tt_finetune/runtime/native_fp32_training.py",
    "tt_finetune/runtime/native_bfp_training.py",
    "tt_finetune/runtime/dense_source_fp32_factory.py",
    "tt_finetune/runtime/dense_source_fp32_projection_contract.py",
})


def include_distribution_path(path):
    name = str(path).replace("\\", "/")
    # Preserve patch evidence in the worktree without shipping stale sources.
    return name not in EXCLUDED_PRECISION_PATHS and not name.endswith((".orig", ".rej"))
