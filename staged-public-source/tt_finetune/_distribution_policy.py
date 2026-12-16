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


# Preserve research notes and local acceptance logs in Git, outside the user wheels.
INTERNAL_REPORTS = frozenset({
    "tt_finetune/docs/ALL_DENSE_NATIVE_DEVELOPMENT.md",
    "tt_finetune/docs/LONG_SEQUENCE_ATTENTION_RECONCILIATION.md",
    "tt_finetune/docs/LONG_SEQUENCE_ATTENTION_RECONCILIATION_EVIDENCE.json",
    "tt_finetune/docs/NATIVE_COVERAGE_CLOSURE.md",
    "tt_finetune/docs/PRODUCT_ROADMAP.md",
    "tt_finetune/docs/PUBLIC_API_REPORT.md",
    "tt_finetune/docs/QWEN_NATIVE_CLOSURE.md",
})


def include_distribution_path(path):
    name = str(path).replace("\\", "/")
    # Preserve patch evidence in the worktree without shipping stale sources.
    return (name not in EXCLUDED_PRECISION_PATHS and name not in INTERNAL_REPORTS
            and not name.endswith((".orig", ".rej")))
