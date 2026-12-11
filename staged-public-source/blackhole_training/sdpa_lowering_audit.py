"""Read-only audit of generic-form TTNN attention IR, not kernel semantics."""
import re


def audit_sdpa_lowering(ir: str, sequence: int, *, batch: int = 1,
                       query_heads: int = 16) -> dict:
    """Distinguish score producers from equal-shaped Q/output at S == D.

    The diagnostic emits one generic-form operation per line. A bare shape
    search is invalid: at S == head_dim, Q and Flash outputs also look S x S.
    Count only score-producing matmul/softmax results, never input signatures
    or layout conversions. Flash-op presence is an independent admission gate.
    """
    shape = re.compile(rf"tensor<{batch}x{query_heads}x{sequence}x{sequence}x(?:bf16|f32)(?:,|>)")
    producers = []
    for line in ir.splitlines():
        match = re.search(r'"(ttnn\.(?:matmul|softmax))"\(', line)
        if match and " -> " in line and shape.search(line.split(" -> ", 1)[1]):
            producers.append(match.group(1))
    return {
        "flash_ops": len(re.findall(r'"ttnn.scaled_dot_product_attention"\(', ir)),
        "full_scores": bool(producers),
        "score_producers": producers,
    }
