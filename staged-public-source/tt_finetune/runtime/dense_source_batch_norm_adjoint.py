"""Literal BF16 input VJP from the independently saved original TT graph.

Source14112 TTIR %7..%43, including its variance reconstruction and every
original BF16 rounding/reduction boundary. Immutable one/epsilon/width are
explicit DATA ports, never compiler-created constants that can alias mutable
BatchNormTraining running statistics. This is not a raw LayerNorm formula.
"""
import torch


def source_bf16_batch_norm_input_vjp(source, mean, rstd, weight, gradient, *,
                                    one_rows, epsilon_rows, epsilon_scalar, width_scalar):
    if source.ndim != 3 or source.shape[0] != 1:
        raise ValueError("Source input VJP needs its original flattened (1,rows,width) caller")
    _, rows, width = source.shape
    expected = ((mean, (rows,)), (rstd, (rows,)), (weight, (width,)),
        (gradient, (1, rows, width)), (one_rows, (rows,)), (epsilon_rows, (rows,)),
        (epsilon_scalar, ()), (width_scalar, ()))
    if (source.dtype != torch.bfloat16 or any(not isinstance(value, torch.Tensor)
            or value.shape != shape or value.dtype != torch.bfloat16 or value.device != source.device
            for value, shape in expected)):
        raise ValueError("Source input VJP preserves every original BF16 input/statistic/constant port")

    # Keep this spelling/order aligned with the pinned original TTIR. In
    # particular do not replace the sqrt/div reconstruction with FP32 xhat.
    reciprocal = one_rows / rstd                         # original %7
    variance = reciprocal * reciprocal                   # original %8
    variance = variance - epsilon_rows                   # original %9
    gamma = weight.reshape(1, 1, width).expand(1, rows, width)
    weighted = gradient * gamma                         # original %12
    alpha = one_rows.reshape(1, rows, 1).expand(1, rows, width)
    average = mean.reshape(1, rows, 1).expand(1, rows, width)
    var = variance.reshape(1, rows, 1).expand(1, rows, width)
    eps = epsilon_scalar.reshape(1, 1, 1).expand(1, rows, width)
    centered = source - average                         # original %22
    variance_eps = var + eps                            # original %23
    deviation = torch.sqrt(variance_eps)                 # original %24
    count = width_scalar.reshape(1, 1, 1).expand(1, rows, width)
    scaled = weighted * count                           # original %29
    sum_dy = weighted.sum((0, 2), keepdim=False)          # original %30
    sum_dy = sum_dy.reshape(1, rows, 1).expand(1, rows, width)
    product = weighted * centered                       # original %33
    sum_product = product.sum((0, 2), keepdim=False)      # original %34
    sum_product = sum_product.reshape(1, rows, 1).expand(1, rows, width)
    product_centered = sum_product * centered            # original %37
    correction = product_centered / variance_eps         # original %38
    inner = scaled - sum_dy                             # original %39
    inner = inner - correction                          # original %40
    factor = alpha / deviation                          # original %41
    factor = factor / count                             # original %42
    return factor * inner                               # original %43
