"""Shared observed BF16 query phases, not aggregate attention score scaling.

Each scalar operation retains its own FP32 arithmetic/BF16 output boundary.
Consumers must separately prove placement relative to positional transforms.
The XLA path uses the existing word-exact scalar owner, never host replay.
"""
import torch


def apply_bf16_query_phases(value, operations, *, device, destinations, backward=False, operand_role='query'):
    if operand_role not in ('query','key'):
        raise ValueError('BF16 scalar phases require an explicit query/key operand identity')
    operations = tuple(reversed(operations)) if backward else operations
    if not operations:
        return value
    if value.dtype != torch.bfloat16 or value.device != torch.device(device):
        raise ValueError('query phases require the actual BF16 execution operand')
    if torch.device(device).type == 'xla':
        from tt_finetune.kernels.tt_lang_bf16_scalar_boundary import build_bf16_scalar_boundary
        columns = value.shape[-1] if value.ndim == 2 else value.shape[-2] * value.shape[-1]
        matrix = value if value.ndim == 2 else value.reshape(-1, columns)
        operation = build_bf16_scalar_boundary(
            rows=matrix.shape[0], columns=columns, operations=operations)
        result = operation(matrix, destinations.buffer(
            operand_role+'_scale.backward' if backward else operand_role+'_scale.forward', tuple(matrix.shape)))
        return result if value.ndim == 2 else result.reshape_as(value)
    for operation, scalar in operations:
        value = (value.float() * scalar if operation == 'mul' else value.float() / scalar).to(torch.bfloat16)
    return value
