"""Explicit compiled-TT BF16 query literals, not the existing FP32 phase.

Only the separately selected prenorm composition uses these types. The scalar
kernel and accepted aligned/padded/default callers remain unchanged. This
represents the observed BF16 multiply literal, never a physical-padding scale.
"""
import math
import struct
import torch

from .dense_compiled_bf16_attention import DenseCompiledBF16Attention
from .dense_compiled_padded_bf16_attention import DenseCompiledPaddedBF16Attention

CONTRACT = 'compiled_tt_wrapped_bf16_query_multiply_literal_v1'


def compiled_query_literal_identity(operations):
    if (not operations or any(op!='mul' or isinstance(scale,bool) or not isinstance(scale,(int,float))
            or not math.isfinite(scale) or scale<=0 for op,scale in operations)):
        raise ValueError('compiled BF16 query literals require observed positive multiply-only phases')
    # Frozen scalar metadata only, as in the existing cached-key literal owner.
    effective = tuple((op,float(torch.tensor(scale,dtype=torch.float32).bfloat16().float()))
        for op,scale in operations)
    if any(not math.isfinite(scale) or scale<=0 for _,scale in effective):
        raise ValueError('compiled BF16 query multiply literal is not representable')
    return dict(contract=CONTRACT,literal_dtype='torch.bfloat16',output_dtype='torch.bfloat16',
        observed_operations=operations,effective_operations=effective,
        effective_FP32_scalar_bits=tuple((op,struct.unpack('<I',struct.pack('<f',scale))[0]) for op,scale in effective),
        numerical_accepted=False)


class _CompiledQueryLiteral:
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        compiled_query_literal_identity(self.query_scale_operations)

    def query_scale(self,value,*,backward=False):
        from .dense_query_scaling import apply_bf16_query_phases
        operations = compiled_query_literal_identity(self.query_scale_operations)['effective_operations']
        return apply_bf16_query_phases(value,operations,device=self.device,
            destinations=self.destinations,backward=backward)

    def provenance(self):
        value = super().provenance()
        value['query_scalar_identity'] = compiled_query_literal_identity(self.query_scale_operations)
        return value


class DenseCompiledBF16QueryAttention(_CompiledQueryLiteral,DenseCompiledBF16Attention):
    """Aligned compiled BF16-score/PV owner with an explicit query literal."""


class DenseCompiledPaddedBF16QueryAttention(_CompiledQueryLiteral,DenseCompiledPaddedBF16Attention):
    """Logical/padded transport unchanged; only the explicit scalar contract differs."""
