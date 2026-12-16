"""Ordered BF16 scalar phases on the existing additive FP32-softmax program."""
from dataclasses import dataclass

import torch

from .tt_lang_bf16_scalar_boundary import scalar_boundary_bits
from .tt_lang_two_axis_canonical_bf16 import CanonicalBF16BackwardPlan, CanonicalBF16ForwardPlan
from .tt_lang_two_axis_canonical_bf16_softmax import _scalar_helpers
from .tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan, _once


@dataclass(frozen=True)
class BF16ScalarDropoutAttentionPlan(CanonicalDropoutAttentionPlan):
    score_operations: tuple

    def __post_init__(self):
        if (type(self.parent) not in (CanonicalBF16ForwardPlan, CanonicalBF16BackwardPlan)
                or not isinstance(self.score_operations, tuple)
                or any(not isinstance(phase, tuple) or len(phase) != 3 or phase[2] != torch.bfloat16
                    for phase in self.score_operations)):
            raise ValueError('scalar dropout needs observed BF16 phases and the additive FP32-softmax parent')
        scalar_boundary_bits(tuple((op, value) for op, value, _ in self.score_operations))
        super().__post_init__()

    def program(self):
        program = super().program()
        reader, compute, _ = program['kernels']
        source = reader['cpp_source']
        marker = 'void kernel_main() {'
        source = _once(source, marker, _scalar_helpers(self.score_operations, exact_tables=True) + '\n' + marker)
        attention_adjoint = self.phase in ('dq', 'dkdv')
        gradient = ',canonical_score_gradient(27)' if attention_adjoint else ''
        source = _once(source, '    Noc noc(0);\n',
            '    Noc noc(0);\n    CircularBuffer canonical_score_words(3)' + gradient + ';\n')
        source = _once(source, '                mask.push_back(1);',
            '                canonical_bf16_scalar_tile(canonical_score_words,false);\n                mask.push_back(1);')
        if attention_adjoint:
            # The probability dP handshake has already been consumed before
            # computing dS. Publish a second epoch on that same ready CB only
            # after scaling the packed dS, before compute reads it for Q/K.
            marker = next(line for line in source.splitlines()
                if 'canonical_probability_tile_inplace(probability_dp,' in line)
            source = _once(source, marker, marker + '''
                canonical_bf16_scalar_tile(canonical_score_gradient,true);
                probability_product.reserve_back(1);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(probability_product.get_write_ptr())=0u;
                probability_product.push_back(1);''')
            compute['cpp_source'] = _once(compute['cpp_source'], '                score_gradient();',
                '                score_gradient();cb_wait_front(18,1);cb_pop_front(18,1);')
        reader['cpp_source'] = source
        return program
