"""Explicit padded MHA compiled-TT contract; existing aligned owners unchanged.

Loss forward is SDK BF16. Rematerialization is FP32 probability/P@V; backward
reuses the existing resident original-adjoint core and whole-head waves. D80
logical/D96 physical is a represented construction, NOT model acceptance or
permission to derive scale from padding. No GQA or long-sequence qualification.
"""
import hashlib
from pathlib import Path

from .dense_compiled_attention import DenseCompiledAttention, compiled_split_root_sequence_matches


PADDED_MHA_CONTRACT = 'compiled_tt_logical80_physical96_mha_split_root_v1'


def compiled_padded_attention_geometry_matches(query_geometry, kv_geometry, *, tokens,
                                               scale, loss_forward_contract):
    qg, kg = query_geometry, kv_geometry
    return (compiled_split_root_sequence_matches(tokens)
        and loss_forward_contract == 'compiled_tt_split_root_scale'
        and qg.heads == kg.heads
        and qg.logical_dimension == kg.logical_dimension == 80
        and qg.physical_dimension == kg.physical_dimension == 96
        and scale == qg.attention_scale)


class DenseCompiledPaddedAttention(DenseCompiledAttention):
    _geometry_matches = staticmethod(compiled_padded_attention_geometry_matches)

    def __init__(self, *, replay_position_contract='bf16_heads',
                 loss_forward_contract='compiled_tt_split_root_scale', **kwargs):
        super().__init__(replay_position_contract=replay_position_contract,
            loss_forward_contract=loss_forward_contract, **kwargs)

    def provenance(self):
        result = super().provenance()
        result.update(physical_head_contract=PADDED_MHA_CONTRACT,
            physical_head_dimension=self.query_geometry.physical_dimension,
            shared_execution_source_sha256=result['source_sha256'],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            padding_is_word_transport_not_scale_or_mathematical_channels=True,
            padded_geometry_construction_NOT_model_accuracy_acceptance=True)
        return result


def compact_parallel_head_width(logical_dimension):
    """The compact owner has tiled heads, or the represented D80/D96 transport.

    Its plan construction separately verifies the actual S, B, circular buffers
    and core placement. This predicate only covers the logical head interface.
    """
    return (type(logical_dimension) is int and logical_dimension > 0
            and (logical_dimension % 32 == 0 or logical_dimension == 80))


def compiled_parallel_head_width(logical_dimension):
    from .dense_two_axis_compiled_fp32_attention import compact_parallel_attention_configured

    if compact_parallel_attention_configured():
        return compact_parallel_head_width(logical_dimension)
    return logical_dimension in (64, 80, 128)


def compiled_parallel_attention_owner_class(logical_dimension):
    """Only represented construction classes; no checkpoint/family routing."""
    if type(logical_dimension) is not int:
        raise ValueError('compiled parallel head dimension must be an actual integer')
    if logical_dimension == 80:
        return DenseCompiledPaddedAttention
    if compiled_parallel_head_width(logical_dimension):
        return DenseCompiledAttention
    raise ValueError('compiled parallel head geometry has no represented owner')


def compiled_parallel_attention_owner_matches(attention):
    if not isinstance(attention, DenseCompiledAttention):
        return False
    qg, kg = attention.query_geometry, attention.kv_geometry
    if isinstance(attention, DenseCompiledPaddedAttention):
        return (qg.logical_dimension == kg.logical_dimension == 80
            and qg.physical_dimension == kg.physical_dimension == 96)
    from .dense_two_axis_compiled_fp32_attention import DenseTwoAxisCompiledFP32Attention

    compatible_width = (compact_parallel_head_width(qg.logical_dimension)
                        if isinstance(attention, DenseTwoAxisCompiledFP32Attention)
                        else qg.logical_dimension in (64, 128))
    return compatible_width and qg.physical_dimension == qg.logical_dimension
