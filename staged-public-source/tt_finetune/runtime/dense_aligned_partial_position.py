"""Explicit compiled-TT tile-aligned partial split-prefix position boundary.

The literal prefix arithmetic is recognized by the qualified compiler as the
SDK rotary operation. A full-width sign/permutation/mask spelling is NOT its
numerical contract. This owner is selected explicitly from actual geometry;
the historical subtile D64 owner and full-head Qwen owners are unchanged.
Whole-model numerical/lifecycle acceptance is separate from component checks.
"""
import torch

from .dense_position import FullWidthPartialRope


ALIGNED_PARTIAL_SPLIT_CONTRACT = 'compiled_tt_tile_aligned_partial_split_prefix_v1'


def aligned_partial_split_contract(*, logical_dimension, physical_dimension, rotary_dimension):
    """Construction selection only, never model-name or numerical acceptance."""
    values = (logical_dimension, physical_dimension, rotary_dimension)
    if (all(type(v) is int for v in values)
            and logical_dimension == physical_dimension and physical_dimension > 0
            and physical_dimension % 32 == 0 and 0 < rotary_dimension < logical_dimension
            and rotary_dimension % 32 == 0):
        return ALIGNED_PARTIAL_SPLIT_CONTRACT
    return None


class DenseAlignedPartialSplitRope(FullWidthPartialRope):
    """Literal native forward; reuse the separately checked original adjoint.

Frozen table/state ownership and rebinding are exactly the existing owner.
The tail is concatenated without arithmetic (including negative zero). The
existing backward retains SliceBackward's final zero-expanded branch add.
"""
    def __init__(self, cosine, sine, *, contract, head_dimension, device, destinations,
                 logical_head_dimension=None):
        logical = head_dimension if logical_head_dimension is None else logical_head_dimension
        rotary = cosine.shape[-1] if cosine.ndim == 3 else 0
        if (contract != ALIGNED_PARTIAL_SPLIT_CONTRACT or aligned_partial_split_contract(
                logical_dimension=logical, physical_dimension=head_dimension,
                rotary_dimension=rotary) != contract):
            raise ValueError('aligned partial split position requires its explicit unpadded tiled-prefix contract')
        super().__init__(cosine, sine, head_dimension=head_dimension, device=device,
            destinations=destinations, logical_head_dimension=logical)
        self.contract = contract

    @torch.no_grad()
    def forward(self, value, *, name):
        if (value.ndim != 4 or value.shape[0] != 1
                or value.shape[2:] != (self.sequence, self.head_dimension)
                or value.device != self.device or value.dtype != torch.bfloat16):
            raise ValueError('aligned partial split position changed its owned BF16 heads-major geometry')
        width = self.rotary_dimension
        prefix = value[..., :width]
        half = width // 2
        rotated = torch.cat((-prefix[..., half:], prefix[..., :half]), dim=-1)
        result = prefix * self.cosine[..., :width] + rotated * self.sine[..., :width]
        return torch.cat((result, value[..., width:]), dim=-1)

    @torch.no_grad()
    def forward_batched(self, value, *, batch_size, sequence_length, name):
        # The frozen storage repeats the same S table in the flat B*S row
        # domain. Keep the actual batch axis through the literal split-prefix
        # graph: its SDK rotary lowering is numerically shape-sensitive.
        # Derive views from CURRENT rebound tensors; never retain stale leaves.
        if (type(batch_size) is not int or batch_size <= 1
                or type(sequence_length) is not int or sequence_length <= 0
                or self.sequence != batch_size * sequence_length
                or value.ndim != 4 or value.shape[0] != batch_size
                or value.shape[2:] != (sequence_length, self.head_dimension)
                or value.device != self.device or value.dtype != torch.bfloat16):
            raise ValueError('aligned partial batch position changed its actual B/H/S/D geometry')
        width = self.rotary_dimension
        prefix = value[..., :width]
        half = width // 2
        rotated = torch.cat((-prefix[..., half:], prefix[..., :half]), dim=-1)
        cosine = self.cosine[:, :, :sequence_length, :width]
        sine = self.sine[:, :, :sequence_length, :width]
        result = prefix * cosine + rotated * sine
        return torch.cat((result, value[..., width:]), dim=-1)

    def provenance(self):
        return dict(contract=self.contract, logical_head_dimension=self.logical_head_dimension,
            physical_head_dimension=self.head_dimension, rotary_dimension=self.rotary_dimension,
            physical_sequence=self.sequence, forward='literal tiled split-prefix SDK lowering; tail word concat',
            backward='unchanged FullWidthPartialRope adjoint including partial SliceBackward zero add',
            evolving_operands_remain_on_device=True, whole_model_numerical_accepted=False)
