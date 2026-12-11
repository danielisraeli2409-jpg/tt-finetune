"""Shared logical/physical R/B/S geometry, independent of numerical owners.

This is NOT semantic admission, a memory-fit claim, or numerical acceptance.
Owners still select their actual math/reduction/resource contracts separately.
In particular, padding R never changes LoRA scaling or logical reductions, and
flattening B*S projection rows never joins examples' causal attention sequences.
"""
from dataclasses import dataclass


TILE_SIZE = 32


def physical_sequence_envelope(logical_length, pad_to_multiple_of):
    """Round the public collation ceiling, then apply the Native tile ABI."""
    return SequenceGeometry(logical_length, pad_to_multiple_of).physical_sequence_length


@dataclass(frozen=True)
class SequenceGeometry:
    """Semantic context ceiling and the tile envelope for its collation policy.

    Padding is NOT extra supervised context. Admission of this envelope also
    needs the actual data plan, positional/mask owners and resource checks.
    """
    logical_sequence_length: int
    pad_to_multiple_of: int = 1

    def __post_init__(self):
        if type(self.logical_sequence_length) is not int or self.logical_sequence_length <= 0:
            raise ValueError("logical sequence ceiling must be a positive integer")
        if type(self.pad_to_multiple_of) is not int or self.pad_to_multiple_of <= 0:
            raise ValueError("padding multiple must be a positive integer")

    @classmethod
    def from_training_config(cls, config):
        return cls(int(config.max_length), getattr(config, "_tt_native_sequence_padding_multiple", 1))

    @property
    def physical_sequence_length(self):
        multiple = self.pad_to_multiple_of
        collated = (self.logical_sequence_length + multiple - 1) // multiple * multiple
        return (collated + TILE_SIZE - 1) // TILE_SIZE * TILE_SIZE

    @property
    def extends_tile_envelope(self):
        return self.physical_sequence_length != SequenceGeometry(
            self.logical_sequence_length).physical_sequence_length

    def planned_projection_rows(self, batch_size):
        """Round the logical rows unless collation adds a larger envelope."""
        if self.extends_tile_envelope:
            return batch_size * self.physical_sequence_length
        logical = batch_size * self.logical_sequence_length
        return (logical + TILE_SIZE - 1) // TILE_SIZE * TILE_SIZE

    @property
    def padding(self):return self.physical_sequence_length-self.logical_sequence_length

    def to_dict(self):
        return dict(logical_context_ceiling=self.logical_sequence_length,
            physical_context_ceiling=self.physical_sequence_length,padding_tokens=self.padding,
            padding_is_NOT_supervised_context=True,
            actual_data_mask_position_resource_and_numerical_admission_still_required=True)


@dataclass(frozen=True)
class RankGeometry:
    logical_rank: int

    def __post_init__(self):
        if type(self.logical_rank) is not int or self.logical_rank <= 0:
            raise ValueError('logical rank must be a positive integer')

    @property
    def rank_tiles(self):
        return (self.logical_rank + TILE_SIZE - 1) // TILE_SIZE

    @property
    def physical_rank(self):
        return self.rank_tiles * TILE_SIZE

    @property
    def rank_tail(self):
        return self.logical_rank - (self.rank_tiles - 1) * TILE_SIZE

    @property
    def padding(self):
        return self.physical_rank - self.logical_rank

    def to_dict(self):
        return dict(logical_rank=self.logical_rank,physical_rank=self.physical_rank,
            rank_tiles=self.rank_tiles,rank_tail=self.rank_tail,padding=self.padding)


@dataclass(frozen=True)
class PhysicalWorkloadGeometry:
    rank: RankGeometry
    batch_size: int
    physical_sequence_length: int

    def __post_init__(self):
        if not isinstance(self.rank,RankGeometry):
            raise ValueError('workload requires explicit logical/physical rank geometry')
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError('physical batch must be a positive integer')
        sequence=self.physical_sequence_length
        if type(sequence) is not int or sequence <= 0 or sequence % TILE_SIZE:
            raise ValueError('actual physical sequence must be a positive tile multiple')

    @property
    def projection_rows(self):
        return self.batch_size * self.physical_sequence_length

    def require_context(self,ceiling):
        if type(ceiling) is not int or ceiling <= 0:
            raise ValueError('context ceiling must be an actual positive integer')
        if self.physical_sequence_length > ceiling:
            raise ValueError('physical sequence exceeds model context; NOT a capacity exclusion')
        return self

    def projection_storage(self,*,input_features,output_features,element_bytes=2):
        if any(type(n) is not int or n <= 0 for n in (input_features,output_features,element_bytes)):
            raise ValueError('projection storage needs positive integer dimensions and element bytes')
        inputs=(input_features+TILE_SIZE-1)//TILE_SIZE*TILE_SIZE
        outputs=(output_features+TILE_SIZE-1)//TILE_SIZE*TILE_SIZE
        logical=self.rank.logical_rank*(input_features+output_features)*element_bytes
        physical=self.rank.physical_rank*(inputs+outputs)*element_bytes
        return dict(logical_adapter_bytes=logical,physical_adapter_bytes=physical,
            physical_parameter_m_v_and_gradient_bytes=4*physical,
            physical_rank_activation_bytes=self.projection_rows*self.rank.physical_rank*element_bytes,
            partial_estimate_NOT_complete_owner_admission=True)

    def to_dict(self):
        return dict(rank=self.rank.to_dict(),batch_size=self.batch_size,
            physical_sequence_length=self.physical_sequence_length,projection_rows=self.projection_rows,
            attention_batch_size=self.batch_size,attention_sequence_length=self.physical_sequence_length,
            geometry_is_NOT_semantic_or_capacity_or_numerical_acceptance=True)
