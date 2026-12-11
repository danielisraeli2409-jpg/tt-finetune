"""Keep the original query-tail arithmetic while reusing full query epochs."""

from ..tt_lang_two_axis_query_chunk import QueryChunkGeometry
from .column_packet_KV_4986 import ColumnPacketKV
from .resident_query_epoch_kv_3275 import ResidentQueryEpochKV
from .uniform_reference_query_context_3210 import UniformReferenceQueryContext


class IndependentQueryContext(UniformReferenceQueryContext):
    """The independent statistics, correction and dQ rows share these phases."""

    def __post_init__(self):
        QueryChunkGeometry.__post_init__(self)
        if (self.query_start != 0 or self.query_tokens != self.tokens
                or self.reference_query_tokens % 32
                or not 0 < self.reference_query_tokens < self.tokens):
            raise ValueError("Partial-epoch attention requires the original tiled query partition")
        # The last two entries drive dK/dV helpers. None of the three
        # independent owners calls those helpers.
        if len({signature[:4] for signature in self.reference_signatures()}) != 1:
            raise ValueError("Partial-epoch independent rows have different reduction phases")


class PrefixResidentQueryEpochKV(ResidentQueryEpochKV):
    """Run the original ordered recurrence for full query chunks only."""

    def __post_init__(self):
        from .full_statistics_query_backward_3233 import FullStatisticsQueryBackward

        FullStatisticsQueryBackward.__post_init__(self)
        g = self.geometry
        if (self.phase != "dkdv" or g.query_start != 0
                or not 0 < g.tokens % g.query_tokens < g.query_tokens
                or self.epochs < 1):
            raise ValueError("Prefix KV recurrence needs complete epochs followed by a query tail")
        # QueryChunkGeometry's reduction phase depends on M/K/N, never on
        # query_start. Every prefix epoch therefore uses the same signature.


class PrefixColumnPacketKV(ColumnPacketKV, PrefixResidentQueryEpochKV):
    """Apply the original guarded packet to the uniform prefix epochs."""
