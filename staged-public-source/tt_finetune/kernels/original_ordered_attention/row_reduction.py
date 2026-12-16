"""Bind each independent query row to its original matmul reduction phases."""

from dataclasses import dataclass, fields, replace

from ..tt_lang_two_axis_output_schedule import block_end
from ..tt_lang_two_axis_query_chunk import QueryChunkGeometry
from .execution import TransportStatistics, TransportRowCorrection
from .query_reader_invariant_L1_3111 import ReaderTransportBackward


@dataclass(frozen=True)
class _RowSpan(QueryChunkGeometry):
    """Whole-span storage with reductions from a particular query epoch."""
    reference_query_tokens: int = 0
    suffix: bool = False

    @property
    def epoch(self):
        tail = self.tokens % self.reference_query_tokens
        return QueryChunkGeometry(**dict(
            {k.name: getattr(self, k.name) for k in fields(QueryChunkGeometry)},
            query_tokens=tail if self.suffix else self.reference_query_tokens,
            query_start=self.tokens-tail if self.suffix else 0))

    def k_phase(self, role):
        return self.epoch.k_phase(role)


def _specialize(prefix, tail, geometry, statistics):
    """Specialize just the row-local helpers. Reject all other program deltas."""
    def split(program):
        kernels = program["kernels"]
        reader, compute, writer = kernels
        code = compute["cpp_source"]
        helpers = {}
        for name in ("score_tile",) if statistics else ("score_tile", "probability_gradient"):
            marker = "void " + name + "() {"
            if code.count(marker) != 1:
                raise ValueError("Unexpected independent query helper")
            start = code.index(marker)
            end = block_end(code, start + len(marker) - 1)
            helpers[name] = code[start:end]
            code = code[:start] + "@" + name + "@" + code[end:]
        return dict(program, kernels=[reader, dict(compute, cpp_source=code), writer]), helpers

    skeleton, head = split(prefix)
    suffix, last = split(tail)
    if skeleton != suffix:
        raise ValueError("Query epochs require different transport or nonlocal reductions")
    compute = skeleton["kernels"][1]
    code = compute["cpp_source"]
    tiles = geometry.tokens // 32
    boundary = tiles - (geometry.tokens % geometry.reference_query_tokens) // 32
    index = f"job % {tiles}u" if statistics else f"attention_output_job%{tiles}u"
    if index not in code or not 0 < boundary < tiles:
        raise ValueError("Unexpected query row assignment")
    for name, body in head.items():
        marker = "@" + name + "@"
        if body == last[name]:
            code = code.replace(marker, body)
            continue
        call = name + "();"
        if code.count(call) != (2 if statistics else 1):
            raise ValueError("Unexpected query helper calls")
        tail_name = name + "_tail"
        code = code.replace(call, f"if ({index} >= {boundary}u) {{{tail_name}();}} else {{{call}}}")
        code = code.replace(marker, body + "\n" + last[name].replace(
            "void " + name + "()", "void " + tail_name + "()", 1))
    compute["cpp_source"] = code
    return skeleton


class _SplitRows:
    row_reduction_dispatch = True

    def program(self):
        g = self.geometry
        other = replace(self, geometry=replace(g, suffix=True))
        return _specialize(super().program(), super(_SplitRows, other).program(), g,
                           isinstance(self, TransportStatistics))


class _Statistics(_SplitRows, TransportStatistics):
    pass


class _Correction(_SplitRows, TransportRowCorrection):
    pass


class _DQ(_SplitRows, ReaderTransportBackward):
    pass


def independent_rows(epoch):
    """No packet may span two different K phases. KV has separate epoch owners."""
    tail = epoch.tokens % epoch.query_tokens
    if not tail or epoch.query_start:
        raise ValueError("A partial query span is required")
    last = replace(epoch, query_start=epoch.tokens-tail, query_tokens=tail)
    if all(epoch.k_phase(role) == last.k_phase(role) for role in ("qk", "pv", "dp", "dq")):
        return None
    if any(epoch.k_phase(role) != last.k_phase(role) for role in ("pv", "dq")):
        raise ValueError("Only independent QK and dP reductions can vary")
    g = _RowSpan(**dict(vars(epoch), query_tokens=epoch.tokens), reference_query_tokens=epoch.query_tokens)
    return _Statistics(g), _Correction(g, "row_correction"), _DQ(g, "dq")
