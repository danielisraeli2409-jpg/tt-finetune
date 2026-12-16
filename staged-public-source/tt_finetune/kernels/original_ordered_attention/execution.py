"""Connect the original whole-query regions to the same layerwise owner."""

from dataclasses import dataclass, replace
from functools import lru_cache

from ..tt_lang_two_axis_query_chunk import QueryChunkGeometry, build_query_chunk
from .query_chunk_statistics_only_3019 import StatisticsOnlyQueryChunkForward
from .resident_query_epoch_kv_3275 import ResidentQueryEpochKV
from .uniform_reference_query_context_3210 import UniformReferenceQueryContext, independent_backward
from .query_reader_invariant_L1_3111 import ReaderTransportBackward


_MASKED_SCORE_PUBLICATION = '''
void publish_fully_masked_score() {
    // The query remains owned by CB0 through both original passes.
    // Reader publishes no key or mask FIFO entry for this tile.
    cb_wait_front(0,capacity);
    compute_kernel_hw_startup(0,4);
    tile_regs_acquire();fill_tile_init();fill_tile_bitcast(0,4286578688u);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);
}
'''


@dataclass(frozen=True)
class TransportStatistics(StatisticsOnlyQueryChunkForward):
    def program(self):
        from .query_chunk_boolean_mask_cache_3001 import transform as cache_mask
        from .query_reader_complete_overwrite_3014 import transform as complete_overwrite

        program = complete_overwrite(self, cache_mask(self, super().program()))
        geometry = self.geometry
        if not geometry.causal or geometry.window is not None or geometry.mask_fill != float("-inf"):
            return program

        # A wholly future tile always publishes negative infinity after the
        # Boolean select. Keep the original FP32 reduction and reciprocal,
        # including the exponential of that value in the SUM pass.
        reader, compute, _ = program["kernels"]
        reader_loop = "for (uint32_t ki=0;ki<st;++ki) {"
        max_score = "            score_tile();\n"
        sum_score = "            score_tile();exponential_tile();\n"
        main = "void kernel_main() {"
        if (reader["cpp_source"].count(reader_loop) != 1
                or compute["cpp_source"].count(max_score) != 1
                or compute["cpp_source"].count(sum_score) != 1
                or compute["cpp_source"].count(main) != 1
                or "fill_tile_bitcast(2,4286578688u);" not in compute["cpp_source"]):
            raise ValueError("Causal statistics require the original masked score transport")
        query_start_tiles = geometry.query_start // 32
        query_tiles = geometry.query_tokens // 32
        reader["cpp_source"] = reader["cpp_source"].replace(
            reader_loop, reader_loop + f"\n                if (ki > qi + {query_start_tiles}u) continue;", 1)
        masked_score = (f"            if (k > job % {query_tiles}u + {query_start_tiles}u) {{\n"
                        "                publish_fully_masked_score();\n"
                        "            } else {\n"
                        "                score_tile();\n"
                        "            }\n")
        source = compute["cpp_source"].replace(max_score, masked_score, 1)
        source = source.replace(sum_score, masked_score + "            exponential_tile();\n", 1)
        compute["cpp_source"] = source.replace(main, _MASKED_SCORE_PUBLICATION + "\n" + main, 1)
        from .score_cache import retain_masked_scores

        return retain_masked_scores(program, geometry)


class TransportRowCorrection(ReaderTransportBackward):
    """Skip the masked QK operand traffic while computing the original dP."""

    def program(self):
        program = super().program()
        geometry = self.geometry
        if not geometry.causal or geometry.window is not None or geometry.mask_fill != float("-inf"):
            return program
        if self.phase != "row_correction":
            raise ValueError("Masked row transport requires the ordered row-correction owner")
        start = geometry.query_start // 32
        reader, compute, _ = program["kernels"]
        reader_source = reader["cpp_source"]
        replacements = (
            ("                q.reserve_back(capacity);k.reserve_back(capacity);",
             f"                const bool fully_future=ki > qi + {start}u;\n"
             "                q.reserve_back(capacity);if (!fully_future) k.reserve_back(capacity);"),
            ("const uint32_t kaddr=k.get_write_ptr(),vaddr=v.get_write_ptr();",
             "const uint32_t kaddr=fully_future?0u:k.get_write_ptr(),vaddr=v.get_write_ptr();"),
            ("const bool reuse_key=(l1_krow==krow&&l1_kaddr==kaddr&&l1_vaddr==vaddr);",
             "const bool reuse_key=(!fully_future&&l1_krow==krow&&l1_kaddr==kaddr&&l1_vaddr==vaddr);"),
            ("if (!reuse_key) noc.async_read(key,",
             "if (!fully_future&&!reuse_key) noc.async_read(key,"),
            ("q.push_back(capacity);k.push_back(capacity);",
             "q.push_back(capacity);if (!fully_future) k.push_back(capacity);"),
            ("l1_qrow=qrow;l1_krow=krow;",
             "l1_qrow=qrow;l1_krow=fully_future?0xffffffffu:krow;"),
            ("\n                mask.reserve_back(1);",
             "\n                if (fully_future) continue;\n                mask.reserve_back(1);"),
        )
        for original, replacement in replacements:
            if reader_source.count(original) != 1:
                raise ValueError("The original causal row-correction reader has changed")
            reader_source = reader_source.replace(original, replacement, 1)
        source = compute["cpp_source"]
        main = "void kernel_main() {"
        original = "                score_tile();exponential_tile();backward_probability();probability_gradient();"
        if (source.count(main) != 1 or source.count(original) != 1
                or "fill_tile_bitcast(2,4286578688u);" not in source
                or "void probability_gradient() {\n    cb_wait_front(2,capacity);cb_wait_front(14,capacity);" not in source):
            raise ValueError("The original causal row-correction compute owner has changed")
        replacement = (f"                if (inner > outer + {start}u) {{publish_fully_masked_score();}}\n"
                       "                else {score_tile();}\n"
                       "                exponential_tile();backward_probability();probability_gradient();")
        reader["cpp_source"] = reader_source
        compute["cpp_source"] = source.replace(original, replacement, 1).replace(
            main, _MASKED_SCORE_PUBLICATION + "\n" + main, 1)
        return program


@dataclass(frozen=True)
class OrderedAttention:
    geometry: QueryChunkGeometry

    def __post_init__(self):
        g = self.geometry
        if (g.query_start or g.tokens < g.query_tokens or g.batch_size != 1
                or not g.causal or g.window is not None):
            raise ValueError("Ordered attention requires a dense causal query-epoch cover")

    @property
    def vectors(self):
        g = self.geometry
        return (g.batch_size * g.heads * g.tokens, g.dimension)

    @property
    def statistics(self):
        return (self.vectors[0], 32)

    @property
    def extra_replay_reserve(self):
        # Three statistic destinations and four vector destinations. Include
        # a separate full layout-conversion allowance for every destination.
        # Retain all prior replay reserves until device ownership is measured.
        rows, width = self.vectors
        base = 2 * 4 * rows * (4 * width + 3 * self.statistics[-1])
        if self.tail_tokens:
            # Separate tail dK/dV, scaled dK, out-of-place sums, and their
            # conversion copies. Q and dY each need a compact tail view.
            base += 2 * 4 * width * (5 * rows + 2 * self.tail_vector_rows)
        return base

    @property
    def tail_tokens(self):
        return self.geometry.tokens % self.geometry.query_tokens

    @property
    def tail_vector_rows(self):
        return self.geometry.heads * self.tail_tokens

    def run(self, query, key, value, gradient, *, destination, ready, causal=None,
            guarded_correction=False, guarded_dq_suffix=False, grouped_kv_heads=0):
        from ...runtime.streamed_phase_attribution import phase_clock

        phase = phase_clock("ordered_attention")
        stats, correct, dq, kv = operations(self)
        if causal is not None:
            _, original_correction, old_dq, _ = plans(self)
            if getattr(old_dq, "row_reduction_dispatch", False):
                raise ValueError("A packet cannot assume uniform row reduction phases")
            if causal:
                from .causal_owners import causal_operations
                dq, kv = causal_operations(old_dq.geometry, self.geometry)
                if guarded_dq_suffix:
                    from .guarded_column_dq import qualify_guarded_dq

                    dq = build_query_chunk(qualify_guarded_dq(old_dq.geometry))
                if guarded_correction:
                    from .guarded_row_correction import qualify_row_correction

                    correct = build_query_chunk(
                        qualify_row_correction(original_correction.geometry, grouped_kv_heads))
            else:
                from .causal_owners import causal_dq_operation
                dq = causal_dq_operation(old_dq.geometry)
        inputs = (query, key, value, gradient)
        _, maximum, inverse = ready(*stats(query, key, value,
            destination("discarded_output", self.vectors),
            destination("maximum", self.statistics),
            destination("inverse", self.statistics)))
        phase("statistics_and_completion")
        correction, = ready(correct(*inputs, maximum, inverse,
                                   destination("correction", self.statistics)))
        phase("row_correction_and_completion")
        replay = (*inputs, maximum, inverse, correction)
        dq, = ready(dq(*replay, destination("dq", self.vectors)))
        phase("dq_and_completion")
        dk, dv = ready(*kv(*replay, destination("dk", self.vectors), destination("dv", self.vectors)))
        phase("dkdv_and_completion")
        if self.tail_tokens:
            g = self.geometry
            start = g.tokens - self.tail_tokens
            shape = (self.tail_vector_rows, g.dimension)
            tail_query, tail_gradient = ready(*(value.reshape(g.heads, g.tokens, g.dimension)[:, start:, :]
                .reshape(shape).contiguous() for value in (query, gradient)))
            tail_k, tail_v = ready(*tail_operation(self)(
                tail_query, key, value, tail_gradient, maximum, inverse, correction,
                destination("tail_dk", self.vectors), destination("tail_dv", self.vectors)))
            original_shape = (g.batch_size, g.heads, g.tokens, g.dimension)
            scaled_tail_k, = ready(tail_k.reshape(original_shape) * g.score_scale)
            dk, dv = ready(dk.reshape(original_shape) + scaled_tail_k,
                           dv.reshape(original_shape) + tail_v.reshape(original_shape))
            dk, dv = ready(dk.reshape(self.vectors), dv.reshape(self.vectors))
            phase("tail_dkdv_and_completion")
        return (dq, dk, dv), (maximum, inverse, correction)


@lru_cache(maxsize=4)
def plans(execution):
    g = execution.geometry
    context, kv = UniformReferenceQueryContext, ResidentQueryEpochKV
    if execution.tail_tokens:
        from .partial_epoch import IndependentQueryContext, PrefixResidentQueryEpochKV

        from .row_reduction import independent_rows
        rows = independent_rows(g)
        if rows is not None:
            return (*rows, PrefixResidentQueryEpochKV(g, "dkdv"))
        context, kv = IndependentQueryContext, PrefixResidentQueryEpochKV
    full = context(
        g.batch_size, g.heads, g.tokens, g.dimension, causal=g.causal, window=g.window,
        mask_fill=g.mask_fill, query_tokens=g.tokens, query_start=0, score_scale=g.score_scale,
        reference_query_tokens=g.query_tokens,
    )
    return (TransportStatistics(full), TransportRowCorrection(full, "row_correction"),
            independent_backward(full, "dq"), kv(g, "dkdv"))


def tail_plan(execution):
    from .full_statistics_query_backward_3233 import FullStatisticsQueryBackward

    g = execution.geometry
    return FullStatisticsQueryBackward(replace(g, query_tokens=execution.tail_tokens,
        query_start=g.tokens - execution.tail_tokens), "dkdv")


@lru_cache(maxsize=4)
def tail_operation(execution):
    return build_query_chunk(tail_plan(execution))


@lru_cache(maxsize=4)
def operations(execution):
    from ...runtime.custom_call_identity import install_native_semantic_identity

    install_native_semantic_identity()
    return tuple(build_query_chunk(plan) for plan in plans(execution))
