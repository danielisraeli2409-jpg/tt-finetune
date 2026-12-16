"""Reuse the additive BF16 tiles with the original functional ThreeFry site."""
from dataclasses import dataclass
import math
from pathlib import Path

import torch

from .tt_lang_threefry_random_access import ThreeFryTilePlan
from .tt_lang_two_axis_bf16_scalar_dropout import BF16ScalarDropoutAttentionPlan
from .tt_lang_two_axis_canonical_dropout import _once
from .tt_lang_two_axis_output_schedule import grid, scheduled_program
from ..runtime.dense_phased_dropout import PhasedDropoutSite

_CPP = Path(__file__).with_name('cpp')


@dataclass(frozen=True)
class BF16FunctionalThreeFryAttentionPlan(BF16ScalarDropoutAttentionPlan):
    site: PhasedDropoutSite
    parallel_output_rows: bool = False

    def __post_init__(self):
        super().__post_init__()
        g = self.geometry
        if (type(self.parallel_output_rows) is not bool
                or type(self.site) is not PhasedDropoutSite or self.site.api != 'functional_dropout'
                or self.site.dtype != 'bf16' or self.site.shape != (g.batch_size, g.heads, g.tokens, g.tokens)
                or any(float(torch.tensor(value, dtype=torch.bfloat16)) != value
                    for _, value, _ in self.score_operations)):
            raise ValueError('functional ThreeFry requires actual BF16 score operands and its full B/H/S/S site')
        self.rng_plan

    @property
    def core_grid(self):
        return grid(self.geometry) if self.parallel_output_rows else (1, 1)

    @property
    def rng_plan(self):
        return ThreeFryTilePlan(self.site.shape, self.site.uniform_bits)

    def program(self):
        program = super().program()
        reader = program['kernels'][0]
        source = reader['cpp_source']
        rng = self.rng_plan
        random_reader = rng.program()['kernels'][0]['cpp_source']
        begin = random_reader.index('static inline uint32_t rotate_left(')
        end = random_reader.index('static inline uint32_t uniform_f32_bits(', begin)
        helpers = random_reader[begin:end]
        # The original functional dropout compares a low-7 uniform to BF16
        # keep, then divides the binary BF16 mask by a separate FP32 keep.
        keep = torch.tensor(1.0 - self.site.probability, dtype=torch.float32)
        cutoff = math.ceil(float(keep.bfloat16()) * 128)
        gain = int((torch.ones((), dtype=torch.float32) / keep).bfloat16().view(torch.uint16))
        start = source.index('struct CanonicalProbabilityState {')
        stop = source.index('static inline void canonical_probability_tile(', start)
        source = source[:start] + helpers + _probability_helpers(rng, gain, cutoff) + source[stop:]
        if self.phase == 'dkdv':
            source = _reuse_pair(program, source)
        source = _once(source, (_CPP/'splitmix64_probability_tile.h').read_text(), '')
        source = source.replace('CanonicalProbabilityState', 'ThreeFryProbabilityState')
        source = _once(source, 'canonical_probability_state(', 'threefry_probability_state(')
        reader['cpp_source'] = source.replace('probability_metadata', 'rng_state')
        if self.parallel_output_rows:
            from .tt_lang_threefry_gain_stream import pipeline_gains

            result = scheduled_program(program, self.geometry, forward=self.phase == 'forward')
            return pipeline_gains(result, self.phase, self.geometry.tokens)
        return program


def _probability_helpers(rng, gain, cutoff):
    from .tt_lang_attention_coefficients import dropout_gain

    # A first even batch/head axis fixes the selected output word and
    # counter offset throughout this group's Q/K square. If the folded
    # axis is a query row, retain the full coordinate calculation.
    index = f'''
    const uint64_t prefix=flat/({rng.axis_extent}ull*{rng.suffix}ull);
    const uint64_t coordinate=(flat/{rng.suffix}ull)%{rng.axis_extent}ull;
    const uint64_t counter=state.base+prefix*({rng.axis_extent}ull/2*{rng.suffix}ull)
        +(coordinate/2)*{rng.suffix}ull+flat%{rng.suffix}ull;
'''
    if rng.axis < 2:
        origin = index + '    lane=uint32_t(coordinate); return counter;'
        draw = ''
    else:
        origin = '    lane=0; return flat;'
        draw = index
    counter = 'flat' if rng.axis < 2 else 'counter'
    word = 'lane' if rng.axis < 2 else 'coordinate'
    skip = '    if ((value&0x7fffu)==0u) return value;' if 0 < gain < 0x7f80 else ''
    return dropout_gain(gain) + f'''
struct ThreeFryProbabilityState {{
    uint32_t k0,k1;
    uint64_t base;
}};

static inline ThreeFryProbabilityState threefry_probability_state(uint32_t address) {{
    const volatile tt_l1_ptr uint32_t* words=
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(address);
    return {{words[0],words[1],uint64_t(words[2])|(uint64_t(words[3])<<32)}};
}}

FORCE_INLINE uint64_t probability_origin(uint64_t flat,
        const ThreeFryProbabilityState& state,uint32_t& lane) {{
{origin}
}}

FORCE_INLINE uint32_t probability_gain(uint64_t flat,
        const ThreeFryProbabilityState& state,uint32_t lane) {{
{draw}
    uint32_t a,b;threefry(state.k0,state.k1,uint32_t({counter}),uint32_t({counter}>>32),a,b);
    const uint32_t draw=(({word}&1u?b:a)&0xffu)>>1;
    return draw<{cutoff}u?{gain}u:0u;
}}

FORCE_INLINE uint32_t canonical_probability_product(uint32_t value,
        uint64_t flat,const ThreeFryProbabilityState& state,uint32_t folded_lane) {{
{skip}
    return dropped_product(value,probability_gain(flat,state,folded_lane));
}}

'''


def _reuse_pair(program, source):
    """One read-only gain per P and dP pair, private to an existing epoch page."""
    pages = [x for x in program['cb_configs'] if x['buffer_index'] == 18]
    compute = program['kernels'][1]['cpp_source']
    if (len(pages) != 1 or pages[0]['page_size'] != 4096 or pages[0]['total_size'] != 4096
            or 'probability_product(18)' not in source
            or 'cb_wait_front(18,1);transpose_one<13,31>();cb_pop_front(13,1);cb_pop_front(18,1);' not in compute
            or 'probability_gradient();cb_wait_front(18,1);cb_pop_front(18,1);' not in compute):
        return source
    # CB18 carries an acknowledgment only. A single-page FIFO returns the
    # same storage on the second reserve, after compute has popped the first.
    # No access to the page while compute owns it. Word zero remains the ack.
    begin = source.index('static inline void canonical_probability_tile_inplace(')
    end = source.index('\n}', begin)+2
    source = source[:begin] + (_CPP/'threefry_pair_epoch.h').read_text() + source[end:]
    for port, flag in (('probability_input', 'false'), ('probability_dp', 'true')):
        source = _once(source, 'canonical_probability_tile_inplace('+port+',',
                       'canonical_probability_tile_inplace<'+flag+'>('+port+',')
    return source
