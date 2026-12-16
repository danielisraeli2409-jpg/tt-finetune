"""Exercise the generated scalar code, including low-7 RNG and BF16 edge cases."""
from pathlib import Path
import subprocess

from tt_finetune.kernels import tt_lang_two_axis_bf16_threefry_dropout as attention
from tt_finetune.kernels.tt_lang_attention_coefficients import constant_scale, score_tables
from tt_finetune.kernels.tt_lang_threefry_random_access import ThreeFryTilePlan


def test_compiled_scalar_contracts(tmp_path):
    cpp = Path(attention.__file__).parent / 'cpp'
    original = (cpp / 'fp32_scalar_scale_reader.cpp').read_text()
    arithmetic = original[original.index('FORCE_INLINE uint64_t round_shift_right'):
                          original.index('FORCE_INLINE uint32_t canonical_ttnn_multiply')]
    product = (cpp / 'canonical_splitmix_attention_product.h').read_text().split(
        'struct CanonicalProbabilityState')[0]
    uniform = (cpp / 'threefry_uniform_reader.cpp').read_text()
    random = uniform[uniform.index('static inline uint32_t rotate_left'):
                     uniform.index('static inline uint32_t uniform_f32_bits')]
    source = ['#include <cstdint>\n#include <cassert>\n#define FORCE_INLINE inline',
              arithmetic, product, random, r'''
uint32_t reference(uint32_t x, uint32_t y) {
    auto v=multiply_rne(x<<16,y<<16);
    return (v&0x7fffffffu)>0x7f800000u ? 0x7fc0u : (v+0x7fffu+((v>>16)&1u))>>16;
}
''']
    checks = [r'''
    uint32_t a,b;
    threefry(0,0,0,0,a,b);
    assert(a==0x6b200159u && b==0x99ba4efeu);
    ''']
    for gain in (0x0080, 0x3db5, 0x3e00, 0x3f8e, 0xbe33, 0x7f7f, 0xff7f):
        source.append(constant_scale(gain, f'scale_{gain}'))
        checks.append(f'''
        for (unsigned x=0; x<65536; ++x) {{
            assert(scale_{gain}(x)==reference(x,{gain}));
            assert(exact_product16(x,{gain})==reference(x,{gain}));
        }}''')
    assert not score_tables([('mul', 0x3f808000)])
    assert not score_tables([('mul', 0x3f800000), ('mul', 0x3f820000)])
    # Compare all three possible first-even axes to the existing index contract.
    for i, (batch, heads) in enumerate(((4, 3), (3, 4), (3, 3))):
        plan = ThreeFryTilePlan((batch, heads, 64, 64), 7)
        assert plan.axis == i
        body = attention._probability_helpers(plan, 16270, 115)
        body = body[:body.index('static inline ThreeFryProbabilityState')] + body[
            body.index('FORCE_INLINE uint64_t probability_origin'):]
        source.append(f'namespace axis{i} {{\n{body}\n}}')
        cases = []
        for g in range(batch * heads):
            for r, c in ((0, 0), (1, 0), (31, 29), (32, 32), (63, 63)):
                counter, lane = plan.counter_lane(g * 64 + r, c)
                cases.append(f'{{{g},{r*64+c},{counter},{lane}}}')
        checks.append(f'''
        {{
            using namespace axis{i};
            ThreeFryProbabilityState state{{0x3451u,0xf0031u,0xffffffffull}};
            const uint32_t tests[][4]={{{','.join(cases)}}};
            for (auto &v:tests) {{
                uint32_t lane;
                auto address=probability_origin(uint64_t(v[0])*4096u,state,lane)+v[1];
                auto ctr=state.base+v[2];
                threefry(state.k0,state.k1,uint32_t(ctr),uint32_t(ctr>>32),a,b);
                auto coeff=(((v[3]?b:a)&255u)>>1)<115u ? 16270u : 0u;
                assert(probability_gain(address,state,lane)==coeff);
                for (unsigned x=0; x<65536; x+=17) {{
                    auto expected=reference(x,coeff);
                    assert(canonical_probability_product(x,address,state,lane)==expected);
                    assert(dropped_product(x,coeff)==expected);
                }}
            }}
        }}''')
    code = '\n'.join([*source, 'int main() {', *checks, '}'])
    binary = tmp_path / 'reader'
    subprocess.run(['g++', '-std=c++17', '-O2', '-x', 'c++', '-', '-o', binary],
                   input=code, text=True, check=True)
    subprocess.run([binary], cwd=tmp_path, check=True)
