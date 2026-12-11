"""Reuse the historical invocation-local mask-word cache for Boolean owners.

Only deterministic reader stores change. Computation, CBs, ports, reductions,
and completion are untouched. Partial tiles retain their literal original fill.
This is an isolated performance candidate, not an accepted numerical owner.
"""
import copy
import hashlib
from pathlib import Path

from .query_chunk_output_schedule_2944 import (
    OutputQueryChunkForward, OutputQueryChunkBackward)


def classify(qi, ki, causal, window, query_start=0):
    """Same corner test as candidate002, using actual global query positions."""
    q0, k0 = query_start + qi * 32, ki * 32
    if ((not causal or k0 + 31 <= q0)
            and (not window or k0 + window > q0 + 31)):
        return 0
    if ((causal and k0 > q0 + 31)
            or (window and k0 + 31 + window <= q0)):
        return 1
    return 2


def transform(plan, program):
    g = plan.geometry
    if plan.mask_operation != 'where' or g.mask_fill != float('-inf'):
        return program
    if g.tokens + max(g.window or 0, 0) >= 2**32:
        return program
    forward = isinstance(plan, OutputQueryChunkForward)
    phase = -1 if forward else plan.phase_index
    indices = (5,) if forward or phase == 0 else (5, 23)
    for index in indices:
        cb, = [c for c in program['cb_configs'] if c['buffer_index'] == index]
        assert cb['page_size'] == cb['total_size'] == 4096
        assert cb['block_count'] == 1
    value = copy.deepcopy(program)
    reader = value['kernels'][0]
    assert reader['kernel_config']['type'] == 'ReaderKernelConfig'
    body = reader['cpp_source']
    marker = ('    for (uint32_t job=attention_output_tile_worker;' if forward else
              '    for (uint32_t attention_output_job=attention_output_tile_worker;')
    assert body.count(marker) == 1, 'REQUIRES_COMPLETE_OUTPUT_ROW_OWNER'
    body = body.replace(marker,
        '    uint32_t previous_mask_kind=3u,previous_mask_address=0u,previous_second_address=0u;\n' + marker)
    start = body.index('                volatile tt_l1_ptr uint32_t* ' +
                       ('bits=' if forward else 'first='))
    end = body.index('                mask.push_back(1);', start)
    literal = body[start:end]
    assert literal.count('for (uint32_t i=0;i<1024;++i)') == 1
    assert '0x3f800000u:0u;' in literal
    # Preserve the original diagonal/window mask word loop byte-for-byte.
    assert f'row=(qi+{g.query_start//32}u)*32+' in literal
    second_address = ('' if forward else f'''\n#if {phase} != 0
                second_address=retained_mask.get_write_ptr();
#endif''')
    second_pointer = ('' if forward else f'''\n#if {phase} != 0
                        volatile tt_l1_ptr uint32_t* second=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(second_address);
#endif''')
    second_fill = ('' if forward else f'''\n#if {phase} != 0
                            second[i]=0x3f800000u;
#endif''')
    second_zero = ('' if forward else f'''\n#if {phase} != 0
                        noc.async_write_zeros(retained_mask,4096);
#endif''')
    replacement = f'''                const uint32_t mask_address=mask.get_write_ptr();
                uint32_t second_address=0u;{second_address}
                const uint32_t q0={g.query_start}u+qi*32u,k0=ki*32u;
                const bool full=(!causal || k0+31u<=q0) && (!window || k0+window>q0+31u);
                const bool blocked=(causal && k0>q0+31u) || (window && k0+31u+window<=q0);
                const uint32_t kind=full?0u:(blocked?1u:2u);
                if (kind==2u || previous_mask_kind!=kind
                        || previous_mask_address!=mask_address || previous_second_address!=second_address) {{
                    if (kind==0u) {{
                        volatile tt_l1_ptr uint32_t* first=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_address);{second_pointer}
                        for (uint32_t i=0;i<1024;++i) {{
                            first[i]=0x3f800000u;{second_fill}
                        }}
                    }} else if (kind==1u) {{
                        noc.async_write_zeros(mask,4096);{second_zero}
                        noc.write_zeros_l1_barrier();
                    }} else {{
{literal}                    }}
                }}
                previous_mask_kind=kind;previous_mask_address=mask_address;previous_second_address=second_address;
'''
    reader['cpp_source'] = body[:start] + replacement + body[end:]
    assert value['kernels'][1:] == program['kernels'][1:]
    assert {k:v for k,v in value.items() if k != 'kernels'} == {
        k:v for k,v in program.items() if k != 'kernels'}
    return value


class CachedQueryChunkForward(OutputQueryChunkForward):
    def program(self):
        return transform(self, super().program())

    def identity(self):
        return hashlib.sha256((super().identity() +
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()


class CachedQueryChunkBackward(OutputQueryChunkBackward):
    def program(self):
        return transform(self, super().program())

    def identity(self):
        return hashlib.sha256((super().identity() +
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
