"""Use the idle output processor for the next exact dropout tile."""
from pathlib import Path
import re

_CPP = Path(__file__).with_name("cpp")
_BOOT = '    const auto probability_key=threefry_probability_state(metadata_address);'
_CALL = re.compile(
    r'canonical_probability_tile_inplace(?:<false>|<true>)?'
    r'\((probability_(?:input|dp)),probability_product,group,qi,ki,(\d+)u,probability_key\);')


def _ports(program, reader, compute, writer, phase, tiles):
    # The backward pass reads saved row maxima. Only ONE side of its original
    # maximum pair is live. dK/dV never alternates sums. The correction and
    # dQ bodies leave the dK/dV partials untouched. Require this exact family.
    unused_max = 7 if tiles % 2 else 6
    unused_key = (9 if tiles % 2 else 8) if phase == 2 else 28
    if 'maximum((st%2)?6:7)' not in reader or 'maximum_cb=(st%2)?6:7;' not in compute:
        return
    if phase == 2 and 'sum_cb=(st%2)?8:9;' not in compute:
        return
    pages = [cb for cb in program['cb_configs'] if cb['buffer_index'] in (unused_max, unused_key)]
    if (len(pages) != 2 or {p['buffer_index'] for p in pages} != {unused_max, unused_key}
            or any(p['page_size'] != 4096 or p['total_size'] < 4096 for p in pages)
            or program['num_pipe_sync_semaphores']):
        return
    arithmetic = compute.replace('maximum_cb=(st%2)?6:7;', '').replace('sum_cb=(st%2)?8:9;', '')
    # Reject another compute owner. Ignore the geometry constants, never
    # references to CB indices in calls, templates or aliases.
    arithmetic = re.sub(r'constexpr uint32_t st=\d+,dt=\d+,capacity=\d+;', '', arithmetic)
    arithmetic = re.sub(
        r'const uint32_t attention_output_tile_worker=get_absolute_logical_y\(\)\*\d+u\+get_absolute_logical_x\(\);'
        r'|for \(uint32_t attention_output_job=attention_output_tile_worker;attention_output_job<\d+u;'
        r'attention_output_job\+=\d+u\) \{', '', arithmetic)
    for port in (unused_max, unused_key):
        if re.search(rf'\b{port}u?\b', arithmetic):
            return
        if re.search(rf'\b\w+\({port}u?\)', reader.replace('maximum((st%2)?6:7)', '') + writer):
            return
    return unused_max, unused_key


def pipeline_gains(program, phase, tokens):
    """Single-producer/single-consumer CBs with the same whole-row work order.

    The reader sends the key once. The writer generates one gain tile per
    pair before waiting for the output of that row. The reader pops the tile
    only after dP, including the path which first uses it for P. Compute and
    the reader's original ready/acknowledge barriers are unchanged.
    """
    if phase not in ('row_correction', 'dq', 'dkdv') or tokens % 32:
        return program
    index = ('row_correction', 'dq', 'dkdv').index(phase)
    r, c, w = program['kernels']
    reader, compute, writer = (k['cpp_source'] for k in (r, c, w))
    tiles = tokens // 32
    if (r['kernel_config']['type'] != 'ReaderKernelConfig' or
            w['kernel_config']['type'] != 'WriterKernelConfig' or
            'FORCE_INLINE uint32_t scale_keep' not in reader):
        return program
    ports = _ports(program, reader, compute, writer, index, tiles)
    if ports is None:
        return program
    gains, key = ports
    coords = (f'const uint32_t qi=({index}==2)?inner:outer;\n'
              f'                const uint32_t ki=({index}==2)?outer:inner;')
    loops = [s for s in reader.splitlines() if 'for (uint32_t attention_output_job=' in s]
    expected = ['input', 'dp'] if index == 2 else ['dp']
    if (len(loops) != 1 or writer.count(loops[0]) != 1 or compute.count(loops[0]) != 1
            or reader.count(_BOOT) != 1 or reader.count(coords) != 1
            or reader.count('for (uint32_t inner=0;inner<st;++inner)') != 1
            or reader.count('attention_output_job/st') != 1
            or _CALL.findall(reader) != [('probability_' + p, str(tokens)) for p in expected]
            or (index == 2 and 'canonical_probability_tile_inplace<true>' not in reader)
            or any(s.count('void kernel_main() {') != 1 for s in (reader, writer))):
        return program
    # Reuse the exact generated ThreeFry routine and coordinate map.
    rng = reader[reader.index('static inline uint32_t rotate_left'):reader.index('FORCE_INLINE uint32_t scale_keep')]
    rng += reader[reader.index('struct ThreeFryProbabilityState'):reader.index('FORCE_INLINE uint32_t canonical_probability_product')]
    send, produce, apply = (_CPP/'threefry_gain_stream.h').read_text().split('// ----\n')
    send = send.replace('KEY_PORT', str(key))
    produce = (produce.replace('KEY_PORT', str(key)).replace('GAIN_PORT', str(gains))
               .replace('SEQUENCE_TILES', str(tiles)).replace('ROW_LOOP', loops[0])
               .replace('COORDINATES', coords))
    get = f'void kernel_main() {{\n    CircularBuffer random_gains({gains});'
    reader = reader.replace(_BOOT, _BOOT + '\n' + send.rstrip())
    reader = reader.replace('void kernel_main() {', apply + '\n' + get)

    def consume(m):
        final = 'true' if m[1] == 'probability_dp' else 'false'
        return f'canonical_probability_apply({m[1]},probability_product,random_gains,{final});'

    r['cpp_source'] = _CALL.sub(consume, reader)
    w['cpp_source'] = (writer.replace('void kernel_main() {', rng + '\nvoid kernel_main() {')
                       .replace(loops[0], produce.rstrip()))
    return program
