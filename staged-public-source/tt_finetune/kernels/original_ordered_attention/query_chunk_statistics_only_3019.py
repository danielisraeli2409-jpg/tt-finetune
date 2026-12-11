"""Normalization-only rematerialization, selected only for a proven dead result.

Keep both literal max/sum passes and every FP32 boundary. The discarded P@V
pass and output writer are absent. No buffers are freed, aliased or resized.
CB13, unused without P@V, acknowledges completed statistic NoC writes to the
UNPACK thread before max/inverse can be retired. PACK-only credit is not an
UNPACK completion fence. No production/default selection is changed.
"""
import copy
import hashlib
from pathlib import Path

from .query_chunk_output_schedule_2944 import OutputQueryChunkForward
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end


def transform(plan, program, *, discarded_output_proven):
    assert discarded_output_proven, 'COMPILER_DEAD_OUTPUT_PROOF_REQUIRED'
    assert isinstance(plan, OutputQueryChunkForward)
    value = copy.deepcopy(program)
    reader,compute,writer = value['kernels']
    ack, = [x for x in value['cb_configs'] if x['buffer_index']==13]
    assert ack['page_size']==ack['total_size']==4096 and ack['block_count']==1
    body = reader['cpp_source']
    marker = '\n            if (pass==2) {'
    assert body.count(marker)==1
    begin = body.index(marker)
    opening = begin+len(marker)-1
    end = block_end(body,opening)
    publish = body[opening+1:end-1]
    assert 'ready.wait_front(1);' in publish and 'noc.async_write_barrier();ready.pop_front(1);' in publish
    body = body[:begin]+body[end:]
    old = 'for (uint32_t pass=0;pass<3;++pass) {'
    assert body.count(old)==1
    body = body.replace(old,'for (uint32_t pass=0;pass<2;++pass) {')
    marker = 'for (uint32_t pass=0;pass<2;++pass) {'
    opening = body.index(marker)+len(marker)-1
    end = block_end(body,opening)
    acknowledge = '''
        // Reader is the sole ACK producer. Credit only: no payload is read.
        // Publish only after the existing statistic NoC write barrier.
        statistics_ack.reserve_back(1);
        statistics_ack.push_back(1);
'''
    body = body[:end]+publish+acknowledge+body[end:]
    declaration = '    CircularBuffer maximum(max_cb),inverse(11);'
    assert body.count(declaration)==1
    body = body.replace(declaration,declaration+'\n    CircularBuffer statistics_ack(13);')
    reader['cpp_source'] = body
    body = compute['cpp_source']
    old = '''        for (uint32_t k=0;k<st;++k) {
            score_tile();exponential_tile();probability_tile();value_tile(k);
        }'''
    assert body.count(old)==1
    body = body.replace(old,'''        // UNPACK waits for the reader's completed statistic writes.
        cb_wait_front(13,1);cb_pop_front(13,1);''')
    compute['cpp_source'] = body
    writer['cpp_source'] = '''// First public result is linker-proven unobservable.
// Keep its allocation/ownership; publish no stale value as a training result.
void kernel_main() {}
'''
    assert {k:v for k,v in value.items() if k!='kernels'} == {
        k:v for k,v in program.items() if k!='kernels'}
    return value


class StatisticsOnlyQueryChunkForward(OutputQueryChunkForward):
    requires_compiler_dead_result_proof = True

    def program(self):
        # Explicit component construction is allowed; compiler integration must
        # additionally bind the whole-program consumer proof before selection.
        return transform(self,super().program(),discarded_output_proven=True)

    def identity(self):
        return hashlib.sha256((super().identity()+
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
