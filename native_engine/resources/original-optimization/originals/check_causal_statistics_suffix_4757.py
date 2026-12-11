"""HOST suffix coverage/parity and literal source projection, no device use."""
import json
from pathlib import Path
from causal_statistics_suffix_4756 import neutral_begin,transform
from resident_current_transport_region_3176 import ResidentStatisticsCorrection
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from distributed_KV_cache_3386 import transform as cache
from qualify_reporting_followup import save,sha

R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'

def main():
    rows=[]
    for b,h,kv,s,q,d,start,window in ((1,4,2,128,128,64,0,0),(2,3,1,160,160,96,0,65),
        (1,2,1,256,128,64,0,0),(1,16,2,4096,4096,128,0,0),(1,32,8,4096,4096,128,0,0)):
        kw=dict(query_tokens=q,query_start=start,score_scale=d**-.5,window=window or None)
        g=(UniformReferenceQueryContext(b,h,s,d,reference_query_tokens=128,**kw)
           if s==q==4096 else QueryChunkGeometry(b,h,s,d,**kw))
        program=ResidentStatisticsCorrection(g).program();candidate,proof=transform(program,g)
        counts=[]
        for query in range(q//32):
            end=neutral_begin(g,query)
            assert 0<end<=s//32 and end%2==(s//32)%2
            skipped=list(range(end,s//32))
            assert len(skipped)%2==0
            assert all(k*32>start+query*32+31 for k in skipped)
            counts.append(len(skipped))
        if s==q:
            p,cp=cache(candidate,g,kv,role='statistics_correction')
            assert cp['transport_replacements']==4 and p['num_tensors']==9
            assert sum(x['total_size']for x in p['cb_configs'])+131072<=1395968
        rows.append(dict(geometry=vars(g),KV=kv,
            skipped_masked_key_tiles_per_head=sum(counts),original_key_tiles_per_head=(q//32)*(s//32),
            skipped_fraction=sum(counts)/((q//32)*(s//32)),proof=proof,
            source_precision_CB_reader_writer_unchanged=True))
    path=R/'source560-phased-head-schedule-001/source-qualified-001/tt_finetune/_runtime/site-packages/pjrt_plugin_tt/tt-metal/tt_metal/hw/inc/api/compute/cb_api.h'
    source=path.read_text()
    assert 'ALWI uint32_t get_tile_address(uint32_t cb_id, uint32_t tile_index)'in source
    assert 'mailbox_write(ckernel::ThreadId::MathThreadId, address)'in source
    assert 'mailbox_write(ckernel::ThreadId::PackThreadId, address)'in source
    save(M/'CAUSAL_STATISTICS_SUFFIX_HOST_4757.json',dict(status='HOST_CAUSAL_SUFFIX_PARITY_MASK_AND_LITERAL_SOURCE_PASS',
        cases=rows,SDK_address_mailbox_source=dict(path=str(path),sha256=sha(path)),
        source_files={str(R/n):sha(R/n)for n in ('causal_statistics_suffix_4756.py','check_causal_statistics_suffix_4757.py')},
        no_device_or_numerical_acceptance=True))
    print('HOST_CAUSAL_SUFFIX_PASS',[(r['geometry']['tokens'],r['skipped_fraction'])for r in rows])

if __name__=='__main__':main()
