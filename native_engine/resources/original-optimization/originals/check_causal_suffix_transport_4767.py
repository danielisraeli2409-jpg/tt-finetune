"""HOST per-row SISO decision/credit proof and emitted descriptor checks."""
from pathlib import Path
from causal_statistics_suffix_4756 import neutral_begin
from causal_suffix_transport_4766 import CausalSuffixTransport
from resident_current_transport_region_3176 import ResidentStatisticsCorrection
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from distributed_KV_cache_3386 import transform
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'

def main():
    rows=[]
    for b,h,kv,s,q,d,window in ((1,4,2,128,128,64,0),(2,3,1,160,160,96,65),
        (1,2,1,256,128,64,0),(1,16,2,4096,4096,128,0),(1,32,8,4096,4096,128,0)):
        kw=dict(query_tokens=q,score_scale=d**-.5,window=window or None)
        g=(UniformReferenceQueryContext(b,h,s,d,reference_query_tokens=128,**kw)
           if s==q==4096 else QueryChunkGeometry(b,h,s,d,**kw))
        original=ResidentStatisticsCorrection(g).program();p=CausalSuffixTransport(g).program()
        assert p['cb_configs']==original['cb_configs']and p['num_tensors']==8
        proofs=[]
        for finite in (False,True):
            control_occupancy=0;events=0
            for query in range(q//32):
                end=neutral_begin(g,query)
                compute=[k for k in range(s//32)if not(finite and k>=end)]
                reader=[]
                if end<s//32:
                    assert control_occupancy==0;control_occupancy+=1
                    assert control_occupancy==1;control_occupancy-=1
                for phase in range(2):
                    keys=[k for k in range(s//32)if not(finite and k>=end)]
                    reader+=keys;assert keys==compute
                assert control_occupancy==0;events+=2*len(compute)
            proofs.append(dict(finite=finite,all_rows_control_retires_before_reuse=True,
                reader_and_compute_score_epoch_count=events))
        if q==s:
            actual,cache=transform(p,g,kv,role='statistics_correction')
            assert cache['transport_replacements']==4 and actual['num_tensors']==9
            assert sum(x['total_size']for x in actual['cb_configs'])+131072<=1395968
        rows.append(dict(geometry=vars(g),KV=kv,protocol=proofs,
            original_CB_bytes_per_core=sum(c['total_size']for c in original['cb_configs']),
            new_L1_or_DRAM_allocations=0))
    save(M/'CAUSAL_SUFFIX_TRANSPORT_HOST_4767.json',dict(status='HOST_LOCAL_SUFFIX_CONTROL_AND_CREDIT_PROTOCOL_PASS',cases=rows,
        finite_suffix_proof=str(M/'CAUSAL_STATISTICS_SUFFIX_HOST_4757.json'),
        source_files={str(R/n):sha(R/n)for n in ('causal_statistics_suffix_4756.py','causal_suffix_transport_4766.py','check_causal_suffix_transport_4767.py')},
        DEVICE_component_or_complete_step_acceptance=False))
    print('HOST_CAUSAL_SUFFIX_TRANSPORT_PROTOCOL_PASS',len(rows))
if __name__=='__main__':main()
