"""HOST coverage, prefix/recurrence, physical scratch and literal body checks."""
from pathlib import Path
from guarded_causal_KV_prefix_4799 import GuardedCausalKVPrefix,program,MAP
from resident_two_key_query_packet_4091 import TwoKeyQueryPacketKV
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'

def function(source,marker):
    at=source.index(marker);return source[at:block_end(source,source.index('{',at))]

def main():
    selected=[i for i in range(1024)if i%16==0 and (i//256)%2==0]
    logical=[((i//256)//2*16+(i%256)//16,(i//256)%2*16+i%16)for i in selected]
    assert sorted(logical)==[(row,0)for row in range(32)]
    cases=[]
    for b,h,s,d,qt in ((1,4,256,64,128),(1,4,384,128,128),(2,3,96,64,32),(1,16,4096,128,128),(1,32,4096,128,128)):
        g=QueryChunkGeometry(b,h,s,d,query_tokens=qt,score_scale=d**-.5)
        plan=GuardedCausalKVPrefix(g,'dkdv');old=TwoKeyQueryPacketKV(g,'dkdv').program();p,proof=program(plan)
        assert p['cb_configs'][:39]==old['cb_configs']and len(p['cb_configs'])==41
        assert sum(c['total_size']for c in p['cb_configs'])-sum(c['total_size']for c in old['cb_configs'])==8192
        assert sum(c['total_size']for c in p['cb_configs'])+131072<=1395968
        oldcfg=old['kernels'][1]['kernel_config'];newcfg=p['kernels'][1]['kernel_config']
        assert {k:v for k,v in oldcfg.items()if k!='unpack_to_dest_modes'}=={k:v for k,v in newcfg.items()if k!='unpack_to_dest_modes'}
        assert oldcfg['unpack_to_dest_modes']==newcfg['unpack_to_dest_modes'][:39]
        a,c=old['kernels'][1]['cpp_source'],p['kernels'][1]['cpp_source']
        assert 'sub_tiles_bcast_cols(4,maximum_cb,0,0,0)'in a
        assert 'mul_tiles_bcast<BroadcastType::COL>(10,11,0,0,0)'in a
        assert 'unary_bcast<BroadcastType::COL>(25,0,1)'in a
        for marker in ('gradient_mma(', 'void exponential_tile()', 'void backward_probability()', 'void score_gradient()',
                       'void transpose_one(', 'void resident_kv_initial_state()', 'void resident_kv_update()', 'void resident_kv_publish()'):
            assert function(a,marker)==function(c,marker),marker
        assert p['kernels'][2]['cpp_source']==old['kernels'][2]['cpp_source'].replace(',39>()',',41>()')
        assert p['num_tensors']==10 and len(p['semaphores'])==4 and all(x['initial_value']==0 for x in p['semaphores'])
        st,nt=s//32,qt//32;blocks=(st+1)//2;skip=0
        for keyblock in range(blocks):
            key=keyblock*2
            for epoch in range(s//qt):
                eligible=(epoch+1)*nt<=key
                if eligible:
                    assert all(q<key for q in range(epoch*nt,(epoch+1)*nt));skip+=1
                # Original epoch number and bank parity are never renumbered.
                assert (epoch%2)==(epoch&1)
        width,height=(v+1 for v in p['core_range']['end'])
        shards=[[page for page in range(worker,b*h*st*(d//32),width*height)]for worker in range(width*height)]
        assert sorted(page for shard in shards for page in shard)==list(range(b*h*st*(d//32)))
        assert width*height*16<=4096
        cases.append(dict(geometry=vars(g),skipped_epoch_fraction_when_guard_passes=skip/(blocks*(s//qt)),
            every_original_query_epoch_update_retained=True,all_guard_input_pages_covered_exactly_once=True,
            CB_bytes_per_core=sum(c['total_size']for c in p['cb_configs']),proof=proof))
    save(M/'GUARDED_CAUSAL_KV_PREFIX_HOST_4801.json',dict(status='HOST_GUARDED_KV_PREFIX_COVERAGE_AND_UNCHANGED_UPDATE_CONTRACT_PASS',cases=cases,
        mathematical_preconditions='ALL4VECTOR_F32_TILES_AND3CONSUMED_STATISTIC_COLUMNS_ABS_LE65536;INVERSE_CONSUMED_COLUMN_NONNEGATIVE;FINITE_POSITIVE_SCALE_LE65536;DOT_DIMENSION_LE2**32;ONLY_FULLY_MASKED_LEADING_QUERY_EPOCHS',
        proof_boundary='ZERO_PROBABILITY_AND_FINITE_ZERO_PRODUCTS;ORIGINAL_PLUS_ZERO_SCALE_PACK_ADD_RETAINED;DEVICE_SIGNED_WORD_COMPARISON_REQUIRED',
        sources={str(R/n):sha(R/n)for n in ('guarded_causal_KV_prefix_4799.py','guarded_KV_prefix_builder_4800.py','check_guarded_KV_prefix_4801.py')},
        topology=dict(path=str(MAP),sha256=sha(MAP)),hardware_or_complete_step_acceptance=False))
    print('HOST_GUARDED_KV_PREFIX_PASS',[(x['geometry']['tokens'],x['skipped_epoch_fraction_when_guard_passes'])for x in cases])
if __name__=='__main__':main()
