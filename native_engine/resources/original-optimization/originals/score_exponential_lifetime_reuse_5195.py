"""Reuse one bounded L1 backing across MAX, normalization and correction.

MAX publishes the same packed masked-score DST to its original port and to
the existing retained-E FIFO. SUM consumes those score words and replaces
each with the exact original exponential DST; correction consumes that E.
The cached prefix avoids the entire second QK/scale/mask pass. FIFO cursors
advance through real retirements: no empty-pointer reset or new allocation.
"""
import copy,hashlib,re
from pathlib import Path
from coordinated_statistics_transport_5120 import transform as parent
from coordinated_statistics_reuse_5100 import STAT,region,function_span,rewrite_region,replace_once
SOURCE=Path(__file__).resolve()

def compute_region(s,pages):
    a,b=function_span(s,'void score_tile() {');f=s[a:b]
    f=replace_once(f,'void score_tile() {','void score_tile(bool retain_score) {')
    f=replace_once(f,'pack_reconfig_data_format(4);pack_tile(0,4);',
        'pack_reconfig_data_format(4);pack_tile(0,4);\n'
        '    if(retain_score){cb_reserve_back(59,1);pack_reconfig_data_format(59);pack_tile(0,59);cb_push_back(59,1);}')
    s=s[:a]+f+s[b:]
    a,b=function_span(s,'void exponential_tile(bool retain) {');cached=s[a:b]
    cached=replace_once(cached,'void exponential_tile(bool retain) {','void exponential_from_score_cache() {')
    cached=re.sub(r'\b4\b','59',cached)
    # Pop the consumed score before reserving an E page from the same full
    # FIFO. PACK cannot overwrite its input before the original exponential
    # reaches DST and commits; UNPACK's real pop supplies the returned credit.
    old='    if(retain){cb_reserve_back(59,1);pack_reconfig_data_format(59);pack_tile(0,59);cb_push_back(59,1);}'
    cached=replace_once(cached,old,
        '    cb_pop_front(59,1);\n'
        '    cb_reserve_back(59,1);pack_reconfig_data_format(59);pack_tile(0,59);cb_push_back(59,1);')
    cached=replace_once(cached,'tile_regs_release();cb_push_back(10,1);cb_pop_front(59,1);',
        'tile_regs_release();cb_push_back(10,1);')
    s=s[:b]+'\n'+cached+'\n'+s[b:]
    # Match only the standalone MAX-pass call. Its reduction may use a
    # qualified grouped hierarchy at long geometries; leave that literal.
    s=replace_once(s,'            score_tile();\n',
        f'            score_tile(k<{pages}u);\n')
    count=f'((neutral_suffix && neutral_suffix_begin<{pages}u)?neutral_suffix_begin:{pages}u)'
    s=replace_once(s,'score_tile();exponential_tile(k<'+count+');',
        'if(k<'+count+'){\n'
        '                cb_wait_front(1,capacity);cb_pop_front(1,capacity);\n'
        '                cb_wait_front(5,1);cb_pop_front(5,1);\n'
        '                exponential_from_score_cache();\n'
        '            }else{score_tile(false);exponential_tile(false);}')
    return s


def reader_region(s,pages):
    marker='                k.reserve_back(capacity);';start=s.index(marker)
    stop=s.index('                noc.async_read_barrier();k.push_back(capacity);',start)
    body=s[start+len(marker):stop]
    assert 'distributed_kv_cache::read(0u,'in body
    # The first pass initializes scores. At pass1 the cached prefix's K and
    # mask payloads have no consumer; retain the original credits/barriers.
    use=f'!(pass==1 && ki<{pages}u)'
    s=s[:start]+marker+'\n                if('+use+'){'+body+'\n                }\n'+s[stop:]
    start=s.index('                mask.reserve_back(1);')+len('                mask.reserve_back(1);')
    stop=s.index('                mask.push_back(1);',start)
    body=s[start:stop]
    assert 'previous_mask_kind=kind;previous_mask_address=mask_address;previous_second_address=second_address;'in body
    # Initialized-row tags update only when real mask bytes are written.
    return s[:start]+'\n                if('+use+'){'+body+'\n                }\n'+s[stop:]


def transform(original,geometry,kv_heads,**kwargs):
    p,proof=parent(original,geometry,kv_heads,**kwargs)
    if not kwargs.get('cache_enabled',True):return p,proof
    before=copy.deepcopy(p);pages=proof['cache_pages'];assert pages>0
    cbs={x['buffer_index']:x for x in p['cb_configs']}
    assert cbs[4]['data_format']==cbs[59]['data_format']=='Float32'
    assert cbs[4]['page_size']==cbs[59]['page_size']==4096
    modes=p['kernels'][1]['kernel_config']['unpack_to_dest_modes']
    assert modes[4]==modes[10]==modes[59]=='Default','CACHE_REQUIRES_SAME_ORIGINAL_SCORE_AND_EXP_UNPACK_BOUNDARY'
    p['kernels'][0]['cpp_source']=rewrite_region(p['kernels'][0]['cpp_source'],STAT,lambda s:reader_region(s,pages))
    p['kernels'][1]['cpp_source']=rewrite_region(p['kernels'][1]['cpp_source'],STAT,lambda s:compute_region(s,pages))
    assert {k:v for k,v in p.items()if k!='kernels'}=={k:v for k,v in before.items()if k!='kernels'}
    assert p['kernels'][2:]==before['kernels'][2:]
    assert all({k:v for k,v in x.items()if k!='cpp_source'}=={k:v for k,v in y.items()if k!='cpp_source'}for x,y in zip(p['kernels'],before['kernels'],strict=True))
    return p,dict(proof,contract='SAME_PHYSICAL_FIFO_MASKED_SCORE_THEN_EXPONENTIAL_THEN_CORRECTION_V1',
        implementation_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        parent_cache_contract=proof['contract'],cache_value_epochs=['MAX_MASKED_SCORE','SUM_EXPONENTIAL','CORRECTION_CONSUMED'],
        original_score_DST_packed_twice_without_extra_unpack=True,
        original_MAX_and_SUM_recurrence_and_pack_boundaries_unchanged=True,
        cached_score_unpack_equals_original_score_unpack=True,
        same_single_PACK_producer_and_UNPACK_consumer_processor=True,
        original_SCORE_input_retired_before_same_FIFO_EXP_reservation=True,
        actual_FIFO_cursor_advancement_per_query='2*ACTUALLY_CACHED_PREFIX;NO_EMPTY_FIFO_RESET',
        cache_pages_independent_of_sequence_limit=True,
        second_QK_scale_mask_pass_elided_only_for_proven_cached_prefix=True,
        all_original_reader_FIFO_credits_and_barriers_retained=True,
        unused_payloads_never_gain_initialized_mask_tags=True,
        extra_L1_or_DRAM_bytes=0,extra_HOST_work_or_global_barriers=0,
        full_training_state_and_physical_and_latency_acceptance='PENDING')
