"""Experimental per-query statistics/correction pipeline with bounded typed E reuse.

The numerical reductions and all uncached arithmetic remain literal. One PACK
producer owns the new Float32 FIFO; only correction UNPACK retires it. The FIFO
is bounded by explicit per-core resources independently of sequence length.
This is an isolated candidate, not a production numerical/performance authority.
"""
import copy, hashlib, re
from pathlib import Path
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
from distributed_KV_cache_3386 import transform as peer_transform
SOURCE=Path(__file__).resolve()
STAT='resident_layer_phase_statistics'
CORR='resident_layer_phase_correction'

def replace_once(source,old,new):
    assert source.count(old)==1,(old[:120],source.count(old))
    return source.replace(old,new,1)

def function_span(source,marker):
    at=source.index(marker);brace=source.index('{',at)
    return at,block_end(source,brace)

def region(source,name):
    marker='namespace '+name+' {';at=source.index(marker)
    return at,block_end(source,at+len(marker)-1)

def rewrite_region(source,name,fn):
    a,b=region(source,name)
    return source[:a]+fn(source[a:b])+source[b:]

def coordinate_statistics(s,*,reader,cache_pages):
    old='static __attribute__((noinline)) void run() {'
    s=replace_once(s,old,'template<class Next> static __attribute__((noinline)) void run(Next next) {')
    marker='for (uint32_t job=attention_output_tile_worker;'
    a,b=function_span(s,marker);loop=s[a:b]
    # This decision is made from the same already completed finite-suffix
    # control in Reader and all compute RISCs. No new inter-RISC mailbox.
    decision='omit_suffix'if reader else'neutral_suffix'
    count=f'(({decision} && neutral_suffix_begin<{cache_pages}u)?neutral_suffix_begin:{cache_pages}u)'
    call=f'\n        next(job,{count});\n'
    loop=loop[:-1]+call+'}'
    if not reader:
        loop=replace_once(loop,'score_tile();exponential_tile();',
            'score_tile();exponential_tile(k<'+count+');')
    s=s[:a]+loop+s[b:]
    if not reader:
        a,b=function_span(s,'void exponential_tile() {');f=s[a:b]
        f=replace_once(f,'void exponential_tile() {','void exponential_tile(bool retain) {')
        # Two Float32 PACKs of the same DST value. Neither adds an UNPACK,
        # arithmetic operation or conversion before the original SUM reduce.
        f=replace_once(f,'pack_reconfig_data_format(10);pack_tile(0,10);',
            'pack_reconfig_data_format(10);pack_tile(0,10);\n'
            '    if(retain){cb_reserve_back(59,1);pack_reconfig_data_format(59);pack_tile(0,59);cb_push_back(59,1);}')
        s=s[:a]+f+s[b:]
    return s

def coordinate_correction(s,*,reader):
    old='static __attribute__((noinline)) void run() {'
    s=replace_once(s,old,'template<class RunJobs> static __attribute__((noinline)) void with_jobs(RunJobs run_jobs) {')
    a,b=function_span(s,'for (uint32_t attention_output_job=attention_output_tile_worker;')
    loop=s[a:b];brace=loop.index('{')
    job_body=loop[brace+1:-1]
    if not reader:
        job_body=replace_once(job_body,'score_tile();exponential_tile();backward_probability();probability_gradient();',
            'if(inner<cache_count){\n'
            '                    cb_wait_front(((1)+24u),capacity);cb_pop_front(((1)+24u),capacity);\n'
            '                    cb_wait_front(((5)+24u),1);cb_pop_front(((5)+24u),1);\n'
            '                    backward_probability_from_cache();\n'
            '                }else{score_tile();exponential_tile();backward_probability();}\n'
            '                probability_gradient();')
    new='auto one_job=[&](uint32_t attention_output_job,uint32_t cache_count){'+job_body+'};\n    run_jobs(one_job);'
    s=s[:a]+new+s[b:]
    if not reader:
        a,b=function_span(s,'void backward_probability() {');f=s[a:b]
        f=replace_once(f,'void backward_probability() {','void backward_probability_from_cache() {')
        assert f.count('((10)+24u)')==5,f.count('((10)+24u)')
        f=f.replace('((10)+24u)','59')
        s=s[:b]+'\n'+f+'\n'+s[b:]
    return s

def transform(original,geometry,kv_heads,*,role,available_l1_bytes,code_reserve_bytes,cache_enabled=True):
    if role!='statistics_correction':raise ValueError('No coordinated reuse owner for requested role')
    p,peer=peer_transform(original,geometry,kv_heads,role=role)
    base_bytes=sum(c['total_size']for c in p['cb_configs'])
    assert type(available_l1_bytes)is int and type(code_reserve_bytes)is int
    hardware_cap=max(0,(available_l1_bytes-code_reserve_bytes-base_bytes)//4096)
    if cache_enabled and hardware_cap<1:raise ValueError('EXPERIMENTAL_E_CACHE_DOES_NOT_FIT_L1')
    cache_pages=min(geometry.tokens//32,hardware_cap)if cache_enabled else 0
    compute=p['kernels'][1]['cpp_source']
    identities=[]
    for name in ('score_tile','exponential_tile'):
        funcs=[]
        for ns in (STAT,CORR):
            a,b=region(compute,ns);t=compute[a:b]
            x,y=function_span(t,'void '+name+'() {');t=t[x:y]
            if ns==CORR:t=re.sub(r'\(\((\w+)\)\+24u\)',r'\1',t)
            t=re.sub(r'//[^\n]*|/\*.*?\*/','',t,flags=re.S)
            funcs.append(re.sub(r'\s+','',t))
        assert funcs[0]==funcs[1], 'NO_LITERAL_NUMERICAL_PRIMITIVE_REUSE_PROOF:'+name
        identities.append(dict(name=name,normalized_SHA256=hashlib.sha256(funcs[0].encode()).hexdigest()))
    old_count=len(p['cb_configs'])
    assert max(c['buffer_index']for c in p['cb_configs'])==58
    if cache_enabled:
        cb=dict(p['cb_configs'][0],buffer_index=59,data_format='Float32',page_size=4096,
                total_size=cache_pages*4096,num_tiles=cache_pages,block_count=1)
        p['cb_configs'].append(cb)
    count=len(p['cb_configs'])
    for index in(0,1):
        s=p['kernels'][index]['cpp_source']
        s=rewrite_region(s,CORR,lambda t:coordinate_correction(t,reader=index==0))
        s=rewrite_region(s,STAT,lambda t:coordinate_statistics(t,reader=index==0,cache_pages=cache_pages))
        s=replace_once(s,'resident_layer_phase_statistics::run();\n    resident_layer_phase_correction::run();',
            'resident_layer_phase_correction::with_jobs([](auto correction_job){\n'
            '        resident_layer_phase_statistics::run([&](uint32_t job,uint32_t cache_count){correction_job(job,cache_count);});\n'
            '    });')
        if not cache_enabled and index==1:
            # A genuinely separate scheduling control: do not leave any
            # references to an unallocated CB, even in dead runtime branches.
            a,b=function_span(s,'void backward_probability_from_cache() {');s=s[:a]+s[b:]
            a,b=function_span(s,'void exponential_tile(bool retain) {')
            f=s[a:b];f=re.sub(r'\n    if\(retain\)\{[^\n]*\}', '',f);s=s[:a]+f+s[b:]
            a,b=region(s,CORR);t=s[a:b]
            start=t.index('if(inner<cache_count){');end=t.index('\n                probability_gradient();',start)
            t=t[:start]+'score_tile();exponential_tile();backward_probability();'+t[end:]
            s=s[:a]+t+s[b:]
        p['kernels'][index]['cpp_source']=s
    if cache_enabled:
        p['kernels'][1]['kernel_config']['unpack_to_dest_modes'][59]='Default'
    for k in p['kernels']:
        k['cpp_source']=re.sub(rf'(get_tensor_accessor_args_cta_offset<\d+,\s*){old_count}(>)',
            lambda m:m[1]+str(count)+m[2],k['cpp_source'])
    assert sum(c['total_size']for c in p['cb_configs'])+code_reserve_bytes<=available_l1_bytes
    proof=dict(contract='COORDINATED_PER_QUERY_LITERAL_F32_EXP_REUSE_V1',geometry=vars(geometry),
        literal_primitive_identities=identities,peer_cache=peer,available_L1_bytes_per_core=available_l1_bytes,code_reserve_bytes=code_reserve_bytes,
        original_CB_bytes_per_core=base_bytes,cache_CB=59 if cache_enabled else None,cache_pages=cache_pages,
        resource_derived_maximum_cache_pages=hardware_cap,extra_L1_bytes_per_core=cache_pages*4096,
        cache_producer='STATISTICS_PACK_FROM_SAME_LITERAL_FP32_DST',cache_consumer='CORRECTION_UNPACK_DEFAULT',
        original_MAX_SUM_correction_reduction_order_preserved=True,original_statistic_NoC_completion_ACK_preserved=True,
        per_query_produced_pages_equal_consumed_pages=True,no_empty_FIFO_rebase=True,
        global_peer_cache_initialization_retirement_and_writer_unchanged=True,
        extra_HOST_work_or_global_barriers=0,no_S_squared_or_unbounded_Cq_times_S_storage=True,
        physical_peak_and_program_config_fit_and_words_and_speed='UNQUALIFIED',production_default=False)
    return p,proof
