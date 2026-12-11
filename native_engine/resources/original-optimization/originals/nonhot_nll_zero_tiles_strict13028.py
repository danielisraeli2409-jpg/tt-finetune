"""Exact positive-zero tiles when no logical row selects a vocabulary column."""
import re

def transform(reader,descriptor):
    if 'target_words[face_offset(local_row,0)]'not in reader:return None
    if not any(x in reader for x in ['words[i]=(!logical || !hot)?0u:(valid?negated:ignored_word);','words[i]=(logical && hot && valid)?0x3f80u:0u;']):return None
    count=re.search(r'if\(job>=(\d+)u\)continue;',reader)
    rows=re.search(r'const bool logical=row<(\d+)u && column<(\d+)u;',reader)
    if not(count and rows)or'outgoing.push_back(1);'not in reader:return None
    c=[k['source']for k in descriptor['kernels']if k['config_type']=='ComputeKernelConfig']
    if len(c)!=1 or c[0].strip()!='#include "api/compute/compute_kernel_api.h"\nvoid kernel_main() { return; }':return None
    n,vocabulary=map(int,rows.groups());outslot=re.search(r'outgoing\((\d+)\)',reader);assert outslot
    cb=[f for x in descriptor['cbs']for f in x['formats']if f['buffer_index']==int(outslot[1])];assert len(cb)==1 and cb[0]['dtype']=='BFloat16'and cb[0]['page_size']==2048
    incoming='incoming.reserve_back(1);'in reader
    anchor='        incoming.reserve_back(1);'if incoming else'        outgoing.reserve_back(1);'
    assert reader.count(anchor)==1
    fast='''        bool selected_column13022=false;
        const uint32_t first_column13022=column_tile*32u;
        for(uint32_t r=0;r<32u;++r){
            const int32_t target13022=static_cast<int32_t>(target_words[face_offset(r,0)]);
            if(row_tile*32u+r<@ROWS@u && target13022>=0 &&
               uint32_t(target13022)>=first_column13022 && uint32_t(target13022)<first_column13022+32u &&
               uint32_t(target13022)<@VOCAB@u)selected_column13022=true;
        }
        if(!selected_column13022){
            outgoing.reserve_back(1);
            noc.async_write_zeros(outgoing,2048);
            noc.write_zeros_l1_barrier();
            outgoing.push_back(1);
            continue;
        }
'''.replace('@ROWS@',str(n)).replace('@VOCAB@',str(vocabulary))
    # The original !logical || !hot branch is the literal integer +0 word.
    if incoming:assert 'words[i]=(!logical || !hot)?0u:(valid?negated:ignored_word);'in reader
    else:assert 'words[i]=(logical && hot && valid)?0x3f80u:0u;'in reader
    return reader.replace(anchor,fast+anchor),dict(rows=n,vocabulary=vocabulary,pages=int(count[1]),
        nonhot_pages_positive_zero_exact=True,hot_pages_literal_original=True,
        no_math_or_reduction_change=True,original_output_publication_count_preserved=True,
        zero_fill_completed_before_output_publication=True,unused_input_reads_omitted=incoming,
        original_Compute_Writer_and_CB_descriptors_unchanged=True,actual_device_acceptance='PENDING')
