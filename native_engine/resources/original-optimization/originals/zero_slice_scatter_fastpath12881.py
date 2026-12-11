"""Pure integer fast path for source-exact all-zero slice-backward tiles.

No import side effects. This is a prepared, UNTESTED device candidate. Pages
that may contain any transferred row retain the entire original implementation.
"""
import re

def transform(reader):
    if 'const uint32_t compact=(output_row/kS)*(kS-1u)+token;' not in reader:
        return None
    zero_mode='for(uint32_t i=0;i<512u;++i)words[i]=0u;' in reader
    previous_read='''        noc.async_read(previous,CoreLocalMem<uint32_t>(output_l1),2048,{.page_id=page},{});
        noc.async_read_barrier();'''
    previous_mode=previous_read in reader
    if zero_mode==previous_mode or ',2048);' not in reader:
        return None
    shape=re.search(r'constexpr uint32_t kS=(\d+)u,kOutputRows=(\d+)u,kVocabulary=(\d+)u;',reader)
    pages=re.search(r'constexpr uint32_t kColumns=(\d+)u,kPages=(\d+)u,kPerCore=(\d+)u;',reader)
    interval=re.search(r'if\(compact>=(\d+)u && compact<(\d+)u\)\{source_row=compact-(\d+)u;transfer=true;\}',reader)
    if not (shape and pages and interval):return None
    sequence,rows,vocabulary=map(int,shape.groups())
    columns,count,percore=map(int,pages.groups())
    begin,end,offset=map(int,interval.groups())
    assert sequence>0 and columns>0 and begin==offset and begin<end
    assert ((count+columns-1)//columns)*32 < 2**32-32
    anchor='        if(page>=kPages)continue;'
    assert reader.count(anchor)==1
    fast='''
        // f(r) is nondecreasing even across the dropped last-token rows.
        // Disjoint compact intervals prove NO source value is read here.
        // Keep physical padding and every positive-zero word unchanged.
        const uint32_t first_row=(page/kColumns)*32u,last_row=first_row+31u;
        const uint32_t first_compact=(first_row/kS)*(kS-1u)+first_row%kS;
        const uint32_t last_compact=(last_row/kS)*(kS-1u)+last_row%kS;
        if((first_row>=kOutputRows || last_compact<@BEGIN@u || first_compact>=@END@u)@COPY_GUARD@){
@ZERO@
            noc.async_write(CoreLocalMem<uint32_t>(output_l1),output,2048,{}, {.page_id=page});
            noc.async_write_barrier();
            continue;
        }
'''.replace('@BEGIN@',str(begin)).replace('@END@',str(end))
    guard=' && last_row<kOutputRows && first_row/kS==last_row/kS && last_row%kS<kS-1u && (page%kColumns)*32u+31u<kVocabulary' if previous_mode else ''
    zero='            noc.async_write_zeros(destination,2048);\n            noc.write_zeros_l1_barrier();' if zero_mode else '            // Original previous-page read has completed. Every word is retained.'
    fast=fast.replace('@COPY_GUARD@',guard).replace('@ZERO@',zero)
    # Exhaust all row tiles for the actual descriptor. The independent
    # original predicate includes invalid physical rows and dropped labels.
    fast_pages=0
    for tile in range((count+columns-1)//columns):
        first=tile*32;last=first+31
        lo=(first//sequence)*(sequence-1)+first%sequence
        hi=(last//sequence)*(sequence-1)+last%sequence
        fast_page=first>=rows or hi<begin or lo>=end
        original_transfers=[r for r in range(first,last+1)
            if r<rows and r%sequence!=sequence-1
            and begin <= (r//sequence)*(sequence-1)+r%sequence < end]
        assert not fast_page or not original_transfers
        if previous_mode:
            fast_page=fast_page and last<rows and first//sequence==last//sequence and last%sequence<sequence-1
            if fast_page:assert all(r<rows and r%sequence!=sequence-1 for r in range(first,last+1))
        eligible_columns=min(columns,count-tile*columns,vocabulary//32 if previous_mode else columns)
        fast_pages += eligible_columns if fast_page else 0
    before=anchor if zero_mode else previous_read
    assert reader.count(before)==1
    return reader.replace(before,before+fast),dict(sequence=sequence,output_rows=rows,vocabulary=vocabulary,columns=columns,pages=count,per_core=percore,source_interval=[begin,end],mode='ZERO_PAGE' if zero_mode else 'UNCHANGED_PREVIOUS_PAGE',proven_fast_pages=fast_pages,total_physical_output_bytes=count*2048,zero_physical_output_bytes=fast_pages*2048 if zero_mode else 0,unchanged_previous_copy_bytes=fast_pages*2048 if previous_mode else 0,all_original_transfer_pages_keep_original_code=True,original_signed_positive_zero_padding_preserved=True,HOST_actual_geometry_predicate_proof=True,DEVICE_execution='NOT_RUN')
