"""Balance independent nonidentity pages across the descriptor's actual cores."""
import re
from same_storage_scatter_transport12960 import transform as identity

def transform(reader, *, workers):
    result=identity(reader)
    if result is None:return None
    code,proof=result
    width=re.search(r'node=get_absolute_logical_y\(\)\*(\d+)u\+get_absolute_logical_x\(\);',reader)
    assert width and type(workers)is int and workers>0 and workers%int(width[1])==0
    assert proof['per_core']==(proof['pages']+workers-1)//workers
    begin,end=proof['source_interval'];source_pages=((end-begin+31)//32)*proof['columns']
    anchor='    for(uint32_t local=0;local<kPerCore;++local){'
    assert code.count(anchor)==1
    setup='''    // Keep original blocked assignment for any unresolved source/output
    // overlap. Actual accessor banks and aligned pages bound physical spans.
    const uint32_t source_banks12978=uint32_t(NUM_DRAM_BANKS);
    const uint32_t output_banks12978=uint32_t(NUM_DRAM_BANKS);
    const uint64_t source_base12978=get_common_arg_val<uint32_t>(0);
    const uint64_t output_base12978=get_common_arg_val<uint32_t>(2);
    const uint64_t source_span12978=(@SOURCE_PAGES@ull+source_banks12978-1u)/source_banks12978*source.get_aligned_page_size();
    const uint64_t output_span12978=(uint64_t(kPages)+output_banks12978-1u)/output_banks12978*output.get_aligned_page_size();
    const bool cyclic12978=get_common_arg_val<uint32_t>(1)==get_common_arg_val<uint32_t>(2) &&
        source_banks12978==output_banks12978 &&
        (source_base12978+source_span12978<=output_base12978 || output_base12978+output_span12978<=source_base12978);
'''.replace('@SOURCE_PAGES@',str(source_pages))
    code=code.replace(anchor,setup+anchor)
    old='        const uint32_t page=node*kPerCore+local;'
    assert code.count(old)==1
    code=code.replace(old,f'        const uint32_t page=cyclic12978?(node+local*{workers}u):(node*kPerCore+local);')
    proof.update(actual_descriptor_workers=workers,actual_descriptor_grid_width=int(width[1]),
        physical_source_pages=source_pages,original_blocked_schedule_on_possible_source_overlap=True,
        actual_accessor_banks_and_page_alignment_used=True,bank_count_source="QUALIFIED_HARDWARE_NUM_DRAM_BANKS",
        cyclic_pages_exactly_once=True,no_reduction_or_FP_order_change=True)
    return code,proof
