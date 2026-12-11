"""Retain immutable pair inputs in their existing, exactly wrapping CBs."""
import re

def transform(reader,descriptor):
    match=re.search(r'const uint32_t qi=\((\d+)==2\)\?inner:outer;',reader)
    geometry=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader)
    if not(match and geometry)or int(match[1])not in(0,1):return None
    st,dt,capacity,bh=map(int,geometry.groups());mode=int(match[1])
    if st<2 or dt>capacity:return None
    kernels=descriptor['kernels'];compute=[k['source']for k in kernels if k['config_type']=='ComputeKernelConfig'];writer=[k['source']for k in kernels if k['config_type']=='WriterKernelConfig']
    if len(compute)!=1 or len(writer)!=1:return None
    c=compute[0];w=writer[0]
    assert 'cb_pop_front(maximum_cb,1);cb_pop_front(11,1);cb_pop_front(2,capacity);'in c
    assert "// Q is the reader's pair-epoch gate, retired last.\n                cb_pop_front(0,capacity);"in c
    maximum=6 if st%2 else 7
    retained={0:(4096,capacity),2:(2048,capacity)}
    cb={f['buffer_index']:(x['total_size'],f['page_size'])for x in descriptor['cbs']for f in x['formats']}
    for slot,(page,count)in retained.items():
        assert cb[slot]==(page*count,page),'CHANNEL_MUST_WRAP_TO_SAME_PHYSICAL_BYTES'
        assert not re.search(r'cb_reserve_back\(\s*'+str(slot)+r'\s*,',c)
        assert not re.search(r'pack_tile(?:<[^>]+>)?\([^,]*,\s*'+str(slot)+r'\s*[,)]',c)
        assert not re.search(r'CircularBuffer\s+\w+\(\s*'+str(slot)+r'\s*\)',w)
    source=reader;edits=[]
    def replace(old,new):
        nonlocal source
        assert source.count(old)==1;source=source.replace(old,new);edits.append(dict(before=old,after=new))
    for variable,bytes_ in [('q','4096'),('dy','2048')]:
        old=f'noc.async_write_zeros({variable},capacity*{bytes_});'
        replace(old,'if(inner==0){'+old+'}')
    for tensor in ['query','gradient']:
        # Each complete original call, including its real page address, stays
        # literal. Every reserve, publication, pop and barrier is unchanged.
        pattern=r'noc\.async_read\('+tensor+r',[^;]+;'
        calls=re.findall(pattern,source);assert len(calls)==1
        replace(calls[0],'if(inner==0){'+calls[0]+'}')
    inverse=source
    for e in reversed(edits):assert inverse.count(e['after'])==1;inverse=inverse.replace(e['after'],e['before'])
    assert inverse==reader
    return source,dict(sequence_tiles=st,head_dimension_tiles=dt,capacity=capacity,mode=mode,
        retained_channels=retained,edits=edits,inverse_original_reader_exact=True,
        same_physical_CB_wrap=True,single_writer_for_each_retained_channel=True,
        original_FIFO_publications_waits_and_barriers_preserved=True,
        original_Compute_Writer_and_CB_descriptors_unchanged=True,
        no_new_allocation_or_FP_math_or_RNG_change=True,
        actual_training_and_memory_acceptance='PENDING')
