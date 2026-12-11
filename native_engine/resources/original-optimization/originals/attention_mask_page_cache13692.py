"""Reuse an unchanged, private Boolean mask page after consumer retirement.

Only the reader writes this CB. A reserve still precedes each publication;
pointer identity and the proved whole-page mask class both must match.
Partial tiles always execute the literal original per-element construction.
"""
import copy
import re


def mask_class(query_tile,key_tile,*,causal,window):
    first_q,last_q=query_tile*32,query_tile*32+31
    first_k,last_k=key_tile*32,key_tile*32+31
    if (causal and first_k>last_q)or(window and last_k+window<=first_q):
        return 2  # every original word is zero
    if (not causal or last_k<=first_q)and(not window or first_k+window>last_q):
        return 1  # every original word is 0x3f800000
    return 0      # literal original element loop required


def cache_mask_pages(program):
    if program.get('num_tensors')!=6 or program.get('num_pipe_sync_semaphores')!=0:
        raise ValueError('only the explicit private six-port forward contract is eligible')
    result=copy.deepcopy(program)
    kernels=result.get('kernels',[])
    if [x.get('thread_type')for x in kernels]!=['noc','compute','noc']:
        raise ValueError('private reader/compute/writer required')
    body=kernels[0]['cpp_source']
    start=re.search(r'const uint32_t row=\(qi\+(\d+)u\)\*32\+',body)
    geometry=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',body)
    window_match=re.search(r'constexpr uint32_t window=(\d+);',body)
    if not start or not geometry or not window_match:
        raise ValueError('literal typed mask geometry required')
    origin=int(start[1]);st=int(geometry[1]);window=int(window_match[1])
    if st*32-1+window>=2**32:
        return result,dict(eligible=False,reason='ORIGINAL_UINT32_MASK_OVERFLOW_UNQUALIFIED_FOR_CLASSIFICATION')
    epoch='        for (uint32_t pass=0;pass<3;++pass) {'
    before_state=epoch
    after_state=('        int32_t retained_mask_class=-1;\n'
        '        uint32_t retained_mask_pointer=0;\n'+epoch)
    if body.count(epoch)!=1:
        raise ValueError('one query-job pass epoch required')
    begin=body.index('                mask.reserve_back(1);\n')
    end=body.index('                mask.push_back(1);',begin)
    prefix='                mask.reserve_back(1);\n'
    original=body[begin:end]
    assert original.startswith(prefix)
    literal=original[len(prefix):]
    assert 'bits[i]=permitted?0x3f800000u:0u;' in literal
    assert '(!causal || col<=row) && (!window || col+window>row)' in literal
    replacement=prefix+f'''                const uint32_t mask_query_min=(qi+{origin}u)*32u;
                const uint32_t mask_query_max=mask_query_min+31u;
                const uint32_t mask_key_min=ki*32u,mask_key_max=mask_key_min+31u;
                const int32_t current_mask_class=
                    ((causal && mask_key_min>mask_query_max) || (window && mask_key_max+window<=mask_query_min))?2:
                    (((!causal || mask_key_max<=mask_query_min) && (!window || mask_key_min+window>mask_query_max))?1:0);
                const uint32_t current_mask_pointer=mask.get_write_ptr();
                if(current_mask_class==0 || retained_mask_class!=current_mask_class || retained_mask_pointer!=current_mask_pointer) {{
'''+literal+'''                }
                retained_mask_class=current_mask_class;
                retained_mask_pointer=current_mask_pointer;
'''
    assert body.count(original)==1
    body=body.replace(original,replacement).replace(before_state,after_state)
    kernels[0]['cpp_source']=body
    inverse=copy.deepcopy(result)
    assert body.count(replacement)==1 and body.count(after_state)==1
    inverse['kernels'][0]['cpp_source']=body.replace(after_state,before_state).replace(replacement,original)
    if inverse!=program:
        raise ValueError('non-reader-cache field changed')
    return result,dict(eligible=True,query_start_tile=origin,sequence_tiles=st,window=window,
        before_state=before_state,after_state=after_state,before=original,after=replacement,
        original_partial_mask_loop_literal=True,CB_reserve_push_and_compute_consumption_unchanged=True,
        numerical_compute_writer_ports_CB_sizes_masks_and_precision_unchanged=True)
