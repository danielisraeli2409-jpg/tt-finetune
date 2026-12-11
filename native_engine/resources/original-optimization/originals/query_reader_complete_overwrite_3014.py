"""Drop reader clears only when awaited reads overwrite EVERY physical byte.

No padding credit: non-power-of-two channel rows retain the original clears.
Mask clears, FIFO epochs, reads/read barriers, computation and writers stay.
An isolated transport candidate; no numerical or performance acceptance claim.
"""
import copy
import re


def transform(plan, program):
    tiles = plan.geometry.dimension // 32
    if plan.row_capacity != tiles:
        return program
    value = copy.deepcopy(program)
    reader = value['kernels'][0]
    original = reader['cpp_source']
    buffers = dict(q=0, k=1, dy=2, v=14, retained_key=22)
    for name, index in buffers.items():
        if f'noc.async_write_zeros({name},capacity*4096)' not in original:
            continue
        cb, = [x for x in program['cb_configs'] if x['buffer_index'] == index]
        assert cb['data_format'] == 'Float32'
        assert cb['page_size'] == 4096 and cb['total_size'] == tiles * 4096
        assert f'{name}.get_write_ptr()+d*4096' in original
        assert 'for (uint32_t d=0;d<dt;++d)' in original
    names = '|'.join(buffers)
    sequence = (r'(?:noc\.async_write_zeros\((?:'+names+r'),capacity\*4096\);\s*)+'
                r'noc\.write_zeros_l1_barrier\(\);')
    changed, count = re.subn(sequence, '', original)
    assert count, 'NO_COMPLETE_OVERWRITE_CLEAR_SEQUENCE'
    assert changed.count('noc.async_read(') == original.count('noc.async_read(')
    assert changed.count('noc.async_read_barrier();') == original.count('noc.async_read_barrier();')
    assert changed.count('push_back(') == original.count('push_back(')
    assert changed.count('pop_front(') == original.count('pop_front(')
    # Independent mask words are not overwritten by DRAM reads.
    assert changed.count('noc.async_write_zeros(mask,4096)') == original.count('noc.async_write_zeros(mask,4096)')
    assert changed.count('noc.async_write_zeros(retained_mask,4096)') == original.count('noc.async_write_zeros(retained_mask,4096)')
    reader['cpp_source'] = changed
    assert value['kernels'][1:] == program['kernels'][1:]
    assert {k:v for k,v in value.items() if k != 'kernels'} == {
        k:v for k,v in program.items() if k != 'kernels'}
    return value
