"""The current paired emitter must reach the original word-qualified SFPU linker."""
from copy import deepcopy

import pytest
from native_engine.sfpu_rng_selection import recognize
from native_engine.original_optimizer_resources import BUNDLE
from native_engine.original_optimizer_loader import original_module
from tt_finetune.kernels import tt_lang_threefry_uniform as uniform


def _program(rows, columns, low7):
    source = uniform.threefry_uniform_sources(rows=rows, columns=columns, writer_indices=(2, 1))
    reader = source['reader']
    if low7:
        reader = reader.replace('word >> 9', '(word & 0xffu) >> 1').replace('top + 104u', 'top + 120u')
    grid = dict(core_ranges=[dict(start_coord=dict(x=0, y=0), end_coord=dict(x=10, y=9))])
    kernels = []
    for text, ports in ((reader, [0, 1]), ('void kernel_main() {}', []), (source['writer'], [2, 1])):
        args = [dict(arg=dict(operand_index=i), arg_type='KernelArgBufferAddressOfTensor') for i in ports]
        kernels.append(dict(source=text, common_rt_args=dict(args=args), core_ranges=grid))
    cbs, tensors = [], []
    for i, shape in enumerate(([32, 32], [rows, columns], [32, 32])):
        dtype = 'Float32' if i == 1 else 'Int32'
        memory = dict(data_type=dtype, memory_config=dict(buffer_type='DRAM', tensor_memory_layout='Interleaved'),
                      storage_type='Device', tile_shape=dict(x=32, y=32))
        tensors.append(dict(desc=dict(mesh_shape=[1, 1], shape=shape, shard_status='Unsharded',
                                      layout=dict(memory_desc=memory))))
        cbs.append(dict(total_size=4096, core_range=grid,
                        formats=[dict(buffer_index=i, dtype=dtype, page_size=4096)]))
    return dict(type_type='GenericOp', type=dict(io_tensors=tensors,
                program=dict(kernels=kernels, cbs=cbs, semaphores=[])))


@pytest.mark.parametrize('rows,columns,low7', [(128, 2560, False), (32, 64, True), (1024, 1024, False)])
def test_unrolled_uniform_binding(rows, columns, low7, monkeypatch):
    monkeypatch.syspath_prepend(str(BUNDLE / "originals"))
    parent = original_module("prepare_sfpu_model_rng_6198").parent
    op = _program(rows, columns, low7)
    before = deepcopy(op)
    assert recognize(op) == parent.sources(rows, columns, low7, (11, 10))
    assert op == before
    for change in ('counter', 'writer', 'port', 'cb', 'layout'):
        alt = deepcopy(op)
        k = alt['type']['program']['kernels']
        if change == 'counter':
            k[0]['source'] = k[0]['source'].replace('key2+1u', 'key2+2u')
        if change == 'writer':
            k[2]['source'] += ' /* unknown */'
        if change == 'port':
            k[0]['common_rt_args']['args'].reverse()
        if change == 'cb':
            alt['type']['program']['cbs'][0]['total_size'] *= 2
        if change == 'layout':
            alt['type']['io_tensors'][1]['desc']['layout']['memory_desc']['data_type'] = 'BFloat16'
        assert recognize(alt) is None
