"""Move literal MT tile production to the idle writer RISC, retaining all FIFOs.

This is an isolated descriptor candidate, not production dispatch. Eligibility
comes from the actual key-owned backward program and single-owner scratch.
"""
import argparse
import copy
import json
import re
import subprocess
from pathlib import Path
from prepare_ordinal_pair_copy10415 import read, pin, canonical, escaped


def transform(program):
    before = copy.deepcopy(program)
    r = next(k for k in program['kernels'] if k['config_type'] == 'ReaderKernelConfig')
    w = next(k for k in program['kernels'] if k['config_type'] == 'WriterKernelConfig')
    c = next(k for k in program['kernels'] if k['config_type'] == 'ComputeKernelConfig')
    rs, ws = r['source'], w['source']
    assert r['ct_args'] == w['ct_args']
    assert c['ct_args']['args'] == r['ct_args']['args'][:32]
    assert r['core_ranges'] == w['core_ranges'] == c['core_ranges']
    assert 'Noc noc(0);' in rs and 'Noc noc(1);' in ws
    assert '#if 2 == 2' in ws and '#elif 2 == 2' in rs
    assert 'gradient_mma<30,27,16,17,21,1,false>' in c['source']
    assert 'cb_pop_front(0,capacity);' in c['source']
    geometry = re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);', rs)
    assert geometry and all(int(v) > 0 for v in geometry.groups())
    scratch = next(cb for cb in program['cbs'] if any(f['buffer_index'] == 18 for f in cb['formats']))
    fifo = next(cb for cb in program['cbs'] if any(f['buffer_index'] == 6 for f in cb['formats']))
    assert scratch['total_size'] == fifo['total_size'] == 4096
    assert scratch['formats'] == [dict(buffer_index=18, dtype='Int32', page_size=4096)]
    assert fifo['formats'] == [dict(buffer_index=6, dtype='Float32', page_size=4096)]
    # Scratch must not be a compute FIFO. It remains single-owner private L1.
    assert not re.search(r'cb_(?:wait_front|reserve_back|push_back|pop_front)\(18\b', c['source'])
    assert 'ordinal_state' not in ws and 'dropout_mask' not in ws
    state_line = '    CircularBuffer ordinal_state(18);'
    assert rs.count(state_line) == 1
    accessor = re.search(r'^    const auto rng_state=TensorAccessor\([^\n]+\);$', rs, re.M)
    assert accessor and 'offset<6,32>(),7>()' in accessor[0]
    assert 'get_common_arg_val<uint32_t>(7)' in accessor[0]
    args = r['common_rt_args']['args']
    assert len(args) == 8 and args[7] == dict(arg_type='KernelArgBufferAddressOfTensor', arg=dict(operand_index=6))
    assert len(w['common_rt_args']['args']) == 2
    assert w['common_rt_args']['args'] == [dict(arg_type='KernelArgBufferAddressOfTensor', arg=dict(operand_index=i)) for i in (8, 9)]
    call = re.search(r'^ +prepare_ordinal_probability\([^\n]+,true,2u\);$', rs, re.M)
    assert call and rs.count('prepare_ordinal_probability(') == 2
    assert call[0].strip().startswith('prepare_ordinal_probability(dropout_mask,ordinal_state,noc,rng_state,')
    helper = rs[rs.index('// MT19937 continuation'):rs.index('void kernel_main()')]
    helper = helper.replace('ONE reader owner', 'ONE writer owner').replace('reader-only MT page', 'writer-only MT page')
    # Only the producer changes. Coefficient arithmetic and consumer order stay literal.
    r['source'] = rs.replace(accessor[0]+'\n', '', 1).replace(state_line+'\n', '', 1).replace(call[0]+'\n', '', 1)
    r['source'] = r['source'].replace('CircularBuffer mask(5),retained_key(22),dropout_mask(6);', 'CircularBuffer mask(5),retained_key(22);', 1)
    assert r['source'].count('prepare_ordinal_probability(') == 1  # dead definition, no call
    changed_accessor = accessor[0].replace('offset<6,32>(),7>()', 'offset<6,32>(),2>()').replace('get_common_arg_val<uint32_t>(7)', 'get_common_arg_val<uint32_t>(2)')
    ws = ws.replace('void kernel_main()', helper+'void kernel_main()', 1)
    declarations = (geometry[0]+'\n'+changed_accessor.strip()+'\n'
                    '    CircularBuffer ordinal_state(18),dropout_mask(6);\n')
    ws = ws.replace('    Noc noc(1);\n', '    Noc noc(1);\n    '+declarations, 1)
    loop = re.search(r'^    for \(uint32_t attention_output_job=[^\n]+\{\n        for \(uint32_t tile=', ws, re.M)
    assert loop
    insertion = ('        // Independent producer: keep each original one-page FIFO publication.\n'
                 '        const uint32_t group=attention_output_job/st,outer=attention_output_job%st;\n'
                 '        for (uint32_t inner=0;inner<1u*st;++inner) {\n'
                 '            const uint32_t qi=inner%st;\n'
                 '            const uint32_t ki=(2==2)?outer:inner;\n'
                 '            '+call[0].strip()+'\n        }\n')
    pos = loop.end()-len('        for (uint32_t tile=')
    ws = ws[:pos]+insertion+ws[pos:]
    w['source'] = ws
    w['common_rt_args']['args'].append(copy.deepcopy(args[7]))
    # This is scheduling/port routing only. Compute and every physical resource are identical.
    inverse = copy.deepcopy(program)
    ir = next(k for k in inverse['kernels'] if k['config_type'] == 'ReaderKernelConfig')
    iw = next(k for k in inverse['kernels'] if k['config_type'] == 'WriterKernelConfig')
    ir['source'] = rs
    iw['source'] = before['kernels'][before['kernels'].index(next(k for k in before['kernels'] if k['config_type'] == 'WriterKernelConfig'))]['source']
    iw['common_rt_args'] = copy.deepcopy(next(k for k in before['kernels'] if k['config_type'] == 'WriterKernelConfig')['common_rt_args'])
    assert canonical(inverse) == canonical(before)
    return dict(old_reader=rs, new_reader=r['source'], old_writer=next(k for k in before['kernels'] if k['config_type'] == 'WriterKernelConfig')['source'], new_writer=ws,
                eligibility_geometry=dict(zip(('sequence_tiles','dimension_tiles','capacity_tiles','batch_heads'), map(int, geometry.groups()))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--metadata', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args(); root = a.output.resolve(); root.mkdir()
    m = Path(__file__).resolve().parent/'modular-compiled-training-20261028-001'
    bp = m/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json'; binding=read(bp)
    for key in ('flatc','raw_BFBS','runtime'): assert pin(binding[key]['path']) == binding[key]
    flatc,schema=binding['flatc']['path'],binding['raw_BFBS']['path']
    def decode(binary):
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(root),schema,'--',str(binary)],check=True)
        return read(root/(binary.stem+'.json'))
    def encode(name,doc):
        path=root/(name+'.json');path.open('x').write(json.dumps(doc,indent=2)+'\n')
        subprocess.run([flatc,'--binary','--size-prefixed','--filename-ext','ttnn','-o',str(root),schema,str(path)],check=True)
        return root/(name+'.ttnn')
    original=decode(a.image); assert canonical(decode(encode('unchanged-roundtrip',original))) == canonical(original)
    changed=copy.deepcopy(original)
    ops=[o for p in changed['programs']for o in p['operations']if o['type_type']=='GenericOp'];assert len(ops)==1
    op=ops[0]; proof=transform(op['type']['program'])
    for old,new in [(proof['old_reader'],proof['new_reader']),(proof['old_writer'],proof['new_writer'])]:
        assert op['debug_info'].count(escaped(old))==1
        op['debug_info']=op['debug_info'].replace(escaped(old),escaped(new),1)
    candidate=encode('writer-ordinal-overlap',changed);assert canonical(decode(candidate))==canonical(changed)
    inverse=copy.deepcopy(changed)
    next(o for p in inverse['programs']for o in p['operations']if o['type_type']=='GenericOp').update(copy.deepcopy(next(o for p in original['programs']for o in p['operations']if o['type_type']=='GenericOp')))
    assert canonical(inverse)==canonical(original)
    metadata=read(a.metadata);metadata['programs']=changed['programs'];metadata['original_runtime_JSON']=pin(root/'writer-ordinal-overlap.json')
    mp=root/'module.json';mp.open('x').write(json.dumps(metadata,indent=2)+'\n')
    report=dict(status='HOST_ORDINAL_WRITER_OVERLAP_DESCRIPTOR_PASS;DEVICE_UNTESTED',original_image=pin(a.image),original_metadata=pin(a.metadata),candidate_image=pin(candidate),candidate_metadata=pin(mp),schema_binding=pin(bp),producer=pin(__file__),
        no_op_roundtrip_all_attributes_signed_floats_raw_payloads_exact=True,
        only_reader_writer_source_and_writer_readonly_common_arg_changed=True,
        all_compute_sources_operands_CBs_semaphores_and_memory_unchanged=True,
        literal_MT_coefficients_and_consumer_FIFO_order_unchanged=True,
        sole_MT_scratch_and_coefficient_FIFO_producer_changed_reader_to_writer=True,
        no_new_buffers_or_capacity=True,new_device_buffers=0,
        original_scratch_bytes=4096,original_coefficient_FIFO_bytes=4096,
        no_hardware_numerical_memory_or_performance_acceptance=True,
        geometry=proof['eligibility_geometry'],
        dependency_reason='writer produces each pair coefficients before waiting for terminal output;compute consumes both coefficient pages before emitting output;reader Q epoch gate remains last-retired')
    (root/'RESULT.json').open('x').write(json.dumps(report,indent=2)+'\n')
    print('HOST_WRITER_ORDINAL_OVERLAP_READY;NO_NEW_RESOURCES;NOT_DEVICE_ACCEPTANCE')


if __name__=='__main__':main()
