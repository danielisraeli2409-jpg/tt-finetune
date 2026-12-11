"""Elide only local zero writes followed by full-tile overwrites.

Select from source geometry and actual CB formats. Keep every numerical
operation, input read, read barrier, FIFO operation and physical allocation.
"""
import argparse
import copy
import json
import re
import subprocess
from pathlib import Path
from prepare_ordinal_pair_copy10415 import read, pin, canonical, escaped


def rewrite(source, program):
    dt = re.findall(r'\bdt\s*=\s*(\d+)', source)
    capacity = re.findall(r'\bcapacity\s*=\s*(\d+)', source)
    assert len(dt)==len(capacity)==1 and int(dt[0])==int(capacity[0])>0
    bindings = {}
    for declaration in re.findall(r'\bCircularBuffer\s+([^;]+);', source):
        bindings.update((name,int(index)) for name,index in
                        re.findall(r'\b(\w+)\((\d+)\)',declaration))
    pattern = re.compile(r'(?P<calls>(?:\s*noc\.async_write_zeros\(\w+,capacity\*4096\);)+)'
                         r'\s*noc\.write_zeros_l1_barrier\(\);')
    removed = []

    def replace(match):
        names = re.findall(r'noc\.async_write_zeros\((\w+),',match['calls'])
        for name in names:
            assert name in bindings
            cb = next(cb for cb in program['cbs']
                      if any(f['buffer_index']==bindings[name] for f in cb['formats']))
            assert len(cb['formats'])==1 and cb['formats'][0]['dtype']=='Float32'
            assert cb['formats'][0]['page_size']==4096
            assert cb['total_size']>=int(capacity[0])*4096
            read = 'CoreLocalMem<uint32_t>('+name+'.get_write_ptr()+d*4096),4096,'
            if read not in source:
                # The forward owner spells the same full overwrite through
                # an immediately bound local CoreLocalMem target.
                suffix=source[match.end():]
                target=(r'\s*for \(uint32_t d=0;d<dt;\+\+d\) \{\s*'
                        r'auto target=CoreLocalMem<uint32_t>\('+re.escape(name)+
                        r'\.get_write_ptr\(\)\+d\*4096\);\s*'
                        r'noc\.async_read\(\w+,target,4096,')
                assert len(names)==1 and re.match(target,suffix)
        removed.append(dict(variables=names,source=match.group(0)))
        return '\n                // All capacity pages are overwritten by the following full NoC reads.\n'

    changed = pattern.sub(replace,source)
    assert removed
    assert changed.count('noc.async_read_barrier();')==source.count('noc.async_read_barrier();')
    assert changed.count('.push_back(')==source.count('.push_back(')
    assert changed.count('.reserve_back(')==source.count('.reserve_back(')
    return changed,removed,int(dt[0])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--image',type=Path,required=True)
    ap.add_argument('--metadata',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    root=a.output.resolve();root.mkdir()
    m=Path(__file__).resolve().parent/'modular-compiled-training-20261028-001'
    bp=m/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json'
    binding=read(bp)
    for key in ('flatc','raw_BFBS','runtime'):
        assert pin(binding[key]['path'])==binding[key]
    flatc,schema=binding['flatc']['path'],binding['raw_BFBS']['path']

    def to_json(binary):
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed',
                        '-o',str(root),schema,'--',str(binary)],check=True)
        return read(root/(binary.stem+'.json'))

    def to_binary(name,document):
        path=root/(name+'.json');path.open('x').write(json.dumps(document,indent=2)+'\n')
        subprocess.run([flatc,'--binary','--size-prefixed','--filename-ext','ttnn',
                        '-o',str(root),schema,str(path)],check=True)
        return root/(name+'.ttnn')

    original=to_json(a.image)
    assert canonical(to_json(to_binary('unchanged-roundtrip',original)))==canonical(original)
    generic,=[op for p in original['programs']for op in p['operations']if op['type_type']=='GenericOp']
    program=generic['type']['program']
    before=next(k['source']for k in program['kernels']if k['config_type']=='ReaderKernelConfig')
    after,removed,tiles=rewrite(before,program)
    changed=copy.deepcopy(original)
    target=next(op for p in changed['programs']for op in p['operations']if op['type_type']=='GenericOp')
    next(k for k in target['type']['program']['kernels']
         if k['config_type']=='ReaderKernelConfig')['source']=after
    assert target['debug_info'].count(escaped(before))==1
    target['debug_info']=target['debug_info'].replace(escaped(before),escaped(after),1)
    binary=to_binary('dead-full-vector-zeros',changed)
    assert canonical(to_json(binary))==canonical(changed)
    inverse=copy.deepcopy(changed)
    op=next(op for p in inverse['programs']for op in p['operations']if op['type_type']=='GenericOp')
    next(k for k in op['type']['program']['kernels']
         if k['config_type']=='ReaderKernelConfig')['source']=before
    op['debug_info']=generic['debug_info']
    assert canonical(inverse)==canonical(original)
    metadata=read(a.metadata);metadata['programs']=changed['programs']
    metadata['original_runtime_JSON']=pin(root/'dead-full-vector-zeros.json')
    md=root/'module.json';md.open('x').write(json.dumps(metadata,indent=2)+'\n')
    report=dict(status='HOST_DEAD_FULL_TILE_ZERO_WRITE_ELISION_PASS;DEVICE_UNTESTED',
                original_image=pin(a.image),original_metadata=pin(a.metadata),candidate_image=pin(binary),
                candidate_metadata=pin(md),producer=pin(__file__),schema_binding=pin(bp),
                no_op_roundtrip_all_attributes_signed_floats_raw_payloads_exact=True,
                inverse_only_reader_and_matching_debug_string_exact=True,
                all_compute_writer_sources_operands_CBs_semaphores_unchanged=True,
                all_input_reads_read_barriers_and_FIFO_operations_preserved=True,
                capacity_equals_fully_read_dimension_tiles=tiles,removed_zero_write_groups=removed,
                full_pages_per_zero_write=tiles,new_device_buffers=0,
                no_math_precision_RNG_reduction_or_resource_guard_change=True)
    (root/'RESULT.json').open('x').write(json.dumps(report,indent=2)+'\n')
    print('DEAD_VECTOR_ZERO_WRITES_ELIDED',sum(len(x['variables'])for x in removed),'full-page ranges;DEVICE_PENDING')


if __name__=='__main__':
    main()
