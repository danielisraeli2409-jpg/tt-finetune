"""Isolated bounded-CB transport rewrite; original arithmetic stays literal.

Use the already qualified FlatBuffers schema. Only one reader's duplicate MT
tile production changes. Compute/writer sources, operands and CBs are retained.
"""
import argparse
import copy
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def pin(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def canonical(value):
    if isinstance(value, float):
        return ('float64_bits', struct.pack('<d', value).hex())
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, list):
        return [canonical(x) for x in value]
    return value


def escaped(source):
    return ''.join(('\\%02X' % ord(c)) if c in ('"', '\\') or ord(c) < 32 else c
                   for c in source)


def rewrite(source):
    call = re.compile(r'(?m)^( +)(prepare_ordinal_probability\([^\n]+\);)\n\1\2$')
    match = call.search(source)
    assert match and len(call.findall(source)) == 1
    assert source.count('prepare_ordinal_probability(') == 3
    # Preserve the original one-page FIFO and reuse dead reader-only MT scratch.
    assert match.group(2).startswith('prepare_ordinal_probability(dropout_mask,')
    changed = call.sub(lambda m: m.group(1) + m.group(2)[:-2] + ',2u);', source)
    edits = [
        ('uint32_t keep_threshold,uint32_t gain_bits,bool training) {',
         'uint32_t keep_threshold,uint32_t gain_bits,bool training,uint32_t copies=1u) {'),
        ('    output.reserve_back(1);',
         '    ASSERT(copies==1u || copies==2u);\n    output.reserve_back(1);'),
        ('    output.push_back(1);',
         '    // The reader-only MT page is dead after the final coefficient.\n'
         '    // Save that tile before publishing; retain the original one-page FIFO.\n'
         '    if(copies==2u){\n'
         '        for(uint32_t i=0;i<1024u;++i)page[i]=words[i];\n'
         '    }\n    output.push_back(1);\n'
         '    if(copies==2u){\n'
         '        output.reserve_back(1);\n'
         '        volatile tt_l1_ptr uint32_t* duplicate=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output.get_write_ptr());\n'
         '        for(uint32_t i=0;i<1024u;++i)duplicate[i]=page[i];\n'
         '        output.push_back(1);\n'
         '    }'),
    ]
    for old, new in edits:
        assert changed.count(old) == 1
        changed = changed.replace(old, new, 1)
    inverse = changed
    for old, new in reversed(edits):
        assert inverse.count(new) == 1
        inverse = inverse.replace(new, old, 1)
    merged = match.group(1) + match.group(2)[:-2] + ',2u);'
    assert inverse.count(merged) == 1
    inverse = inverse.replace(merged, match.group(0), 1)
    assert inverse == source
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--metadata', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    root = a.output.resolve()
    root.mkdir()
    m = Path(__file__).resolve().parent/'modular-compiled-training-20261028-001'
    binding_path = m/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json'
    binding = read(binding_path)
    for key in ('flatc', 'raw_BFBS', 'runtime'):
        assert pin(binding[key]['path']) == binding[key]
    flatc, schema = binding['flatc']['path'], binding['raw_BFBS']['path']

    def to_json(binary):
        subprocess.run([flatc, '--json', '--strict-json', '--defaults-json',
                        '--size-prefixed', '-o', str(root), schema, '--', str(binary)], check=True)
        return read(root/(binary.stem+'.json'))

    def to_binary(name, document):
        path = root/(name+'.json')
        path.open('x').write(json.dumps(document, indent=2)+'\n')
        subprocess.run([flatc, '--binary', '--size-prefixed', '--filename-ext', 'ttnn',
                        '-o', str(root), schema, str(path)], check=True)
        return root/(name+'.ttnn')

    original = to_json(a.image)
    roundtrip = to_binary('unchanged-roundtrip', original)
    assert canonical(to_json(roundtrip)) == canonical(original)
    selected = []
    for p in original['programs']:
        for op in p['operations']:
            if op['type_type'] == 'GenericOp':
                selected.append(op)
    assert len(selected) == 1
    generic = selected[0]
    program = generic['type']['program']
    reader = next(k for k in program['kernels'] if k['config_type'] == 'ReaderKernelConfig')
    index = re.search(r'\bdropout_mask\((\d+)\)', reader['source'])
    assert index
    fifo = next(cb for cb in program['cbs']
                if any(x['buffer_index'] == int(index[1]) for x in cb['formats']))
    assert fifo['total_size'] == 4096
    assert len(fifo['formats']) == 1 and fifo['formats'][0]['page_size'] == 4096
    assert fifo['formats'][0]['dtype'] == 'Float32'
    before = reader['source']
    after = rewrite(before)
    changed = copy.deepcopy(original)
    target = next(op for p in changed['programs'] for op in p['operations']
                  if op['type_type'] == 'GenericOp')
    target_reader = next(k for k in target['type']['program']['kernels']
                         if k['config_type'] == 'ReaderKernelConfig')
    target_reader['source'] = after
    assert target['debug_info'].count(escaped(before)) == 1
    target['debug_info'] = target['debug_info'].replace(escaped(before), escaped(after), 1)
    candidate = to_binary('ordinal-pair-copy', changed)
    assert canonical(to_json(candidate)) == canonical(changed)
    # Restore precisely those two strings; all other serialized fields match.
    inverse = copy.deepcopy(changed)
    op = next(op for p in inverse['programs'] for op in p['operations']
              if op['type_type'] == 'GenericOp')
    next(k for k in op['type']['program']['kernels']
         if k['config_type'] == 'ReaderKernelConfig')['source'] = before
    op['debug_info'] = generic['debug_info']
    assert canonical(inverse) == canonical(original)
    metadata = read(a.metadata)
    metadata['programs'] = changed['programs']
    metadata['original_runtime_JSON'] = pin(root/'ordinal-pair-copy.json')
    metadata_path = root/'module.json'
    metadata_path.open('x').write(json.dumps(metadata, indent=2)+'\n')
    report = dict(status='HOST_ORDINAL_PAIR_COPY_DESCRIPTOR_PASS;DEVICE_UNTESTED',
                  original_image=pin(a.image), original_metadata=pin(a.metadata),
                  candidate_image=pin(candidate), candidate_metadata=pin(metadata_path),
                  schema_binding=pin(binding_path), producer=pin(__file__),
                  no_op_roundtrip_all_attributes_signed_floats_and_raw_constants_exact=True,
                  inverse_only_reader_and_matching_debug_string_exact=True,
                  all_compute_writer_sources_operands_CBs_semaphores_unchanged=True,
                  original_MT_arithmetic_and_word_order_unchanged=True,
                  existing_one_page_FIFO_bytes=4096, reused_dead_reader_MT_scratch_bytes=4096, new_device_buffers=0,
                  coefficient_tile_computed_once_copied_before_original_sequential_FIFO_publications=True,
                  no_hardware_numerical_memory_or_performance_acceptance=True)
    (root/'RESULT.json').open('x').write(json.dumps(report, indent=2)+'\n')
    print('HOST_SINGLE_FIFO_PAIR_COPY_DESCRIPTOR_READY;NO_NEW_BUFFERS_OR_CB_RESERVATION')


if __name__ == '__main__':
    main()
