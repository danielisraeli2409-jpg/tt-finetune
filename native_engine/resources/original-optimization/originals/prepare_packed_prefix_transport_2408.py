"""Reuse prefix-before-tilize for geometry-selected, movement-only modules.

No arithmetic, public port, training instruction, or lifetime is removed.
Independent exact metadata comparison includes floating-point signed zeros.
"""
import argparse
import copy
import ctypes
import json
import os
import subprocess
from pathlib import Path
from prepare_packed_window_candidate_663 import refs, semantics
from prepare_generic_packed_window_701 import signed_json
from qualify_reporting_followup import sha, save

R = Path(__file__).resolve().parent
M = R / 'modular-compiled-training-20261028-001'
read = lambda p: json.loads(Path(p).read_text())
pin = lambda p: dict(path=str(p), sha256=sha(p))
MOVEMENT = {'ToLayoutOp', 'SliceOp', 'DeallocateOp', 'ReshapeOp',
            'ConcatenateHeadsOp', 'TransposeOp', 'PermuteOp', 'GetDeviceOp'}


def prefix(doc):
    if len(doc['programs']) != 1:
        return None
    p = doc['programs'][0]
    ops = p['operations']
    if any(op['type_type'] not in MOVEMENT for op in ops):
        return None
    for i in range(len(ops) - 3):
        if [op['type_type'] for op in ops[i:i+4]] != ['ToLayoutOp', 'DeallocateOp', 'SliceOp', 'DeallocateOp']:
            continue
        layout, d1, selected, d2 = [op['type'] for op in ops[i:i+4]]
        original = layout['in']
        if original not in p['inputs'] or layout['layout'] != 'Tile' or layout['dtype'] is not None:
            continue
        desc = original['desc']; shape = desc['shape']; mem = desc['layout']['memory_desc']
        if len(shape) != 2 or shape[1] % 32 or mem['data_type'] != 'BFloat16' or mem['tile_shape'] != {'x': 1, 'y': 1}:
            continue
        if mem['storage_type'] != 'Device' or mem['memory_config'] != {'buffer_type': 'DRAM', 'tensor_memory_layout': 'Interleaved'}:
            continue
        if desc['shard_status'] != 'Unsharded' or desc['mesh_shape'] != [1, 1]:
            continue
        if selected['in'] != layout['out'] or selected['params_type'] != 'SliceStaticOpParams' or selected['step'] != [1, 1]:
            continue
        params = selected['params']
        if params['begins'] != [0, 0] or params['ends'][1] != shape[1]:
            continue
        rows = params['ends'][0]
        if not 0 < rows < shape[0] or rows % 32:
            continue
        if d1 != {'in': original, 'force': False} or d2 != {'in': layout['out'], 'force': False}:
            continue
        # Neither replaced intermediate may escape the exact four-op chain.
        private_ids = {original['global_id'], layout['out']['global_id']}
        if any(v['global_id'] in private_ids for v in p['outputs']):
            continue
        if any(v['global_id'] in private_ids for j, op in enumerate(ops) if not i <= j < i+4 for v in refs(op['type'])):
            continue
        return dict(index=i, original_rows=shape[0], rows=rows, columns=shape[1])
    return None


def expected(doc, window):
    d = copy.deepcopy(doc); ops = d['programs'][0]['operations']; i = window['index']
    layout, selected = copy.deepcopy(ops[i]['type']), copy.deepcopy(ops[i+2]['type'])
    row = copy.deepcopy(layout['in']); row['global_id'] = layout['out']['global_id']
    row['desc']['shape'] = [window['rows'], window['columns']]
    row['desc']['local_shape'] = row['desc']['shape'][:]
    selected['in'] = layout['in']; selected['out'] = row
    layout['in'] = row; layout['out'] = copy.deepcopy(ops[i+2]['type']['out'])
    ops[i]['type_type'] = 'SliceOp'; ops[i]['type'] = selected
    ops[i+2]['type_type'] = 'ToLayoutOp'; ops[i+2]['type'] = layout
    ops[i+3]['type']['in'] = row
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); assert not args.output.exists()
    run = read(args.run); assert pin(run['program']['path']) == run['program']
    program = read(run['program']['path'])
    assert program['exploratory_candidate'] and not program['numerical_images_modified'] and not program['trace_replay']
    build = read(M / 'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')
    assert pin(build['helper']['path']) == build['helper']
    lib = ctypes.CDLL(build['helper']['path'], mode=os.RTLD_NOW | os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes = [ctypes.c_char_p]
    lib.tt_modular_program_metadata.restype = ctypes.c_int
    lib.tt_modular_program_metadata_report.restype = ctypes.c_char_p
    args.output.mkdir(); changed = []
    for row in program['modules']:
        assert pin(row['image']['path']) == {k: row['image'][k] for k in ('path', 'sha256')}
        doc = read(row['metadata']['path']); window = prefix(doc)
        if window is None:
            continue
        original = copy.deepcopy(row)
        target = args.output / f"binary-{row['image']['binary_id']}.ttnn"
        subprocess.run([str(R / 'packed_prefix_before_layout_2407'), row['image']['path'], str(target), str(window['index'])], check=True, stdout=subprocess.DEVNULL)
        assert lib.tt_modular_program_metadata(os.fsencode(target)) == 0
        actual = json.loads(lib.tt_modular_program_metadata_report().decode())
        assert signed_json(semantics(actual)) == signed_json(semantics(expected(doc, window))), 'UNEXPECTED_BINARY_CHANGE'
        meta = target.with_suffix('.json'); save(meta, actual)
        row['image'].update(pin(target)); row['metadata'] = pin(meta)
        changed.append(dict(binary_id=row['image']['binary_id'], original=original, candidate=pin(target), window=window,
                            original_layout_bytes=window['original_rows'] * window['columns'] * 2,
                            candidate_layout_bytes=window['rows'] * window['columns'] * 2))
    assert changed, 'NO_ELIGIBLE_TRANSPORT_PREFIX'
    program.update(numerical_images_modified=True, experimental_layout_transport=True,
                   layout_transport_contract='ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED',
                   image_replacement_scope='HOST_REVIEWED_TRANSPORT_REWRITES;ALL_NUMERICAL_OPERATIONS_PUBLIC_PORTS_AND_TRAINING_INSTRUCTIONS_UNCHANGED',
                   layout_transport_producer=pin(Path(__file__)))
    save(args.output / 'PROGRAM.json', program); run['program'] = pin(args.output / 'PROGRAM.json')
    run['transport_candidate'] = pin(R / 'packed_prefix_before_layout_2407.cpp'); save(args.output / 'RUN.json', run)
    save(args.output / 'TRANSPORT_REVIEW.json', dict(status='HOST_STRUCTURE_ONLY;NOT_NUMERICAL_OR_PHYSICAL_ACCEPTANCE',
         changed=changed, changed_modules=len(changed), no_numerical_operation_rewrite=True, signed_zero_JSON_attributes_preserved=True,
         program=pin(args.output / 'PROGRAM.json'), run=pin(args.output / 'RUN.json'), parent_run=pin(args.run),
         rewriter=pin(R / 'packed_prefix_before_layout_2407'), rewriter_source=pin(R / 'packed_prefix_before_layout_2407.cpp'),
         producer=pin(Path(__file__)), existing_window_mechanism=pin(R / 'packed_window_before_layout_662.cpp')))
    print('GENERIC_PACKED_PREFIX_READY', len(changed), 'modules;NOT_ACCEPTANCE', flush=True)


if __name__ == '__main__':
    main()
