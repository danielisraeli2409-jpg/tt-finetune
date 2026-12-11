"""Bound direct packed readers before tilize using the accepted 662 principle.

Geometry and complete TensorRef-use proof select movement-only modules.
All arithmetic, public ports, source call order and consumer output words remain.
"""
import copy
import inspect
from pathlib import Path
import prepare_packed_prefix_transport_2408 as prior


def window(doc):
    if len(doc['programs']) != 1:
        return None
    p = doc['programs'][0]; ops = p['operations']
    if len(p['inputs']) != 1 or len(ops) < 3 or any(op['type_type'] not in prior.MOVEMENT for op in ops):
        return None
    if [op['type_type'] for op in ops[:2]] != ['ToLayoutOp', 'DeallocateOp']:
        return None
    layout, d1 = ops[0]['type'], ops[1]['type']; original = p['inputs'][0]
    if layout['in'] != original or layout['layout'] != 'Tile' or layout['dtype'] is not None:
        return None
    desc = original['desc']; shape = desc['shape']; mem = desc['layout']['memory_desc']
    if len(shape) != 2 or shape[1] % 32 or mem['data_type'] != 'BFloat16' or mem['tile_shape'] != {'x': 1, 'y': 1}:
        return None
    if mem['storage_type'] != 'Device' or mem['memory_config'] != {'buffer_type': 'DRAM', 'tensor_memory_layout': 'Interleaved'}:
        return None
    if desc['shard_status'] != 'Unsharded' or desc['mesh_shape'] != [1, 1] or d1 != {'in': original, 'force': False}:
        return None
    root = layout['out']; uses = []
    if any(v['global_id'] in (original['global_id'], root['global_id']) for v in p['outputs']):
        return None
    for i, op in enumerate(ops[2:], 2):
        hits = [v for v in prior.refs(op['type']) if v['global_id'] in (original['global_id'], root['global_id'])]
        if not hits:
            continue
        if len(hits) != 1 or hits[0] != root:
            return None
        if op['type_type'] == 'DeallocateOp' and op['type'] == {'in': root, 'force': False}:
            continue
        t = op['type']
        if op['type_type'] != 'SliceOp' or t['in'] != root or t['params_type'] != 'SliceStaticOpParams' or t['step'] != [1, 1]:
            return None
        a, b = t['params']['begins'], t['params']['ends']
        if len(a) != 2 or len(b) != 2 or not (0 <= a[0] < b[0] <= shape[0] and 0 <= a[1] < b[1] <= shape[1]):
            return None
        uses.append(i)
    if not uses:
        return None
    start = min(ops[i]['type']['params']['begins'][0] for i in uses) // 32 * 32
    end = (max(ops[i]['type']['params']['ends'][0] for i in uses) + 31) // 32 * 32
    if end > shape[0] or (end-start) * 4 >= shape[0]:
        return None
    newid = max(v['global_id'] for v in prior.refs(p)) + 1
    return dict(start=start, end=end, rows=end-start, original_rows=shape[0], columns=shape[1], new_id=newid, uses=uses)


def expected(doc, window):
    d = copy.deepcopy(doc); ops = d['programs'][0]['operations']; layout = ops[0]['type']
    original = copy.deepcopy(layout['in']); root = copy.deepcopy(layout['out'])
    row = copy.deepcopy(original); row['global_id'] = window['new_id']
    row['desc']['shape'] = [window['rows'], window['columns']]; row['desc']['local_shape'] = row['desc']['shape'][:]
    tiled = copy.deepcopy(root); tiled['desc']['shape'] = row['desc']['shape'][:]; tiled['desc']['local_shape'] = row['desc']['shape'][:]
    selected = copy.deepcopy(ops[window['uses'][0]]); selected['type']['in'] = original; selected['type']['out'] = row
    selected['type']['params'] = dict(begins=[window['start'], 0], ends=[window['end'], window['columns']])
    release = copy.deepcopy(ops[1]); layout['in'] = row; layout['out'] = tiled; ops[1]['type']['in'] = row
    for op in ops[2:]:
        if op['type_type'] == 'SliceOp' and op['type']['in']['global_id'] == root['global_id']:
            op['type']['in'] = tiled
            op['type']['params']['begins'][0] -= window['start']; op['type']['params']['ends'][0] -= window['start']
        elif op['type_type'] == 'DeallocateOp' and op['type']['in']['global_id'] == root['global_id']:
            op['type']['in'] = tiled
    ops[:0] = [selected, release]
    return d


text = inspect.getsource(prior.main)
text = text.replace('window = prefix(doc)', 'window = find_window(doc)')
text = text.replace('packed_prefix_before_layout_2407', 'packed_reader_window_2420')
old = "str(window['index'])]"
assert text.count(old) == 1
text = text.replace(old, "str(window['start']), str(window['end']), str(window['new_id'])]")
scope = dict(vars(prior), find_window=window, expected=expected, __file__=str(Path(__file__).resolve()))
exec(compile(text, __file__, 'exec'), scope)
if __name__ == '__main__':
    scope['main']()
